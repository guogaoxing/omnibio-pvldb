#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated End-to-End Self-Test Suite for `omnibio_sys`.

Exercises all 5 formal operators (`StreamIngestOperator`, `PhysicsExtractOperator`,
`ResolveLineageOperator`, `PartitionDedupOperator`, `FreezeBlindOperator`) plus
`AdversarialGate` on:
  - Suite A: Deterministic synthetic edge cases (positive & adversarial negative traps)
  - Suite B: Real 100,000-row stratified read-only slice of live
             `BioModal_EvoBridge_Benchmark_Package/data/multimillion_benchmark/omnibio_multimillion_unified.parquet`

Strictly READ-ONLY with respect to all existing repository files; writes temporary
test artifacts solely inside an isolated `tempfile.mkdtemp` directory that is
removed on exit.
"""
from __future__ import annotations

import gzip
import json
import math
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors

# Allow running both as `python -m omnibio_sys.selftest` and `python omnibio_sys/selftest.py`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omnibio_sys import (
    CLEARED_METADATA_COLUMNS,
    DEFAULT_BLINDING_POLICY,
    LN10,
    PAIR_UNIQUE_COLUMNS,
    R_KCAL,
    UNIFIED_ARROW_SCHEMA,
    UNIFIED_COLUMNS,
    AdversarialGate,
    CrossFamilyPatentDeduplicator,
    FreezeBlindOperator,
    FrozenCodeDriftError,
    FrozenCodeRegistry,
    PartitionDedupOperator,
    PhysicsConstraintRegistry,
    PhysicsExtractOperator,
    PrecedenceLattice,
    ProvenanceNode,
    ResolveLineageOperator,
    SmilesCanonicalizerCache,
    StreamIngestOperator,
    compute_lcms_adduct_peaks,
    compute_thermo_and_v2_label,
    detect_unit_in_text,
    enforce_unified_dataframe,
    normalize_ref_id,
    parse_numeric_affinity_cell,
    verify_zero_frozen_code_drift,
)

LIVE_UNIFIED_PARQUET = (
    Path(__file__).resolve().parents[2]
    / "BioModal_EvoBridge_Benchmark_Package"
    / "data"
    / "multimillion_benchmark"
    / "omnibio_multimillion_unified.parquet"
)

# Realistic canonical Ig chains (Trastuzumab VH/VL + camelid VHH + isolated constant Fc)
SYNTH_VH = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
SYNTH_VL = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
SYNTH_VHH = (
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRRGYYGSGSYDYWGQGTQVTVSS"
)
SYNTH_SCFV = f"{SYNTH_VH}GGGGSGGGGSGGGGS{SYNTH_VL}"
SYNTH_FC_CONST = (
    "ASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSCDKTHTCPPCPAPELLGGPSVFLFPPKPKDTLMISRTPEVTCVVVDVSHEDPEVKFNWYVDGVEVHNAKTKPREEQYNSTYRVVSVLTVLHQDWLNGKEYKCKVSNKALPAPIEKTISKAK"
)
SYNTH_TARGET_SEQ = "MELAALCRWGLLLALLPPGAASTQVCTGTDMKLRLPASPETHLDMLRHLYQGCQVVQGNLELTYLPTNASLSFLQDIQEVQGYVLIAHNQVRQVPLQRLRIVRGTQLFEDNYALAVLDNGDPLNNTTPVTGASPGGLRELQLRSLTEILKGGVLIQRNPQLCYQDTILWKDIFHKNNQLALTLIDTNRSRACHPCSPMCKGSRCWGESSEDCQSLTRTVCAGGCARCKGPLPTDCCHEQCAAGCTGPKHSDCLACLHFNHSGICELHCPALVTYNTDTFESMPNPEGRYTFGASCVTACPYNYLSTDVGSCTLVCPLHNQEVTAEDGTQRCEKCSKPCARVCYGLGMEHLREVRAVTSANIQEFAGCKKIFGSLAFLPESFDGDPASNTAPLQPEQLQVFETLEEITGYLYISAWPDSLPDLSVFQNLQVIRGRILHNGAYSLTLQGLGISWLGLRSLRELGSGLALIHHNTHLCFVHTVPWDQLFRNPHQALLHTANRPEDECVGEGLACHQLCARGHCWGPGPTQCVNCSQFLRGQECVEECRVLQGLPREYVNARHCLPCHPECQPQNGSVTCFGPEADQCVACAHYKDPPFCVARCPSGVKPDLSYMPIWKFPDEEGACQPCPINCTHSCVDLDDKGCPAEQRASPLTSIISAVVGILLVVVLGVVFGILIKRRQQKIRKYTMRRLLQETELVEPLTPSGAMPNQAQMRILKETELRKVKVLGSGAFGTVYKGIWIPDGENVKIPVAIKVLRENTSPKANKEILDEAYVMAGVGSPYVSRLLGICLTSTVQLVTQLMPYGCLLDHVRENRGRLGSQDLLNWCMQIAKGMSYLEDVRLVHRDLAARNVLVKSPNHVKITDFGLARLLDIDETEYHADGGKVPIKWMALESILRRRFTHQSDVWSYGVTVWELMTFGAKPYDGIPAREIPDLLEKGERLPQPPICTIDVYMIMVKCWMIDSECRPRFRELVSEFSRMARDPQRFVVIQNEDLGPASPLDSTFYRSLLEDDDMGDLVDAEEYLVPQQGFFCPDPAPGAGGMVHHRHRSSSTRSGGGDLTLGLEPSEEEAPRSPLAPSEGAGSDVFDGDLGMGAAKGLQSLPTHDPSPLQRYSEDPTVPLPSETDGYVAPLTCSPQPEYVNQPDVRPQPPSPREGPLPAARPAGATLERPKTLSPGKNGVVKDVFAFGGAVENPEYLTPQGGAAPQPHPPPAFSPAFDNLYYWDQDPPERGAPPSTFKGTPTAENPEYLGLDVPV"


def _make_record(**overrides: Any) -> Dict[str, Any]:
    val_nm = overrides.pop("affinity_value_nM", 10.0)
    rel = overrides.pop("_rel", "=")
    temp_c = overrides.pop("assay_temperature_C", 25.0)
    if val_nm is not None and math.isfinite(val_nm):
        paff, dg, lbl, ns = compute_thermo_and_v2_label(float(val_nm), rel=rel, temp_c=float(temp_c))
    else:
        paff, dg, lbl, ns = math.nan, math.nan, 0, False

    base: Dict[str, Any] = {
        "record_id": "REC_0001",
        "dataset_id": "DS_SYNTH_TEST",
        "modality": "Small Molecule",
        "binder_format": "Small_Molecule_SMILES",
        "ligand_or_binder_type": "Small_Molecule",
        "platform_or_assay": "SPR_Biacore_T200",
        "experimental_method": "SPR",
        "measurement_scope": "Binding_Affinity",
        "affinity_metric_type": "Kd",
        "affinity_value_nM": val_nm,
        "pAffinity": paff,
        "delta_g_kcal_mol": dg,
        "enrichment_score": math.nan,
        "assay_temperature_C": temp_c,
        "assay_conditions_or_replicate": "pH 7.4" if rel == "=" else f"pH 7.4;rel={rel}",
        "binder_seq_or_smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "binder_chain2_seq": "",
        "ligand_ccd": "",
        "binder_representation_format": "Canonical_SMILES",
        "cdr_or_core_motif": "",
        "target_id": "ERBB2_HUMAN",
        "target_name": "HER2 (Homo sapiens)",
        "target_sequence": SYNTH_TARGET_SEQ,
        "target_pdb_id": "1N8Z",
        "target_uniprot_id": "P04626",
        "original_source_type": "Primary_Literature",
        "original_reference_id": "PMID:31234567",
        "normalized_ref_id": "PMID:31234567",
        "experiment_origin_lab_or_company": "Novartis Institutes for BioMedical Research",
        "original_title_or_patent_title": "Selective HER2 inhibitors",
        "open_access_source_url": "https://europepmc.org/article/MED/31234567",
        "source_citation": "Smith et al. 2024",
        "source_location": "Table 1",
        "aggregator_source": "ChEMBL_37",
        "binding_label": lbl,
        "is_nonspecific": ns,
        "split": "train",
        "seq_or_smiles": "",
        "doi_or_pmid": "PMID:31234567",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Suite A: Synthetic Edge Cases Across All 5 Operators + AdversarialGate
# ---------------------------------------------------------------------------
def test_op1_stream_ingest(work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    # 1. Bounded-memory SmilesCanonicalizerCache (single & multi-worker + cache cap)
    gefitinib_raw = "c1(OC)cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    gefitinib_can = Chem.MolToSmiles(Chem.MolFromSmiles(gefitinib_raw), isomericSmiles=True, canonical=True)
    assert gefitinib_raw != gefitinib_can

    with SmilesCanonicalizerCache(max_remapped_size=2, n_workers=2, parallel_threshold=2) as cache:
        batch_smis = [
            gefitinib_raw,
            "c1ccccc1O",
            "CC(=O)Oc1ccccc1C(=O)O",
            "INVALID_SMILES_###",
            gefitinib_raw,  # repeat triggers cache hit
        ]
        res, changed, invalid = cache.canonicalize_batch(batch_smis)
        assert res[0] == gefitinib_can and res[4] == gefitinib_can
        assert res[3] is None and invalid == 1 and changed >= 2
        st = cache.stats()
        assert st["remapped_entries"] <= 2, f"Cache cap exceeded: {st}"

    # 2. Zero-unpack gzipped MySQL .dmp inside .tar.gz + gzipped TSV streamer
    tar_path = work_dir / "mini_chembl.tar.gz"
    dmp_content = (
        "-- Header comment\n"
        "INSERT INTO `compound_structures` VALUES (1,'CCO','ETHANOL'),(2,'c1ccccc1','O\\'Brien\\nBen');\n"
        "INSERT INTO `ignored_table` VALUES (99,'skip');\n"
    ).encode("utf-8")
    with tarfile.open(str(tar_path), "w:gz") as tf:
        ti = tarfile.TarInfo(name="chembl_37_mysql/chembl_37.dmp")
        ti.size = len(dmp_content)
        tf.addfile(ti, fileobj=io_bytes(dmp_content))

    mysql_rows = list(StreamIngestOperator.stream_gzip_mysql_inserts(tar_path, wanted_tables={"compound_structures"}))
    assert len(mysql_rows) == 2
    assert mysql_rows[0] == ("compound_structures", ["1", "CCO", "ETHANOL"])
    assert mysql_rows[1] == ("compound_structures", ["2", "c1ccccc1", "O'Brien\nBen"])

    tsv_gz = work_dir / "mini.tsv.gz"
    with gzip.open(str(tsv_gz), "wt", encoding="utf-8") as fh:
        fh.write("id\tsmiles\tval_nM\n1\tCCO\t12.5\n2\tc1ccccc1\t45.0\n3\tCCN\t100.0\n")
    tsv_chunks = list(StreamIngestOperator.stream_gzip_tsv_batches(tsv_gz, chunk_rows=2))
    assert len(tsv_chunks) == 2 and sum(len(c) for c in tsv_chunks) == 3

    # 3. Streaming Parquet ingest with metric normalization, SMILES canonicalization, and exact dedup
    raw_df = enforce_unified_dataframe(
        pd.DataFrame([
            _make_record(record_id="R1", binder_seq_or_smiles=gefitinib_raw, affinity_metric_type="KD"),
            _make_record(record_id="R2", binder_seq_or_smiles=gefitinib_can, affinity_metric_type="Kd"),  # exact dup!
            _make_record(record_id="R3", binder_seq_or_smiles="INVALID_SMI", affinity_metric_type="Kd"),
        ])
    )
    in_pq = work_dir / "raw_in.parquet"
    out_pq = work_dir / "norm_out.parquet"
    pq.write_table(pa.Table.from_pandas(raw_df, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(in_pq))

    op1 = StreamIngestOperator(batch_size=2, n_workers=1, compression="zstd")
    m1 = op1.ingest_parquet(in_pq, out_pq, canonicalize_smiles=True, drop_invalid_rows=True, exact_dedup=True)
    out_df = pq.read_table(str(out_pq)).to_pandas()
    assert len(out_df) == 1, f"Expected 1 canonical deduped row, got {len(out_df)}"
    assert out_df.iloc[0]["binder_seq_or_smiles"] == gefitinib_can
    assert out_df.iloc[0]["affinity_metric_type"] == "Kd"
    return {"status": "PASS", "metrics": m1.to_dict()}


def io_bytes(b: bytes):
    import io
    return io.BytesIO(b)


def test_op2_physics_extract() -> Dict[str, Any]:
    op2 = PhysicsExtractOperator()

    # 1. HTML colspan/rowspan + CALS namest/nameend + transposed table recovery
    html_tbl = """
    <table>
      <tr><th rowspan="2">Clone</th><th colspan="2">SPR Affinity</th></tr>
      <tr><th>Human HER2 Kd (nM)</th><th>Cyno HER2 Kd (nM)</th></tr>
      <tr><td>Fab06D02</td><td>1.2</td><td>2.4</td></tr>
    </table>
    """
    grid, _, was_t = op2.expand_table(html_tbl)
    assert not was_t and len(grid) == 3 and len(grid[0]) == 3
    assert grid[0] == ["Clone", "SPR Affinity", "SPR Affinity"]
    assert grid[1] == ["Clone", "Human HER2 Kd (nM)", "Cyno HER2 Kd (nM)"]

    cals_tbl = """
    <tgroup cols="3">
      <colspec colname="c1"/><colspec colname="c2"/><colspec colname="c3"/>
      <row><entry>Metric</entry><entry namest="c2" nameend="c3">Anti-HER2 Clones</entry></row>
      <row><entry>Clone</entry><entry>IgG1-06D02</entry><entry>mAb-12H04</entry></row>
      <row><entry>Kd (nM)</entry><entry>0.85</entry><entry>4.2</entry></row>
      <row><entry>VH SEQ ID</entry><entry>1</entry><entry>3</entry></row>
    </tgroup>
    """
    tgrid, _, was_t2 = op2.expand_table(cals_tbl)
    assert was_t2, "Expected transposed CALS table to be detected and untransposed"
    assert tgrid[1][0] == "IgG1-06D02" and tgrid[1][1] == "0.85"

    # 2. Cross-table VH/VL clone joiner + Ig domain classifier
    assert op2.classify_ig(SYNTH_VH).kind == "VH"
    assert op2.classify_ig(SYNTH_VL).kind == "VL"
    assert op2.classify_ig(SYNTH_VHH).kind == "VHH"
    assert op2.classify_ig(SYNTH_SCFV).kind == "scFv"
    assert op2.classify_ig(SYNTH_FC_CONST).kind == "Non_Ig"
    assert op2.classify_ig("CARWGGDGFYAMDYW").kind == "CDR"

    vh_table = [["Clone", "VH SEQ ID"], ["Fab06D02", "SEQ ID NO: 1"], ["mAb-BadFc", "SEQ ID NO: 9"]]
    vl_table = [["Antibody", "VL SEQ ID"], ["IgG1-06D02", "SEQ ID NO: 2"], ["mAb-BadFc", "SEQ ID NO: 2"]]
    vhh_table = [["Clone", "VHH SEQ ID"], ["Nb-A1", "SEQ ID NO: 3"]]
    seq_bank = {1: SYNTH_VH, 2: SYNTH_VL, 3: SYNTH_VHH, 9: SYNTH_FC_CONST}
    joined = op2.join_vh_vl_tables([vh_table, vl_table, vhh_table], seq_bank, patent_is_vhh=True)
    by_stem = {c.clone_stem: c for c in joined}
    assert "06D02" in by_stem and by_stem["06D02"].seq1 == SYNTH_VH and by_stem["06D02"].seq2 == SYNTH_VL
    assert "NB-A1" in by_stem and by_stem["NB-A1"].binder_format == "VHH_Nanobody"
    assert "BADFC" not in by_stem, "Isolated constant/Fc chain must be rejected"

    # 3. Macrocyclic peptide SMILES ring/amide/free-thiol checker
    macro_smi = "CC1NC(=O)C(CC(C)C)NC(=O)CNC(=O)C(C(C)C)NC(=O)C(Cc2c[nH]c3ccccc23)NC(=O)C(Cc2ccccc2)NC1=O"
    m_macro = Chem.MolFromSmiles(macro_smi)
    exact_mw_macro = Descriptors.ExactMolWt(m_macro)
    ok_mac, can_mac, bfmt_mac, rsn_mac = op2.check_macrocyclic_peptide(macro_smi, expected_mw=exact_mw_macro)
    assert ok_mac and bfmt_mac == "Macrocyclic_Peptide_SMILES" and rsn_mac == "ok"

    ok_mw_bad, _, _, rsn_mw_bad = op2.check_macrocyclic_peptide(macro_smi, expected_mw=exact_mw_macro + 25.0)
    assert not ok_mw_bad and rsn_mw_bad.startswith("mw_mismatch")

    uncyc_2sh = "CC(=O)NC(CS)C(=O)NC(Cc1ccccc1)C(=O)NC(Cc1c[nH]c2ccccc12)C(=O)NC(C(C)C)C(=O)NC(CS)C(N)=O"
    ok_sh, _, _, rsn_sh = op2.check_macrocyclic_peptide(uncyc_2sh)
    assert not ok_sh and rsn_sh == "uncyclized_2SH_free_thiol"

    # 4. LC-MS [M+H]+ exact-mass balance across 10 ESI/APCI adducts + 37Cl/81Br +2 + [M+2H]2+
    gefitinib_can = Chem.MolToSmiles(
        Chem.MolFromSmiles("COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
        isomericSmiles=True,
        canonical=True,
    )
    peaks = compute_lcms_adduct_peaks(gefitinib_can)
    assert len(peaks) >= 12  # 10 adducts + 2 Cl-37 +2 isotopologues
    for adduct_name, mz_val in peaks.items():
        matched, hit_name, diff = op2.check_lcms_mass_balance(gefitinib_can, [mz_val + 0.15], tol=1.65)
        assert matched and diff is not None and diff <= 0.2, f"Adduct {adduct_name} failed"
    # Doubly charged [M+2H]2+ for MW >= 600 Da
    big_smi = Chem.MolToSmiles(
        Chem.MolFromSmiles("COc1cc2ncnc(Nc3ccc(Oc4ccc(NC(=O)c5ccc(F)c(Cl)c5)cc4)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
        isomericSmiles=True,
        canonical=True,
    )
    big_peaks = compute_lcms_adduct_peaks(big_smi)
    assert "[M+2H]2+_exact" in big_peaks
    matched_2p, _, _ = op2.check_lcms_mass_balance(big_smi, [big_peaks["[M+2H]2+_exact"]], tol=1.65)
    assert matched_2p
    matched_bad, _, _ = op2.check_lcms_mass_balance(gefitinib_can, [199.5], tol=1.65)
    assert not matched_bad

    # 5. SMARTS synthesis-intermediate & [C-]#[N+] isonitrile quarantine + salt stripping
    salt_smi = f"{gefitinib_can}.Cl"
    clean_salt, rsn_salt = op2.quarantine_small_molecule(salt_smi)
    assert clean_salt == gefitinib_can and rsn_salt == "ok"

    quarantine_cases = [
        ("CC1(C)OB(c2ccc(NC(=O)c3ccc(F)cc3)cc2)OC1(C)C", "bpin_boronate_intermediate"),
        ("O=C(OCC1c2ccccc2-c2ccccc21)Nc1ccc(C(=O)Nc2ccccc2)cc1", "fmoc_protecting_group"),
        ("CC(C)(C)OC(=O)Nc1ccc(C(=O)Nc2ccc(F)cc2)cc1", "nboc_protecting_group"),
        ("CC(C)(C)OC(=O)c1ccc(NC(=O)c2ccc(Cl)cc2)cc1", "tbu_ester_intermediate"),
        ("c1ccc(C(=Nc2ccc(C(=O)Nc3ccccc3)cc2)c2ccccc2)cc1", "benzophenone_imine_intermediate"),
        ("O=C(O)Nc1ccc(C(=O)Nc2ccc(F)cc2C(=O)N2CCOCC2)cc1", "free_carbamic_acid_intermediate"),
        ("O=P(OCc1ccccc1)(OCc1ccccc1)Oc1ccc(F)cc1", "dibenzyl_phosphate_intermediate"),
        ("FC(F)(F)C(=O)Nc1ccc(C(=O)Nc2ccc(Cl)cc2C)cc1", "n_tfa_intermediate"),
        ("[C-]#[N+]c1ccc(NC(=O)c2ccc(OCCCN3CCOCC3)cc2)cc1", "isonitrile_inversion_artifact"),
        ("C[Si](C)(C)Oc1ccc(NC(=O)c2ccc(F)c(Cl)c2)cc1C(=O)N", "forbidden_element_Z14_Si"),
    ]
    for smi, expected_reason in quarantine_cases:
        out_s, rsn = op2.quarantine_small_molecule(smi)
        assert out_s == "" and rsn == expected_reason, f"Quarantine mismatch for {smi}: got {(out_s, rsn)}, expected {expected_reason}"

    # 6. Unit parser & pIC50 inequality inversion + Thermodynamic parity + Domain-agnostic Registry
    u_key, is_plog = detect_unit_in_text("JAK2 (20 nM enz.) pIC50")
    assert u_key == "plog" and is_plog
    val_nm, rel_out = parse_numeric_affinity_cell("< 8.48", default_unit=u_key, is_plog=is_plog)
    assert val_nm is not None and rel_out == ">" and abs(val_nm - 10 ** (9.0 - 8.48)) < 1e-6
    _, _, lbl_cens, _ = compute_thermo_and_v2_label(val_nm, rel=rel_out)
    assert lbl_cens == -1

    # Pluggable non-biological domain invariant test (proving Sigma_phys domain generality!)
    mat_reg = PhysicsConstraintRegistry()
    mat_reg.register_predicate(
        name="bandgap_non_negative",
        violation_mask_fn=lambda d: d["bandgap_eV"].to_numpy() < 0.0,
        domain="materials_catalysis",
        description="DFT bandgap cannot be negative",
        sample_col="material_id",
    )
    mat_df = pd.DataFrame({"material_id": ["M1", "M2"], "bandgap_eV": [1.45, -0.3]})
    mat_summary = mat_reg.evaluate(mat_df, domains=["materials_catalysis"])
    assert not mat_summary.passed and mat_summary.violated_rows == 1 and mat_summary.passing_rows == 1

    return {"status": "PASS", "quarantine_cases_verified": len(quarantine_cases), "adducts_verified": len(peaks)}


def test_op3_resolve_lineage() -> Dict[str, Any]:
    op3 = ResolveLineageOperator()
    op3.add_node(
        ProvenanceNode(
            normalized_ref_id="PMID:38000001",
            original_source_type="Primary_Literature",
            experiment_origin_lab_or_company="Dana-Farber Cancer Institute",
            original_title_or_patent_title="HER2 Kinase Discovery",
            open_access_source_url="https://europepmc.org/article/MED/38000001",
        )
    )
    op3.add_alias_edge("CHEMBL_DOC:CHEMBL9999999", "PMID:38000001")

    df = enforce_unified_dataframe(
        pd.DataFrame([
            # Secondary alias resolved via 1-hop DAG edge
            _make_record(
                record_id="L1",
                original_reference_id="CHEMBL_DOC:CHEMBL9999999",
                normalized_ref_id="CHEMBL_DOC:CHEMBL9999999",
                experiment_origin_lab_or_company="ChEMBL",
                aggregator_source="",
            ),
            # Disguised numeric PubChem depositor ID -> downgraded to Unresolved_Secondary
            _make_record(
                record_id="L2",
                original_reference_id="PUBCHEM_AID:99999",
                normalized_ref_id="PUBCHEM_AID:99999",
                experiment_origin_lab_or_company="30476 (BindingDB Depositor)",
                aggregator_source="",
            ),
            # Curator leak -> downgraded to Unresolved_Secondary
            _make_record(
                record_id="L3",
                original_reference_id="DOI:10.9999/fake",
                normalized_ref_id="DOI:10.9999/fake",
                experiment_origin_lab_or_company="Anne Hersey (EMBL-EBI Dataset Depositor)",
                aggregator_source="",
            ),
            # Genuine company Biolipox AB (contains substring 'biolip') MUST be preserved!
            _make_record(
                record_id="L4",
                original_reference_id="PATENT:EP1999999B1",
                normalized_ref_id="PATENT:EP1999999B1",
                original_source_type="Patent",
                experiment_origin_lab_or_company="Biolipox AB (Patent Assignee)",
            ),
        ])
    )
    res_df, metrics = op3.resolve_dataframe(df)
    assert res_df.loc[0, "normalized_ref_id"] == "PMID:38000001"
    assert res_df.loc[0, "experiment_origin_lab_or_company"] == "Dana-Farber Cancer Institute"
    assert res_df.loc[0, "aggregator_source"] == "ChEMBL"
    assert res_df.loc[1, "original_source_type"] == "Unresolved_Secondary"
    assert res_df.loc[2, "original_source_type"] == "Unresolved_Secondary"
    assert res_df.loc[3, "original_source_type"] == "Patent"
    assert "Biolipox AB" in res_df.loc[3, "experiment_origin_lab_or_company"]
    assert metrics.extra["disguises_purged"] == 2 and metrics.extra["resolved_via_dag"] == 1
    return {"status": "PASS", "metrics": metrics.to_dict()}


def test_op4_partition_dedup(work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    # 1. CrossFamilyPatentDeduplicator: suppress US/WO/CN cross-family dup, keep within-patent replicate
    cf = CrossFamilyPatentDeduplicator(family_map={"PATENT:US11111111B2": "FAM42", "PATENT:CN119999999A": "FAM42"})
    base_pat = enforce_unified_dataframe(
        pd.DataFrame([
            _make_record(
                record_id="P_US_1",
                original_source_type="Patent",
                original_reference_id="US11111111B2",
                normalized_ref_id="PATENT:US11111111B2",
                experiment_origin_lab_or_company="Novartis AG (Patent Assignee)",
                affinity_value_nM=12.34,
            )
        ])
    )
    cf.index_base_batch(base_pat)
    incoming = enforce_unified_dataframe(
        pd.DataFrame([
            # Cross-family CN counterpart (same family_id) -> SUPPRESS
            _make_record(
                record_id="P_CN_1",
                original_source_type="Patent",
                original_reference_id="CN119999999A",
                normalized_ref_id="PATENT:CN119999999A",
                experiment_origin_lab_or_company="Novartis Pharma AG (Patent Assignee)",
                affinity_value_nM=12.34,
            ),
            # Different publication, same assignee core -> SUPPRESS
            _make_record(
                record_id="P_WO_1",
                original_source_type="Patent",
                original_reference_id="WO2024999999A1",
                normalized_ref_id="PATENT:WO2024999999A1",
                experiment_origin_lab_or_company="Novartis Pharmaceuticals Corp. (Patent Assignee)",
                affinity_value_nM=12.34,
            ),
            # Within-patent replicate (SAME normalized_ref_id) -> KEEP!
            _make_record(
                record_id="P_US_2",
                original_source_type="Patent",
                original_reference_id="US11111111B2",
                normalized_ref_id="PATENT:US11111111B2",
                experiment_origin_lab_or_company="Novartis AG (Patent Assignee)",
                affinity_value_nM=12.34,
                assay_conditions_or_replicate="Replicate 2",
            ),
        ])
    )
    filtered, n_drop = cf.filter_incoming_batch(incoming)
    assert n_drop == 2 and len(filtered) == 1 and filtered.iloc[0]["record_id"] == "P_US_2"

    # 2. Out-of-core B-bucket dedup: 7-tuple lattice + AlphaSeq majority-LOD + log-space geometric mean
    sm_a = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    sm_b = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    df_in = enforce_unified_dataframe(
        pd.DataFrame([
            # Group 1: Two SPR Kd replicates (10 nM & 1000 nM) + lower-priority IC50 (500 nM) -> gmean(10, 1000) = 100 nM!
            _make_record(record_id="G1_A", binder_seq_or_smiles=sm_a, affinity_metric_type="Kd", experimental_method="SPR", affinity_value_nM=10.0),
            _make_record(record_id="G1_B", binder_seq_or_smiles=sm_a, affinity_metric_type="Kd", experimental_method="BLI", affinity_value_nM=1000.0),
            _make_record(record_id="G1_C", binder_seq_or_smiles=sm_a, affinity_metric_type="IC50", experimental_method="ELISA", affinity_value_nM=500.0),
            # Group 2: AlphaSeq majority-LOD (2 Below_LOD vs 1 Kd -> Below_LOD must win!)
            _make_record(
                record_id="AS_KD",
                modality="Antibody",
                binder_format="VHH_Nanobody",
                binder_representation_format="AA_Sequence",
                binder_seq_or_smiles=SYNTH_VHH,
                experimental_method="AlphaSeq_Yeast_Display",
                affinity_metric_type="Kd",
                affinity_value_nM=250.0,
            ),
            _make_record(
                record_id="AS_NEG1",
                modality="Antibody",
                binder_format="VHH_Nanobody",
                binder_representation_format="AA_Sequence",
                binder_seq_or_smiles=SYNTH_VHH,
                experimental_method="AlphaSeq_Yeast_Display",
                affinity_metric_type="AlphaSeq_Below_LOD",
                affinity_value_nM=math.nan,
                binding_label=0,
            ),
            _make_record(
                record_id="AS_NEG2",
                modality="Antibody",
                binder_format="VHH_Nanobody",
                binder_representation_format="AA_Sequence",
                binder_seq_or_smiles=SYNTH_VHH,
                experimental_method="AlphaSeq_Yeast_Display",
                affinity_metric_type="AlphaSeq_Below_LOD",
                affinity_value_nM=math.nan,
                binding_label=0,
            ),
            # Group 3: Unresolved_Secondary (Kd) vs Primary_Literature (IC50) -> Primary_Literature wins prov_rank!
            _make_record(
                record_id="G3_UNRES",
                binder_seq_or_smiles=sm_b,
                original_source_type="Unresolved_Secondary",
                experiment_origin_lab_or_company="Unresolved_Secondary",
                normalized_ref_id="Unresolved_Secondary",
                affinity_metric_type="Kd",
                affinity_value_nM=5.0,
            ),
            _make_record(
                record_id="G3_PRIM",
                binder_seq_or_smiles=sm_b,
                original_source_type="Primary_Literature",
                affinity_metric_type="IC50",
                affinity_value_nM=20.0,
            ),
        ])
    )
    in_pq = work_dir / "dedup_in.parquet"
    out_pq_b4 = work_dir / "dedup_out_b4.parquet"
    pq.write_table(pa.Table.from_pandas(df_in, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(in_pq))

    op4 = PartitionDedupOperator(num_buckets=4, batch_size=4, compression="snappy")
    _tinfo, _dsc, m4 = op4.run_parquet(in_pq, out_pq_b4, work_dir=work_dir / "w_b4")
    out_df = pq.read_table(str(out_pq_b4)).to_pandas()
    assert len(out_df) == 3

    g1 = out_df[out_df["binder_seq_or_smiles"] == sm_a].iloc[0]
    assert int(g1["n_merged_measurements"]) == 3
    assert abs(float(g1["affinity_value_nM"]) - 100.0) < 1e-6, f"Expected gmean 100.0, got {g1['affinity_value_nM']}"
    assert abs(float(g1["pAffinity"]) - 7.0) < 1e-6
    exp_dg = R_KCAL * 298.15 * math.log(100.0 * 1e-9)
    assert abs(float(g1["delta_g_kcal_mol"]) - exp_dg) < 1e-6

    g2 = out_df[out_df["binder_seq_or_smiles"] == SYNTH_VHH].iloc[0]
    assert g2["affinity_metric_type"] == "AlphaSeq_Below_LOD" and int(g2["n_merged_measurements"]) == 3

    g3 = out_df[out_df["binder_seq_or_smiles"] == sm_b].iloc[0]
    assert g3["record_id"] == "G3_PRIM" and g3["original_source_type"] == "Primary_Literature"

    # Lattice transitivity sanity check
    lat = PrecedenceLattice()
    assert lat.compare_records(df_in.iloc[7].to_dict(), df_in.iloc[6].to_dict()) < 0
    return {"status": "PASS", "metrics": m4.to_dict(), "cross_family_suppressed": n_drop}


def test_op5_freeze_blind_and_adversarial_gate(work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    sm_1 = "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    sm_2 = "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    sm_3 = "CN1CCN(Cc2ccc(C(=O)Nc3ccc(C)c(Nc4nccc(-c5cccnc5)n4)c3)cc2)CC1"

    base_df = enforce_unified_dataframe(
        pd.DataFrame([
            _make_record(record_id="B1", binder_seq_or_smiles=sm_1, affinity_value_nM=10.0, cdr_or_core_motif="1n8z.pdb"),
            _make_record(record_id="B2", binder_seq_or_smiles=sm_2, affinity_value_nM=50.0),
        ])
    )
    delta_df = enforce_unified_dataframe(
        pd.DataFrame([
            # Collides with B1 (same pair) -> B1 stays frozen winner, gmean(10, 40) = 20 nM!
            _make_record(
                record_id="D1_COLLIDE",
                dataset_id="DS_R2_PATENT",
                original_source_type="Patent",
                original_reference_id="US12345678B2",
                normalized_ref_id="PATENT:US12345678B2",
                experiment_origin_lab_or_company="AstraZeneca AB (Patent Assignee)",
                binder_seq_or_smiles=sm_1,
                affinity_value_nM=40.0,
            ),
            # Net-new pair + net-new target + net-new source/org/dataset
            _make_record(
                record_id="D2_NEW",
                dataset_id="DS_R2_PATENT",
                original_source_type="Patent",
                original_reference_id="EP4444444B1",
                normalized_ref_id="PATENT:EP4444444B1",
                experiment_origin_lab_or_company="Roche Innovation Center (Patent Assignee)",
                binder_seq_or_smiles=sm_3,
                target_id="EGFR_HUMAN",
                target_name="EGFR (Homo sapiens)",
                target_uniprot_id="P00533",
                target_sequence="MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLENLQIIRGNMYYENSYALAVLSNYDANKTGLKELPMRNLQEILHGAVRFSNNPALCNVESIQWRDIVSSDFLSNMSMDFQNHLGSCQKCDPSCPNGSCWGAGEENCQKLTKIICAQQCSGRCRGKSPSDCCHNQCAAGCTGPRESDCLVCRKFRDEATCKDTCPPLMLYNPTTYQMDVNPEGKYSFGATCVKKCPRNYVVTDHGSCVRACGADSYEMEEDGVRKCKKCEGPCRKVCNGIGIGEFKDSLSINATNIKHFKNCTSISGDLHILPVAFRGDSFTHTPPLDPQELDILKTVKEITGFLLIQAWPENRTDLHAFENLEIIRGRTKQHGQFSLAVVSLNITSLGLRSLKEISDGDVIISGNKNLCYANTINWKKLFGTSGQKTKIISNRGENSCKATGQVCHALCSPEGCWGPEPRDCVSCRNVSRGRECVDKCNLLEGEPREFVENSECIQCHPECLPQAMNITCTGRGPDNCIQCAHYIDGPHCVKTCPAGVMGENNTLVWKYADAGHVCHLCHPNCTYGCTGPGLEGCPTNGPKIPSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREATSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGSQYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAEGGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERLPQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTDSNFYRALMDEEDMDDVVDADEYLIPQQGFFSSPSTSRTPLLSSLSATSNNSTVACIDRNGLQSCPIKEDSFLQRYSSDPTGALTEDSIDDTFLPVPEYINQSVPKRPAGSVQNPVYHNQPLNPAPSRDPHYQDPHSTAVGNPEYLNTVQPTCVNSTFDSPAHWAQKGSHQISLDNPDYQQDFFPKEAKPNGIFKGSTAENAEYLRVAPQSSEFIGA",
                affinity_value_nM=5.0,
            ),
        ])
    )
    combined_df = pd.concat([base_df, delta_df], ignore_index=True)

    base_pq = work_dir / "base_uni.parquet"
    delta_pq = work_dir / "delta_uni.parquet"
    comb_pq = work_dir / "comb_uni.parquet"
    pq.write_table(pa.Table.from_pandas(base_df, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(base_pq))
    pq.write_table(pa.Table.from_pandas(delta_df, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(delta_pq))
    pq.write_table(pa.Table.from_pandas(combined_df, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(comb_pq))

    op5 = FreezeBlindOperator(num_buckets=4, batch_size=10, compression="zstd")
    base_dir = work_dir / "v1_out"
    out_v1, _, m_v1 = op5.full_rebuild(base_pq, base_dir)
    frozen_v1 = FrozenCodeRegistry.from_directory(base_dir)

    # Incremental delta merge vs Full rebuild from combined
    inc_dir = work_dir / "v2_inc"
    full_dir = work_dir / "v2_full"
    out_inc, drift_inc, m_inc = op5.incremental_delta_merge(
        base_pair_full_parquet=out_v1["pair_unique_full"],
        delta_unified_parquet=delta_pq,
        out_dir=inc_dir,
        frozen_registry=frozen_v1,
        base_unified_parquet=base_pq,
    )
    out_full, drift_full, m_full = op5.full_rebuild(comb_pq, full_dir, frozen_registry=frozen_v1)

    df_inc = pq.read_table(str(out_inc["pair_unique_full"])).to_pandas().sort_values("record_id").reset_index(drop=True)
    df_full = pq.read_table(str(out_full["pair_unique_full"])).to_pandas().sort_values("record_id").reset_index(drop=True)
    assert len(df_inc) == len(df_full) == 3
    assert df_inc["record_id"].tolist() == df_full["record_id"].tolist()
    assert df_inc["target_code"].tolist() == df_full["target_code"].tolist()
    assert df_inc["source_code"].tolist() == df_full["source_code"].tolist()
    assert df_inc["origin_lab_code"].tolist() == df_full["origin_lab_code"].tolist()
    assert np.allclose(df_inc["affinity_value_nM"].to_numpy(), df_full["affinity_value_nM"].to_numpy(), rtol=1e-9)
    # Check colliding B1 has exact gmean(10, 40) = 20.0 nM and n_merged = 2
    row_b1 = df_inc[df_inc["record_id"] == "B1"].iloc[0]
    assert int(row_b1["n_merged_measurements"]) == 2 and abs(float(row_b1["affinity_value_nM"]) - 20.0) < 1e-6

    # Negative test: verify_zero_frozen_code_drift MUST raise FrozenCodeDriftError on mutation
    bad_tmap = pd.read_parquet(out_inc["target_mapping"]).copy()
    bad_tmap.loc[0, "target_sequence"] = "MUTATEDSEQ"
    drift_caught = False
    try:
        verify_zero_frozen_code_drift(
            frozen_v1,
            bad_tmap,
            pd.read_parquet(out_inc["source_mapping"]),
            pd.read_parquet(out_inc["origin_mapping"]),
            pd.read_csv(out_inc["dataset_mapping"], dtype=str).fillna(""),
        )
    except FrozenCodeDriftError:
        drift_caught = True
    assert drift_caught, "FrozenCodeDriftError was not raised on mutated target_code!"

    # AdversarialGate PASS check on clean incremental & full outputs
    gate = AdversarialGate()
    v_inc = gate.audit_output_directory(inc_dir, frozen_baseline=frozen_v1)
    assert v_inc.passed, f"Clean incremental output failed AdversarialGate: {v_inc.errors}"
    v_full = gate.audit_output_directory(full_dir, frozen_baseline=frozen_v1)
    assert v_full.passed, f"Clean full output failed AdversarialGate: {v_full.errors}"

    # Verify .pdb was scrubbed from cdr_or_core_motif in blinded output
    blind_df = pq.read_table(str(out_inc["pair_unique_blinded"])).to_pandas()
    assert (blind_df["cdr_or_core_motif"] == "").all()
    for col in CLEARED_METADATA_COLUMNS:
        assert (blind_df[col] == "").all(), f"Blinded column {col} not cleared"

    # Negative AdversarialGate injection suite (MUST return FAIL on every defect class!)
    defect_catches: Dict[str, bool] = {}

    # (a) Invalid SMILES
    d_bad_smi = base_df.copy()
    d_bad_smi.loc[0, "binder_seq_or_smiles"] = "NOT_A_SMILES@@@"
    defect_catches["invalid_smiles"] = not gate.audit_unified_dataframe(d_bad_smi).passed

    # (b) Thermodynamic pAffinity mismatch
    d_bad_thermo = base_df.copy()
    d_bad_thermo.loc[0, "pAffinity"] = 3.0
    defect_catches["thermo_mismatch"] = not gate.audit_unified_dataframe(d_bad_thermo).passed

    # (c) Decade bin-midpoint {550, 5500} trap
    bin_rows = [
        _make_record(
            record_id=f"BIN_{i}",
            original_source_type="Patent",
            normalized_ref_id="PATENT:US9999999B2",
            experiment_origin_lab_or_company="Test Pharma (Patent Assignee)",
            affinity_value_nM=550.0 if i % 2 == 0 else 5500.0,
        )
        for i in range(14)
    ]
    defect_catches["bin_midpoint_550_5500"] = not gate.audit_unified_dataframe(enforce_unified_dataframe(pd.DataFrame(bin_rows))).passed

    # (d) Constant uncensored column trap
    const_rows = [
        _make_record(
            record_id=f"CST_{i}",
            original_source_type="Patent",
            normalized_ref_id="PATENT:US8888888B2",
            experiment_origin_lab_or_company="Test Pharma (Patent Assignee)",
            affinity_value_nM=20.0,
            assay_conditions_or_replicate="Col=Enzyme_Conc_nM",
        )
        for i in range(10)
    ]
    defect_catches["constant_uncensored_col"] = not gate.audit_unified_dataframe(enforce_unified_dataframe(pd.DataFrame(const_rows))).passed

    # (e) Forbidden kinetic / RU / optical nm regex
    d_forb = base_df.copy()
    d_forb.loc[0, "assay_conditions_or_replicate"] = "Col=Antibody Loading (nm)"
    defect_catches["forbidden_nm_loading"] = not gate.audit_unified_dataframe(d_forb).passed
    d_forb_ru = base_df.copy()
    d_forb_ru.loc[0, "assay_conditions_or_replicate"] = "Col=Antigen Bound (RU)"
    defect_catches["forbidden_ru_bound"] = not gate.audit_unified_dataframe(d_forb_ru).passed

    # (f) Disguised aggregator origin
    d_agg = base_df.copy()
    d_agg.loc[0, "experiment_origin_lab_or_company"] = "BindingDB Depositor"
    defect_catches["aggregator_disguise"] = not gate.audit_unified_dataframe(d_agg).passed

    # (g) Blinded metadata leak
    bad_blind = blind_df.copy()
    bad_blind.loc[0, "target_uniprot_id"] = "P04626"
    v_leak = gate.audit_pair_unique_and_blinded(
        full_df=pq.read_table(str(out_inc["pair_unique_full"])).to_pandas(),
        blind_df=bad_blind,
        map_df=pd.read_parquet(out_inc["target_mapping"]),
        src_map_df=pd.read_parquet(out_inc["source_mapping"]),
        org_map_df=pd.read_parquet(out_inc["origin_mapping"]),
        ds_map_df=pd.read_csv(out_inc["dataset_mapping"], dtype=str).fillna(""),
        frozen_baseline=frozen_v1,
    )
    defect_catches["blinded_metadata_leak"] = not v_leak.passed

    assert all(defect_catches.values()), f"Some adversarial traps were missed: {defect_catches}"
    return {
        "status": "PASS",
        "drift_inc": drift_inc,
        "defect_catches": defect_catches,
        "inc_sec": round(m_inc.elapsed_sec, 4),
        "full_sec": round(m_full.elapsed_sec, 4),
    }


# ---------------------------------------------------------------------------
# Suite B: Real 100,000-Row Stratified Read-Only Slice of Live OmniBio Parquet
# ---------------------------------------------------------------------------
def extract_stratified_real_100k_slice(src_pq: Path, dst_pq: Path, target_rows: int = 100_000) -> Dict[str, Any]:
    """
    Read-only stratified extraction of exactly `target_rows` rows across ALL row groups
    of `omnibio_multimillion_unified.parquet` so all 6 modalities & source types are covered.
    """
    pf = pq.ParquetFile(str(src_pq))
    n_rg = pf.num_row_groups
    per_rg = max(1, target_rows // n_rg)
    chunks: List[pd.DataFrame] = []
    collected = 0

    for rg_idx in range(n_rg):
        if collected >= target_rows:
            break
        rg_rows = pf.metadata.row_group(rg_idx).num_rows
        take = min(rg_rows, per_rg if rg_idx < n_rg - 1 else target_rows - collected)
        if take <= 0:
            continue
        tbl = pf.read_row_group(rg_idx)
        df_rg = tbl.slice(0, take).to_pandas()
        chunks.append(df_rg)
        collected += len(df_rg)

    # Top up from RG 0 / RG 40 if rounding left < target_rows
    rg_cursor = 0
    while collected < target_rows and rg_cursor < n_rg:
        need = target_rows - collected
        rg_rows = pf.metadata.row_group(rg_cursor).num_rows
        if rg_rows > per_rg:
            extra = min(need, rg_rows - per_rg)
            df_ex = pf.read_row_group(rg_cursor).slice(per_rg, extra).to_pandas()
            chunks.append(df_ex)
            collected += len(df_ex)
        rg_cursor += 1

    slice_df = pd.concat(chunks, ignore_index=True).iloc[:target_rows].reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(slice_df, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(dst_pq), compression="zstd")
    return {
        "rows": len(slice_df),
        "modalities": {str(k): int(v) for k, v in slice_df["modality"].value_counts().items()},
        "source_types": {str(k): int(v) for k, v in slice_df["original_source_type"].value_counts().items()},
    }


def test_real_100k_pipeline(work_dir: Path) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    if not LIVE_UNIFIED_PARQUET.exists():
        raise FileNotFoundError(f"Live unified Parquet not found: {LIVE_UNIFIED_PARQUET}")

    slice_pq = work_dir / "real_100k_slice.parquet"
    slice_info = extract_stratified_real_100k_slice(LIVE_UNIFIED_PARQUET, slice_pq, target_rows=100_000)
    assert slice_info["rows"] == 100_000
    assert len(slice_info["modalities"]) >= 5, f"Expected broad modality coverage, got {slice_info['modalities']}"

    # Op 1: StreamIngestOperator on 100K real rows
    ingested_pq = work_dir / "real_100k_ingested.parquet"
    op1 = StreamIngestOperator(batch_size=50_000, n_workers=4, max_remapped_size=250_000, compression="zstd")
    m1 = op1.ingest_parquet(slice_pq, ingested_pq, canonicalize_smiles=True, drop_invalid_rows=False, exact_dedup=False)
    assert m1.rows_in == 100_000 and m1.rows_out == 100_000

    # Op 2: PhysicsExtractOperator + Op 3: ResolveLineageOperator on ingested 100K DataFrame
    df_100k = pq.read_table(str(ingested_pq)).to_pandas()
    op2 = PhysicsExtractOperator()
    _, phys_summary, m2 = op2.filter_dataframe(df_100k, drop_violations=False)
    assert phys_summary.passed, f"Real 100K slice failed Sigma_phys: {phys_summary.to_dict()}"

    op3 = ResolveLineageOperator()
    df_lin, m3 = op3.resolve_dataframe(df_100k)
    assert m3.extra["disguises_purged"] == 0, f"Unexpected disguised origins in live V4 slice: {m3.extra}"

    # AdversarialGate on real 100K unified slice (strict on GP_* mined patents; legacy upstream noted as warnings)
    gate = AdversarialGate(max_smiles_check=25_000)
    v_uni = gate.audit_unified_dataframe(df_lin, target_name="real_100k_unified", strict_patent_gates=False)
    assert v_uni.passed, f"Real 100K unified slice failed AdversarialGate: {v_uni.errors}"
    gp_sub = df_lin[df_lin["dataset_id"].str.startswith("GP_")].reset_index(drop=True)
    if not gp_sub.empty:
        v_gp = gate.audit_unified_dataframe(gp_sub, target_name="real_100k_gp_patents_strict", check_isonitrile=True, strict_patent_gates=True)
        assert v_gp.passed, f"Real GP_* patent subset failed STRICT AdversarialGate: {v_gp.errors}"

    # Split 100K (resolved) into 80K base + 20K delta to test BOTH full_rebuild AND incremental_delta_merge on identical inputs!
    resolved_100k_pq = work_dir / "real_100k_resolved.parquet"
    base_80k_pq = work_dir / "real_80k_base.parquet"
    delta_20k_pq = work_dir / "real_20k_delta.parquet"
    pq.write_table(pa.Table.from_pandas(df_lin, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(resolved_100k_pq))
    pq.write_table(pa.Table.from_pandas(df_lin.iloc[:80_000].reset_index(drop=True), schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(base_80k_pq))
    pq.write_table(pa.Table.from_pandas(df_lin.iloc[80_000:].reset_index(drop=True), schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(delta_20k_pq))

    # Op 4 standalone benchmark (B=8 buckets, ZSTD) on full 100K
    op4 = PartitionDedupOperator(num_buckets=8, batch_size=50_000, compression="zstd")
    dedup_100k_pq = work_dir / "real_100k_dedup.parquet"
    _tinfo, _dsc, m4 = op4.run_parquet(resolved_100k_pq, dedup_100k_pq, work_dir=work_dir / "op4_work")
    assert 0 < m4.rows_out <= 100_000

    # Op 5: Full rebuild on 80K -> Freeze -> Incremental delta merge (+20K) vs Full rebuild (100K)
    op5 = FreezeBlindOperator(num_buckets=8, batch_size=50_000, compression="zstd")
    dir_80k = work_dir / "real_80k_out"
    out_80k, _, m5_base = op5.full_rebuild(base_80k_pq, dir_80k)
    frozen_80k = FrozenCodeRegistry.from_directory(dir_80k)

    dir_100k_inc = work_dir / "real_100k_inc"
    dir_100k_full = work_dir / "real_100k_full"
    out_inc, drift_inc, m5_inc = op5.incremental_delta_merge(
        base_pair_full_parquet=out_80k["pair_unique_full"],
        delta_unified_parquet=delta_20k_pq,
        out_dir=dir_100k_inc,
        frozen_registry=frozen_80k,
        base_unified_parquet=base_80k_pq,
    )
    out_full, drift_full, m5_full = op5.full_rebuild(
        unified_parquet=resolved_100k_pq,
        out_dir=dir_100k_full,
        frozen_registry=frozen_80k,
    )

    n_inc = pq.ParquetFile(str(out_inc["pair_unique_full"])).metadata.num_rows
    n_full = pq.ParquetFile(str(out_full["pair_unique_full"])).metadata.num_rows
    assert n_inc == n_full == m4.rows_out, f"Pair count mismatch: inc={n_inc}, full={n_full}, op4={m4.rows_out}"
    for k in ("unique_targets", "unique_sources", "unique_origins", "unique_datasets"):
        assert m5_inc.extra[k] == m5_full.extra[k], f"Incremental vs full mismatch on {k}: {m5_inc.extra[k]} vs {m5_full.extra[k]}"

    # AdversarialGate verification on BOTH incremental and full 100K outputs against 80K frozen baseline
    v_inc = gate.audit_output_directory(dir_100k_inc, frozen_baseline=frozen_80k)
    assert v_inc.passed, f"Real 100K incremental output failed AdversarialGate: {v_inc.errors}"
    v_full = gate.audit_output_directory(dir_100k_full, frozen_baseline=frozen_80k)
    assert v_full.passed, f"Real 100K full output failed AdversarialGate: {v_full.errors}"

    return {
        "status": "PASS",
        "slice_info": slice_info,
        "op1_ingest": m1.to_dict(),
        "op2_physics": m2.to_dict(),
        "op3_lineage": m3.to_dict(),
        "op4_dedup": m4.to_dict(),
        "op5_base80k_full": m5_base.to_dict(),
        "op5_100k_incremental": m5_inc.to_dict(),
        "op5_100k_full_rebuild": m5_full.to_dict(),
        "gate_unified": {"verdict": v_uni.verdict, "smiles_checked": v_uni.checks["smiles"]["checked_unique_smiles"]},
        "gate_100k_inc": {
            "verdict": v_inc.verdict,
            "unique_pairs": v_inc.checks["pair_uniqueness"]["unique_pairs_full"],
            "leaks": v_inc.checks["blinding_leakage"]["total_leaks"],
            "drift": drift_inc,
        },
        "gate_100k_full": {
            "verdict": v_full.verdict,
            "unique_pairs": v_full.checks["pair_uniqueness"]["unique_pairs_full"],
            "leaks": v_full.checks["blinding_leakage"]["total_leaks"],
            "drift": drift_full,
        },
    }


def run_all_selftests() -> Dict[str, Any]:
    t0 = time.perf_counter()
    work_dir = Path(tempfile.mkdtemp(prefix="omnibio_selftest_"))
    try:
        report: Dict[str, Any] = {}
        print("[1/6] Running Op1 StreamIngestOperator synthetic tests ...", flush=True)
        report["suite_a_op1_stream_ingest"] = test_op1_stream_ingest(work_dir / "op1")
        print("[2/6] Running Op2 PhysicsExtractOperator synthetic tests ...", flush=True)
        report["suite_a_op2_physics_extract"] = test_op2_physics_extract()
        print("[3/6] Running Op3 ResolveLineageOperator synthetic tests ...", flush=True)
        report["suite_a_op3_resolve_lineage"] = test_op3_resolve_lineage()
        print("[4/6] Running Op4 PartitionDedupOperator synthetic tests ...", flush=True)
        report["suite_a_op4_partition_dedup"] = test_op4_partition_dedup(work_dir / "op4")
        print("[5/6] Running Op5 FreezeBlindOperator + AdversarialGate synthetic & negative tests ...", flush=True)
        report["suite_a_op5_freeze_blind_gate"] = test_op5_freeze_blind_and_adversarial_gate(work_dir / "op5")
        print("[6/6] Running Suite B: Real 100,000-row read-only slice end-to-end test ...", flush=True)
        report["suite_b_real_100k_slice"] = test_real_100k_pipeline(work_dir / "real100k")
        report["overall_verdict"] = "PASS"
        report["total_elapsed_sec"] = round(time.perf_counter() - t0, 3)
        return report
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    summary = run_all_selftests()
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print("\nALL OMNIBIO_SYS SELFTESTS PASSED (verdict=PASS)!")
