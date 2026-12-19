#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Independent Adversarial QA & PVLDB Vol. 20 [Scalable Data Science] Track Verification Suite
for `OmniBio_PVLDB2027_Paper/`.

Strictly read-only on all production/benchmark/manuscript directories.
Enforces ALL PVLDB Vol. 20 [Scalable Data Science] Hard Verification Gates:
  Gate 1: `omnibio_sys` Operator Invariants + DuckDB Hybrid Backend Bit/Value Parity
  Gate 2: All 12 Result Files Integrity (Exp 1, 1-Steelman, 2, 2B+JSONLs, 2C Frontier+JSONL, 3, 3B, 4, 5) & Live Disk Parity
  Gate 3: Zero Hand-Copied Numbers & Full Table / Manuscript Numerical Parity (incl. Gemini 4 Neon & 2.39 GiB Scratch)
  Gate 4: Official PVLDB Vol. 20 [Scalable Data Science] Format, Archived 12p Draft & Strict <=8-Page Body Limit
  Gate 5: 100% Offline Dashboard & MLCommons Croissant 1.0 Metadata (All 11 Distributions SHA-256 + Schemas)
  Gate 6: Zero-Overlap & Production Sibling Directory Integrity
  Gate 7: Independent PVLDB Vol. 20 [Scalable Data Science] Reviewer-Bar Structural Audit
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import omnibio_sys as ob

# ---------------------------------------------------------------------------
# Verified Live Corpus Constants
# ---------------------------------------------------------------------------
EXPECTED_UNIFIED_ROWS = 14_137_416
EXPECTED_PAIR_UNIQUE_ROWS = 11_647_306
EXPECTED_TGT_CODES = 52_188
EXPECTED_SRC_CODES = 81_321
EXPECTED_ORG_CODES = 45_245
EXPECTED_PROV_MASTER_ROWS = 174_742
EXPECTED_DATASETS = 114
EXPECTED_PATENTS = 16_357
EXPECTED_RECALL18_PATENTS = 18
EXPECTED_RECALL18_GOLD_ROWS = 2_747
EXPECTED_RECALL18_IN_WINDOW_ROWS = 789
EXPECTED_LLM_COMPLETIONS = 36
EXPECTED_FRONTIER_LLM_COMPLETIONS = 36
EXPECTED_FRONTIER_MODEL_ID = "Gemini 4 Neon"


@pytest.fixture(scope="session")
def exp2c_frontier_json(results_dir: Path) -> Dict[str, Any]:
    p = results_dir / "exp2c_frontier_llm_results.json"
    assert p.exists(), f"Required frontier LLM results JSON missing: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def exp2c_frontier_jsonl(results_dir: Path) -> List[Dict[str, Any]]:
    p = results_dir / "exp2c_frontier_llm_completions.jsonl"
    assert p.exists(), f"Required frontier LLM completions JSONL missing: {p}"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _walk_invalid_json_values(obj: Any, path: str = "") -> List[Tuple[str, str]]:
    """Recursively scan JSON structures for NaN, Inf, or placeholder tokens."""
    bad: List[Tuple[str, str]] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append((path, repr(obj)))
    elif isinstance(obj, str):
        for tok in ("TBD", "TODO", "XXX", "PLACEHOLDER"):
            if re.search(rf"\b{tok}\b", obj):
                bad.append((path, obj[:100]))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_walk_invalid_json_values(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            bad.extend(_walk_invalid_json_values(v, f"{path}[{idx}]"))
    return bad


def _stream_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_clean_unified_rows(n: int = 16) -> pd.DataFrame:
    """Construct a valid 39-column unified DataFrame passing all AdversarialGate checks."""
    erlotinib = "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        val_nm = float(10.0 + i * 3.7)
        paff = 9.0 - math.log10(val_nm)
        dg = ob.R_KCAL * (273.15 + 25.0) * math.log(val_nm * 1e-9)
        is_sm = (i % 2 == 0)
        seq_ab = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAK" + "A" * (i % 5)
        rows.append(
            {
                "record_id": f"SYN_REC_{i:04d}",
                "dataset_id": "GP_SYN_AUDIT",
                "modality": "Small Molecule" if is_sm else "Antibody",
                "binder_format": "Small_Molecule" if is_sm else "IgG_VH_VL",
                "ligand_or_binder_type": "Small_Molecule" if is_sm else "Antibody",
                "platform_or_assay": "SPR_Biacore_T200",
                "experimental_method": "SPR",
                "measurement_scope": "Binding_Affinity",
                "affinity_metric_type": "Kd",
                "affinity_value_nM": val_nm,
                "pAffinity": paff,
                "delta_g_kcal_mol": dg,
                "enrichment_score": np.nan,
                "assay_temperature_C": 25.0,
                "assay_conditions_or_replicate": f"Table2;Col=Kd_nM;rep={i}",
                "binder_seq_or_smiles": erlotinib if is_sm else seq_ab,
                "binder_chain2_seq": "" if is_sm else "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK",
                "ligand_ccd": "",
                "binder_representation_format": "Canonical_SMILES" if is_sm else "AA_Sequence",
                "cdr_or_core_motif": "",
                "target_id": f"UNIPROT:P00{i:03d}",
                "target_name": f"TargetProtein_{i}",
                "target_sequence": "MKTLLLTLVVVTIVCLDLGYT" + "ACDEFGHIKLMNPQRSTVWY" * 4 + ("A" * i),
                "target_pdb_id": "1ABC",
                "target_uniprot_id": f"P00{i:03d}",
                "original_source_type": "Patent",
                "original_reference_id": f"US11{i:05d}B2",
                "normalized_ref_id": f"PATENT:US11{i:05d}B2",
                "experiment_origin_lab_or_company": "Biolipox AB" if i == 0 else f"PharmaLab_{i} Inc.",
                "original_title_or_patent_title": f"Inhibitors of Target {i}",
                "open_access_source_url": f"https://patents.google.com/patent/US11{i:05d}B2/en",
                "source_citation": f"US11{i:05d}B2",
                "source_location": "Table 2",
                "aggregator_source": "GooglePatents_Direct",
                "binding_label": 1,
                "is_nonspecific": False,
                "split": "train",
                "seq_or_smiles": erlotinib if is_sm else seq_ab,
                "doi_or_pmid": f"PATENT:US11{i:05d}B2",
            }
        )
    return pd.DataFrame(rows)[ob.UNIFIED_COLUMNS]


def _extract_tex_numbers(tex_str: str) -> str:
    """Strip LaTeX formatting macros while preserving numeric text for parity checks."""
    cleaned = tex_str.replace("\\gate{}", "AdversarialGate").replace("\\sys{}", "OmniBio")
    for _ in range(4):
        cleaned = re.sub(r"\\(?:textbf|texttt|textsc|emph)\{([^{}]*)\}", r"\1", cleaned)
    cleaned = cleaned.replace("{,}", ",").replace("\\,", " ").replace("$", "")
    return cleaned


def _parse_leading_float(cell: str) -> float:
    """Extract the leading numeric value from a cleaned LaTeX table cell."""
    m = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", cell)
    assert m is not None, f"Could not parse numeric value from table cell: {cell!r}"
    return float(m.group(0).replace(",", ""))


def _parse_latex_table_rows(tex_path: Path) -> List[List[str]]:
    """Parse standard multi-column data rows from a LaTeX booktabs table file."""
    txt = tex_path.read_text(encoding="utf-8")
    rows: List[List[str]] = []
    for raw in txt.splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if any(
            line.startswith(cmd)
            for cmd in (
                "\\begin",
                "\\end",
                "\\centering",
                "\\caption",
                "\\label",
                "\\footnotesize",
                "\\scriptsize",
                "\\setlength",
                "\\renewcommand",
                "\\toprule",
                "\\midrule",
                "\\bottomrule",
                "\\cmidrule",
                "\\vspace",
            )
        ):
            continue
        if line.startswith("\\multicolumn"):
            # Skip full-width banner lines (no '&'), but unpack multi-column row labels (e.g. \multicolumn{3}{@{}l}{B3b:...} & ...)
            if "&" not in line or not line.endswith("\\\\"):
                continue
            line = re.sub(r"^\\multicolumn\{\d+\}\{(?:[^{}]|\{[^{}]*\})*\}\{(.+?)\}\s*&", r"\1 &", line)
        if "&" in line and line.endswith("\\\\"):
            cells = [_extract_tex_numbers(c.strip()) for c in re.split(r"(?<!\\)&", line[:-2])]
            rows.append(cells)
    return rows


# ===========================================================================
# GATE 1: omnibio_sys Operator Invariants + DuckDB Hybrid Backend Parity
# ===========================================================================
class TestGate1OmnibioSysAndHybridDuckDB:
    def test_schema_39_and_44_column_contracts(self) -> None:
        assert len(ob.UNIFIED_ARROW_SCHEMA) == 39
        assert len(ob.UNIFIED_COLUMNS) == 39
        assert len(ob.PAIR_UNIQUE_ARROW_SCHEMA) == 44
        assert len(ob.PAIR_UNIQUE_COLUMNS) == 44
        assert ob.PAIR_UNIQUE_COLUMNS[:39] == ob.UNIFIED_COLUMNS
        assert ob.PAIR_UNIQUE_COLUMNS[39:] == [
            "target_code",
            "source_code",
            "origin_lab_code",
            "n_merged_measurements",
            "merged_methods_summary",
        ]
        assert len(ob.CLEARED_METADATA_COLUMNS) == 9
        assert len(ob.ALLOWED_MODALITIES) == 6
        assert len(ob.ALLOWED_ORIGINAL_SOURCE_TYPES) == 6

    def test_precedence_lattice_determinism_permutation_and_idempotence(self) -> None:
        lat = ob.PrecedenceLattice()
        frozen_win_hash = lat._rid_hash12("R_WIN_FROZEN")
        records = [
            {
                "record_id": "R_UNRES",
                "original_source_type": "Unresolved_Secondary",
                "normalized_ref_id": "",
                "experiment_origin_lab_or_company": "",
                "modality": "Antibody",
                "affinity_metric_type": "Kd",
                "experimental_method": "SPR",
                "affinity_value_nM": 0.5,
                "delta_g_kcal_mol": -12.7,
                "_pair_digest": b"\x01" * 16,
            },
            {
                "record_id": "R_IC50_ELISA",
                "original_source_type": "Primary_Literature",
                "normalized_ref_id": "DOI:10.1000/a",
                "experiment_origin_lab_or_company": "Lab A",
                "modality": "Antibody",
                "affinity_metric_type": "IC50",
                "experimental_method": "ELISA",
                "affinity_value_nM": 1.0,
                "delta_g_kcal_mol": -12.3,
                "_pair_digest": b"\x01" * 16,
            },
            {
                "record_id": "R_KD_SPR_B",
                "original_source_type": "Primary_Literature",
                "normalized_ref_id": "DOI:10.1000/b",
                "experiment_origin_lab_or_company": "Lab B",
                "modality": "Antibody",
                "affinity_metric_type": "Kd",
                "experimental_method": "SPR",
                "affinity_value_nM": 4.0,
                "delta_g_kcal_mol": -11.4,
                "_pair_digest": b"\x01" * 16,
            },
            {
                "record_id": "R_KD_SPR_A",
                "original_source_type": "Primary_Literature",
                "normalized_ref_id": "DOI:10.1000/b",
                "experiment_origin_lab_or_company": "Lab B",
                "modality": "Antibody",
                "affinity_metric_type": "Kd",
                "experimental_method": "SPR",
                "affinity_value_nM": 16.0,
                "delta_g_kcal_mol": -10.6,
                "_pair_digest": b"\x01" * 16,
            },
            {
                "record_id": "R_WIN_FROZEN",
                "original_source_type": "Patent",
                "normalized_ref_id": "PATENT:US999B2",
                "experiment_origin_lab_or_company": "FrozenLab",
                "modality": "Small Molecule",
                "affinity_metric_type": "IC50",
                "experimental_method": "ELISA",
                "affinity_value_nM": 20.0,
                "delta_g_kcal_mol": -10.5,
                "_pair_digest": b"\x01" * 16,
            },
        ]

        rng = random.Random(2027)
        orders_no_frozen = set()
        for _ in range(40):
            perm = list(records)
            rng.shuffle(perm)
            s = lat.attach_and_sort(pd.DataFrame(perm))
            orders_no_frozen.add(tuple(s["record_id"].tolist()))
        assert len(orders_no_frozen) == 1
        assert next(iter(orders_no_frozen))[0] == "R_KD_SPR_A"

        orders_frozen = set()
        for _ in range(40):
            perm = list(records)
            rng.shuffle(perm)
            s = lat.attach_and_sort(pd.DataFrame(perm), frozen_winner_rid_hashes={frozen_win_hash})
            orders_frozen.add(tuple(s["record_id"].tolist()))
        assert len(orders_frozen) == 1
        assert next(iter(orders_frozen))[0] == "R_WIN_FROZEN"

        df = _make_clean_unified_rows(6)
        dup0, dup1, dup2 = df.iloc[0].copy(), df.iloc[0].copy(), df.iloc[0].copy()
        dup0["record_id"], dup0["affinity_value_nM"] = "DUP_A", 4.0
        dup1["record_id"], dup1["affinity_value_nM"] = "DUP_B", 16.0
        dup2["record_id"], dup2["affinity_value_nM"] = "DUP_C", 64.0
        for row in (dup0, dup1, dup2):
            row["pAffinity"] = 9.0 - math.log10(row["affinity_value_nM"])
            row["delta_g_kcal_mol"] = ob.R_KCAL * 298.15 * math.log(row["affinity_value_nM"] * 1e-9)
        in_df = pd.concat([df.iloc[1:], pd.DataFrame([dup2, dup0, dup1])], ignore_index=True)

        op = ob.PartitionDedupOperator(num_buckets=4)
        out1, _ = op.dedup_dataframe(in_df)
        assert len(out1) == 6
        win_row = out1[out1["record_id"] == "DUP_A"].iloc[0]
        assert int(win_row["n_merged_measurements"]) == 3
        assert math.isclose(float(win_row["affinity_value_nM"]), 16.0, rel_tol=1e-6)
        assert math.isclose(float(win_row["pAffinity"]), 9.0 - math.log10(16.0), abs_tol=1e-6)

        out2, _ = op.dedup_dataframe(out1[ob.UNIFIED_COLUMNS].sample(frac=1.0, random_state=7).reset_index(drop=True))
        assert len(out2) == len(out1)
        m1 = out1.sort_values("record_id").reset_index(drop=True)
        m2 = out2.sort_values("record_id").reset_index(drop=True)
        assert list(m1["record_id"]) == list(m2["record_id"])
        assert np.allclose(m1["affinity_value_nM"].to_numpy(), m2["affinity_value_nM"].to_numpy(), rtol=1e-9)

    def test_physics_constraint_registry_non_bio_extensibility(self) -> None:
        reg = ob.PhysicsConstraintRegistry()
        reg.register_predicate(
            name="faradaic_efficiency_bounds",
            violation_mask_fn=lambda df: (df["faradaic_eff_pct"] < 0.0) | (df["faradaic_eff_pct"] > 100.0),
            domain="materials_catalysis",
            description="Faradaic efficiency must lie in [0, 100]%",
            sample_col="catalyst_id",
        )
        reg.register_predicate(
            name="positive_tof",
            violation_mask_fn=lambda df: df["tof_s_inv"] <= 0.0,
            domain="materials_catalysis",
            description="Turnover frequency must be strictly positive",
            sample_col="catalyst_id",
        )
        reg.register_predicate(
            name="clinical_dose_bound",
            violation_mask_fn=lambda df: df["faradaic_eff_pct"] > 50.0,
            domain="clinical_trials",
            description="Unrelated domain rule",
        )
        df_cat = pd.DataFrame(
            {
                "catalyst_id": ["Cu_NP_1", "Ag_Bad_FE", "Au_Neg_TOF", "Pt_OK"],
                "faradaic_eff_pct": [91.5, 104.2, 62.0, 88.0],
                "tof_s_inv": [1.4, 0.8, -0.1, 3.2],
            }
        )
        summary = reg.evaluate(df_cat, domains=["materials_catalysis"])
        assert not summary.passed
        assert summary.total_rows == 4 and summary.passing_rows == 2 and summary.violated_rows == 2
        assert summary.pass_mask.tolist() == [True, False, False, True]
        assert summary.results["faradaic_efficiency_bounds"].samples == ["Ag_Bad_FE"]
        assert summary.results["positive_tof"].samples == ["Au_Neg_TOF"]
        assert "clinical_dose_bound" not in summary.results

        reg.set_enabled("positive_tof", False)
        s2 = reg.evaluate(df_cat, domains=["materials_catalysis"])
        assert s2.passing_rows == 3 and s2.violated_rows == 1

    def test_lcms_adduct_and_isotopologue_mass_balance(self) -> None:
        aspirin = "CC(=O)Oc1ccccc1C(=O)O"
        peaks = ob.compute_lcms_adduct_peaks(aspirin)
        assert "[M+H]+_exact" in peaks and "[M+Na]+" in peaks and "[M+K]+" in peaks and "[M+NH4]+" in peaks
        assert len(peaks) >= 10
        for adduct_key in ("[M+H]+_exact", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H]-_exact"):
            ok, matched_name, diff = ob.matches_reported_mz(aspirin, [peaks[adduct_key]])
            assert ok, f"Failed LC-MS adduct {adduct_key}: {matched_name}, diff={diff}"
            assert diff is not None and abs(diff) <= 0.05

        big_mol = "CC(C)CC(=O)Nc1ccc(-c2ccc(C(=O)N3CCN(c4ccc(OCCOCCOCC(=O)Nc5ccccc5)cc4)CC3)cc2)cc1"
        big_peaks = ob.compute_lcms_adduct_peaks(big_mol)
        assert "[M+2H]2+_exact" in big_peaks
        ok_2h, _, _ = ob.matches_reported_mz(big_mol, [big_peaks["[M+2H]2+_exact"]])
        assert ok_2h

        chlorobenzene = "Clc1ccccc1"
        cl_peaks = ob.compute_lcms_adduct_peaks(chlorobenzene)
        assert ob.matches_reported_mz(chlorobenzene, [cl_peaks["[M+H]+_exact"] + 1.99705])[0]

        bromobenzene = "Brc1ccccc1"
        br_peaks = ob.compute_lcms_adduct_peaks(bromobenzene)
        assert ob.matches_reported_mz(bromobenzene, [br_peaks["[M+H]+_exact"] + 1.99795])[0]

        assert not ob.matches_reported_mz(aspirin, [peaks["[M+H]+_exact"] + 47.5])[0]

    def test_smarts_isonitrile_intermediate_and_macrocycle_quarantine(self) -> None:
        erlotinib = "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"
        can_ok, reason_ok = ob.quarantine_small_molecule_smiles(erlotinib)
        assert can_ok != "" and reason_ok == "ok"
        cases = [
            ("[C-]#[N+]c1ccc(-c2ccc(C(=O)N3CCOCC3)cc2)cc1", "isonitrile"),
            ("CC(C)(C)OC(=O)Nc1ccc(-c2ccc(C(=O)N3CCOCC3)cc2)cc1", "boc"),
            ("CC1(C)OB(c2ccc(-c3ccc(C(=O)N4CCOCC4)cc3)cc2)OC1(C)C", "bpin"),
            ("O=C(OCC1c2ccccc2-c2ccccc21)Nc1ccccc1", "fmoc"),
            ("C[Si](C)(C)c1ccc(-c2ccc(C(=O)N3CCOCC3)cc2)cc1", "Si"),
        ]
        for smi, expected_substr in cases:
            can, reason = ob.quarantine_small_molecule_smiles(smi)
            assert can == "" and expected_substr.lower() in reason.lower()

        linear_dithiol = "N[C@@H](CS)C(=O)N[C@@H](C)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CS)C(=O)O"
        ok_pep, _, _, _ = ob.validate_macrocyclic_peptide_smiles(linear_dithiol, reject_uncyclized_dithiol=True)
        assert not ok_pep

    def test_frozen_code_drift_error_on_mutated_or_missing_codes(self) -> None:
        frozen = ob.FrozenCodeRegistry(
            tkey_to_code={"MKTSEQ1": "TGT_000001"},
            code_to_tkey={"TGT_000001": "MKTSEQ1"},
            max_tgt_num=1,
            src_to_code={"DOI:10.1/a": "SRC_000001"},
            code_to_src={"SRC_000001": "DOI:10.1/a"},
            max_src_num=1,
            org_to_code={"LabAlpha": "ORG_000001"},
            code_to_org={"ORG_000001": "LabAlpha"},
            max_org_num=1,
            ds_to_code={"DS_MAIN": "DS_001"},
            code_to_ds={"DS_001": "DS_MAIN"},
            max_ds_num=1,
        )
        map_ok = pd.DataFrame(
            [
                {"target_code": "TGT_000001", "target_sequence": "MKTSEQ1", "target_ids": "T1"},
                {"target_code": "TGT_000002", "target_sequence": "MKTSEQ2", "target_ids": "T2"},
            ]
        )
        src_ok = pd.DataFrame([{"source_code": "SRC_000001", "normalized_ref_id": "DOI:10.1/a"}])
        org_ok = pd.DataFrame([{"origin_lab_code": "ORG_000001", "experiment_origin_lab_or_company": "LabAlpha"}])
        ds_ok = pd.DataFrame([{"dataset_code": "DS_001", "dataset_id": "DS_MAIN"}])

        rep = ob.verify_zero_frozen_code_drift(frozen, map_ok, src_ok, org_ok, ds_ok)
        assert rep["target_code"]["missing"] == 0 and rep["target_code"]["mutated"] == 0

        map_mut = map_ok.copy()
        map_mut.loc[0, "target_sequence"] = "MUTATED_SEQ"
        with pytest.raises(ob.FrozenCodeDriftError):
            ob.verify_zero_frozen_code_drift(frozen, map_mut, src_ok, org_ok, ds_ok)

        with pytest.raises(ob.FrozenCodeDriftError):
            ob.verify_zero_frozen_code_drift(frozen, map_ok, pd.DataFrame(columns=["source_code", "normalized_ref_id"]), org_ok, ds_ok)

        org_mut = org_ok.copy()
        org_mut.loc[0, "experiment_origin_lab_or_company"] = "LabBeta"
        with pytest.raises(ob.FrozenCodeDriftError):
            ob.verify_zero_frozen_code_drift(frozen, map_ok, src_ok, org_mut, ds_ok)

        ds_mut = ds_ok.copy()
        ds_mut.loc[0, "dataset_id"] = "DS_OTHER"
        with pytest.raises(ob.FrozenCodeDriftError):
            ob.verify_zero_frozen_code_drift(frozen, map_ok, src_ok, org_ok, ds_mut)

    def test_adversarial_gate_catches_all_8_injected_defect_classes(self) -> None:
        gate = ob.AdversarialGate(check_isonitrile_in_unified=True)
        clean_df = _make_clean_unified_rows(16)
        v_clean = gate.audit_unified_dataframe(clean_df, check_isonitrile=True, strict_patent_gates=True)
        assert v_clean.passed, f"Clean baseline failed AdversarialGate: {v_clean.errors}"

        d1 = clean_df.copy()
        d1.loc[0, "binder_seq_or_smiles"] = "NOT_A_VALID_SMILES(((("
        assert not gate.audit_unified_dataframe(d1, check_isonitrile=True).passed

        d2 = clean_df.copy()
        d2.loc[0, "binder_seq_or_smiles"] = "[C-]#[N+]c1ccccc1"
        assert not gate.audit_unified_dataframe(d2, check_isonitrile=True).passed

        d3 = clean_df.copy()
        d3.loc[0, "pAffinity"] = float(d3.loc[0, "pAffinity"]) + 2.5
        assert not gate.audit_unified_dataframe(d3, check_isonitrile=True).passed

        d4 = clean_df.copy()
        d4["normalized_ref_id"] = "PATENT:US7777777B2"
        vals = [550.0 if i % 2 == 0 else 5500.0 for i in range(len(d4))]
        d4["affinity_value_nM"] = vals
        d4["pAffinity"] = [9.0 - math.log10(v) for v in vals]
        d4["delta_g_kcal_mol"] = [ob.R_KCAL * 298.15 * math.log(v * 1e-9) for v in vals]
        assert not gate.audit_unified_dataframe(d4, check_isonitrile=True, strict_patent_gates=True).passed

        d5 = clean_df.copy()
        d5["normalized_ref_id"] = "PATENT:US8888888B2"
        d5["assay_conditions_or_replicate"] = "Table3;Col=ATP_Conc_uM"
        d5["affinity_value_nM"] = 400.0
        d5["pAffinity"] = 9.0 - math.log10(400.0)
        d5["delta_g_kcal_mol"] = ob.R_KCAL * 298.15 * math.log(400.0 * 1e-9)
        assert not gate.audit_unified_dataframe(d5, check_isonitrile=True, strict_patent_gates=True).passed

        d6a = clean_df.copy()
        d6a.loc[1, "assay_conditions_or_replicate"] = "Table4;Col=Loading (nm)"
        assert not gate.audit_unified_dataframe(d6a, check_isonitrile=True).passed
        d6b = clean_df.copy()
        d6b.loc[1, "assay_conditions_or_replicate"] = "Table4;Col=Bound (RU)"
        assert not gate.audit_unified_dataframe(d6b, check_isonitrile=True).passed

        d7 = clean_df.copy()
        d7.loc[2, "experiment_origin_lab_or_company"] = "BindingDB"
        assert not gate.audit_unified_dataframe(d7, check_isonitrile=True).passed

        dedup_df, _ = ob.PartitionDedupOperator(num_buckets=2).dedup_dataframe(clean_df)
        dedup_df["target_code"] = [f"TGT_{i+1:06d}" for i in range(len(dedup_df))]
        dedup_df["source_code"] = [f"SRC_{i+1:06d}" for i in range(len(dedup_df))]
        dedup_df["origin_lab_code"] = [f"ORG_{i+1:06d}" for i in range(len(dedup_df))]
        blind_ok = ob.DEFAULT_BLINDING_POLICY.apply(dedup_df, {"GP_SYN_AUDIT": "DS_001"})
        assert ob.DEFAULT_BLINDING_POLICY.audit_zero_leakage(blind_ok)["total_leaks"] == 0
        blind_leak = blind_ok.copy()
        blind_leak.loc[0, "target_uniprot_id"] = "P00533"
        assert ob.DEFAULT_BLINDING_POLICY.audit_zero_leakage(blind_leak)["total_leaks"] > 0

    def test_duckdb_hybrid_backend_matches_pandas_identically(self, tmp_path: Path) -> None:
        """Gate 1 (New SDS): Verify PartitionDedupOperator & FreezeBlindOperator bucket_backend='duckdb'
        match 'pandas' identically across unique pairs, winners, thermodynamics, AlphaSeq LOD,
        Folding_Stability, frozen_winner_rid_hashes, full_rebuild, and incremental_delta_merge."""
        erlotinib = "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"
        base = {
            "record_id": "R0",
            "dataset_id": "DS_HYB",
            "modality": "Antibody",
            "binder_format": "IgG_VH_VL",
            "ligand_or_binder_type": "Antibody",
            "platform_or_assay": "SPR",
            "experimental_method": "SPR",
            "measurement_scope": "Binding_Affinity",
            "affinity_metric_type": "Kd",
            "affinity_value_nM": 10.0,
            "pAffinity": 8.0,
            "delta_g_kcal_mol": ob.R_KCAL * 298.15 * math.log(10.0 * 1e-9),
            "enrichment_score": np.nan,
            "assay_temperature_C": 25.0,
            "assay_conditions_or_replicate": "rep1",
            "binder_seq_or_smiles": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMS",
            "binder_chain2_seq": "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLN",
            "ligand_ccd": "",
            "binder_representation_format": "AA_Sequence",
            "cdr_or_core_motif": "",
            "target_id": "UNIPROT:P00001",
            "target_name": "Target1",
            "target_sequence": "MKTLLLTLVVVTIVCLDLGYT" + "ACDEFGHIKLMNPQRSTVWY" * 3,
            "target_pdb_id": "1ABC",
            "target_uniprot_id": "P00001",
            "original_source_type": "Primary_Literature",
            "original_reference_id": "DOI:10.1000/1",
            "normalized_ref_id": "DOI:10.1000/1",
            "experiment_origin_lab_or_company": "Lab1",
            "original_title_or_patent_title": "Title1",
            "open_access_source_url": "https://example.org/1",
            "source_citation": "Cite1",
            "source_location": "Table 1",
            "aggregator_source": "Direct",
            "binding_label": 1,
            "is_nonspecific": False,
            "split": "train",
            "seq_or_smiles": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMS",
            "doi_or_pmid": "DOI:10.1000/1",
        }
        rows: List[Dict[str, Any]] = []
        # Group 1: 3-replicate Kd gmean (4, 16, 64 -> 16.0 nM) + lower-tier IC50 ELISA
        for rid, val, met, meth in [("G1_B", 16.0, "Kd", "SPR"), ("G1_A", 4.0, "Kd", "SPR"), ("G1_C", 64.0, "Kd", "SPR"), ("G1_LOW", 1.0, "IC50", "ELISA")]:
            rows.append(
                dict(
                    base,
                    record_id=rid,
                    affinity_value_nM=val,
                    affinity_metric_type=met,
                    experimental_method=meth,
                    pAffinity=9.0 - math.log10(val),
                    delta_g_kcal_mol=ob.R_KCAL * 298.15 * math.log(val * 1e-9),
                )
            )
        # Group 2: AlphaSeq majority-LOD (2 below LOD, 1 quantitative -> below LOD wins, binding_label=0)
        for rid, val, met, lbl in [("G2_LOD1", np.nan, "AlphaSeq_Below_LOD", 0), ("G2_LOD2", np.nan, "AlphaSeq_Below_LOD", 0), ("G2_NUM", 500.0, "Kd", 1)]:
            rows.append(
                dict(
                    base,
                    record_id=rid,
                    binder_seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYGGG",
                    seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYGGG",
                    experimental_method="AlphaSeq",
                    platform_or_assay="AlphaSeq",
                    affinity_metric_type=met,
                    affinity_value_nM=val,
                    pAffinity=(9.0 - math.log10(val)) if not np.isnan(val) else np.nan,
                    delta_g_kcal_mol=(ob.R_KCAL * 298.15 * math.log(val * 1e-9)) if not np.isnan(val) else np.nan,
                    binding_label=lbl,
                )
            )
        # Group 3: AlphaSeq minority-LOD (1 below LOD, 2 quantitative -> sqrt(100*400)=200 nM wins)
        for rid, val, met, lbl in [("G3_LOD1", np.nan, "AlphaSeq_Below_LOD", 0), ("G3_NUM1", 100.0, "Kd", 1), ("G3_NUM2", 400.0, "Kd", 1)]:
            rows.append(
                dict(
                    base,
                    record_id=rid,
                    binder_seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAAA",
                    seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAAA",
                    experimental_method="AlphaSeq",
                    platform_or_assay="AlphaSeq",
                    affinity_metric_type=met,
                    affinity_value_nM=val,
                    pAffinity=(9.0 - math.log10(val)) if not np.isnan(val) else np.nan,
                    delta_g_kcal_mol=(ob.R_KCAL * 298.15 * math.log(val * 1e-9)) if not np.isnan(val) else np.nan,
                    binding_label=lbl,
                )
            )
        # Group 4: Folding_Stability arithmetic deltaG mean (-2.0, -4.0 -> -3.0)
        for rid, dg in [("G4_A", -2.0), ("G4_B", -4.0)]:
            rows.append(
                dict(
                    base,
                    record_id=rid,
                    modality="Peptide",
                    binder_format="Linear_Peptide",
                    binder_seq_or_smiles="ACDEFGHIKLMNPQRSTVWY",
                    binder_chain2_seq="",
                    seq_or_smiles="ACDEFGHIKLMNPQRSTVWY",
                    measurement_scope="Folding_Stability",
                    affinity_metric_type="deltaG",
                    affinity_value_nM=np.nan,
                    pAffinity=np.nan,
                    delta_g_kcal_mol=dg,
                    experimental_method="CD_Melt",
                )
            )
        # Group 5: DEL enrichment score mean (3.5, 5.5 -> 4.5)
        for rid, enr in [("G5_A", 3.5), ("G5_B", 5.5)]:
            rows.append(
                dict(
                    base,
                    record_id=rid,
                    modality="Small Molecule",
                    binder_format="Small_Molecule",
                    ligand_or_binder_type="Small_Molecule",
                    binder_representation_format="Canonical_SMILES",
                    binder_seq_or_smiles=erlotinib,
                    binder_chain2_seq="",
                    seq_or_smiles=erlotinib,
                    experimental_method="DEL",
                    affinity_metric_type="DEL_Enrichment",
                    affinity_value_nM=np.nan,
                    pAffinity=np.nan,
                    delta_g_kcal_mol=np.nan,
                    enrichment_score=enr,
                )
            )
        # Group 6: Frozen winner override test
        fh = {ob.PrecedenceLattice._rid_hash12("G6_FROZEN_WIN")}
        rows.append(
            dict(
                base,
                record_id="G6_FROZEN_WIN",
                binder_seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYZZZ",
                seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYZZZ",
                affinity_metric_type="IC50",
                experimental_method="ELISA",
                affinity_value_nM=20.0,
                pAffinity=9.0 - math.log10(20.0),
                delta_g_kcal_mol=ob.R_KCAL * 298.15 * math.log(20e-9),
            )
        )
        rows.append(
            dict(
                base,
                record_id="G6_NEW_KD",
                binder_seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYZZZ",
                seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYZZZ",
                affinity_metric_type="Kd",
                experimental_method="SPR",
                affinity_value_nM=5.0,
                pAffinity=9.0 - math.log10(5.0),
                delta_g_kcal_mol=ob.R_KCAL * 298.15 * math.log(5e-9),
            )
        )

        df = pd.DataFrame(rows)[ob.UNIFIED_COLUMNS]
        out_pd, _ = ob.PartitionDedupOperator(num_buckets=4, bucket_backend="pandas").dedup_dataframe(df, frozen_winner_rid_hashes=fh)
        out_db, _ = ob.PartitionDedupOperator(num_buckets=4, bucket_backend="duckdb").dedup_dataframe(df, frozen_winner_rid_hashes=fh)
        assert len(out_pd) == len(out_db) == 6
        out_pd = out_pd.sort_values("record_id").reset_index(drop=True)
        out_db = out_db.sort_values("record_id").reset_index(drop=True)
        assert list(out_pd["record_id"]) == list(out_db["record_id"])
        assert "G6_FROZEN_WIN" in set(out_db["record_id"])
        for col in out_pd.columns:
            s1, s2 = out_pd[col], out_db[col]
            if pd.api.types.is_float_dtype(s1):
                assert np.allclose(s1.to_numpy(dtype=float), s2.to_numpy(dtype=float), rtol=1e-11, atol=1e-11, equal_nan=True), f"Float mismatch on {col}"
            else:
                assert list(s1.fillna("")) == list(s2.fillna("")), f"Value mismatch on {col}"

        # Explicit check on scientific edge values
        g1 = out_db[out_db["record_id"] == "G1_A"].iloc[0]
        assert int(g1["n_merged_measurements"]) == 4 and math.isclose(float(g1["affinity_value_nM"]), 16.0, rel_tol=1e-9)
        g2 = out_db[out_db["record_id"] == "G2_LOD1"].iloc[0]
        assert g2["affinity_metric_type"] == "AlphaSeq_Below_LOD" and int(g2["binding_label"]) == 0 and np.isnan(g2["affinity_value_nM"])
        g3 = out_db[out_db["record_id"] == "G3_NUM1"].iloc[0]
        assert math.isclose(float(g3["affinity_value_nM"]), 200.0, rel_tol=1e-9)
        g4 = out_db[out_db["record_id"] == "G4_A"].iloc[0]
        assert math.isclose(float(g4["delta_g_kcal_mol"]), -3.0, abs_tol=1e-9)

        # Out-of-core FreezeBlindOperator full_rebuild + incremental_delta_merge parity (pandas vs duckdb)
        src_p = tmp_path / "base_unified.parquet"
        ob.enforce_unified_dataframe(df).to_parquet(src_p, index=False)
        p_pd, _, _ = ob.FreezeBlindOperator(num_buckets=4, bucket_backend="pandas").full_rebuild(src_p, tmp_path / "full_pd")
        p_db, _, _ = ob.FreezeBlindOperator(num_buckets=4, bucket_backend="duckdb").full_rebuild(src_p, tmp_path / "full_db")
        f_pd = pd.read_parquet(p_pd["pair_unique_full"]).sort_values("record_id").reset_index(drop=True)
        f_db = pd.read_parquet(p_db["pair_unique_full"]).sort_values("record_id").reset_index(drop=True)
        b_db = pd.read_parquet(p_db["pair_unique_blinded"])
        assert len(f_pd) == len(f_db) == 6
        assert list(f_pd["record_id"]) == list(f_db["record_id"])
        assert ob.DEFAULT_BLINDING_POLICY.audit_zero_leakage(b_db)["total_leaks"] == 0

        # Incremental delta merge with 1 colliding pair + 1 new pair
        delta_rows = [
            dict(base, record_id="DELTA_COLLIDE", affinity_value_nM=64.0, pAffinity=9.0 - math.log10(64.0), delta_g_kcal_mol=ob.R_KCAL * 298.15 * math.log(64e-9)),
            dict(
                base,
                record_id="DELTA_NEW",
                dataset_id="DS_NEW",
                binder_seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYNNN",
                seq_or_smiles="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYNNN",
                target_id="UNIPROT:P99999",
                target_sequence="MKTLLLTLVVVTIVCLDLGYT" + "W" * 40,
                normalized_ref_id="DOI:10.1000/999",
                experiment_origin_lab_or_company="Lab999",
            ),
        ]
        delta_p = tmp_path / "delta_unified.parquet"
        ob.enforce_unified_dataframe(pd.DataFrame(delta_rows)[ob.UNIFIED_COLUMNS]).to_parquet(delta_p, index=False)
        reg = ob.FrozenCodeRegistry.from_directory(tmp_path / "full_db")
        # Must fail closed with NonAlgebraicMergeError when colliding multi-row group lacks raw lineage
        with pytest.raises(ob.NonAlgebraicMergeError):
            ob.FreezeBlindOperator(num_buckets=4, bucket_backend="pandas").incremental_delta_merge(
                p_db["pair_unique_full"], delta_p, tmp_path / "inc_fail_pd", reg.clone()
            )
        with pytest.raises(ob.NonAlgebraicMergeError):
            ob.FreezeBlindOperator(num_buckets=4, bucket_backend="duckdb").incremental_delta_merge(
                p_db["pair_unique_full"], delta_p, tmp_path / "inc_fail_db", reg.clone()
            )
        # With exact lineage-backed conflict hydration (base_unified_parquet=src_p), both match full rebuild bit-for-bit!
        inc_pd, _, _ = ob.FreezeBlindOperator(num_buckets=4, bucket_backend="pandas").incremental_delta_merge(
            p_db["pair_unique_full"], delta_p, tmp_path / "inc_pd", reg.clone(), base_unified_parquet=src_p
        )
        inc_db, _, _ = ob.FreezeBlindOperator(num_buckets=4, bucket_backend="duckdb").incremental_delta_merge(
            p_db["pair_unique_full"], delta_p, tmp_path / "inc_db", reg.clone(), base_unified_parquet=src_p
        )
        comb_p = tmp_path / "comb_unified.parquet"
        ob.enforce_unified_dataframe(pd.concat([df, pd.DataFrame(delta_rows)[ob.UNIFIED_COLUMNS]], ignore_index=True)).to_parquet(comb_p, index=False)
        full_comb, _, _ = ob.FreezeBlindOperator(num_buckets=4, bucket_backend="duckdb").full_rebuild(
            comb_p, tmp_path / "full_comb", frozen_registry=reg.clone()
        )
        ipd = pd.read_parquet(inc_pd["pair_unique_full"]).sort_values("record_id").reset_index(drop=True)
        idb = pd.read_parquet(inc_db["pair_unique_full"]).sort_values("record_id").reset_index(drop=True)
        fcomb = pd.read_parquet(full_comb["pair_unique_full"]).sort_values("record_id").reset_index(drop=True)
        assert len(ipd) == len(idb) == len(fcomb) == 7
        assert list(ipd["record_id"]) == list(idb["record_id"]) == list(fcomb["record_id"])
        assert list(ipd["target_code"]) == list(idb["target_code"]) == list(fcomb["target_code"])
        assert np.allclose(ipd["affinity_value_nM"].to_numpy(dtype=float), fcomb["affinity_value_nM"].to_numpy(dtype=float), rtol=1e-11, equal_nan=True)
        assert np.allclose(idb["affinity_value_nM"].to_numpy(dtype=float), fcomb["affinity_value_nM"].to_numpy(dtype=float), rtol=1e-11, equal_nan=True)

    def test_nonalgebraic_mixed_tier_counterexample_fail_closed_and_exact(self, tmp_path: Path) -> None:
        """Verify Codex's 3-row mixed-tier counterexample ({Kd=1, IC50=9} + {Kd=100} -> exact 10.0 nM, NOT 4.64 nM)."""
        base_df = _make_clean_unified_rows(1).iloc[[0]].copy()
        r_a = base_df.iloc[0].copy()
        r_a["record_id"], r_a["affinity_metric_type"], r_a["experimental_method"], r_a["affinity_value_nM"] = "C_A", "Kd", "SPR", 1.0
        r_a["pAffinity"] = 9.0
        r_a["delta_g_kcal_mol"] = ob.R_KCAL * 298.15 * math.log(1e-9)
        r_b = r_a.copy()
        r_b["record_id"], r_b["affinity_metric_type"], r_b["experimental_method"], r_b["affinity_value_nM"] = "C_B", "IC50", "ELISA", 9.0
        r_b["pAffinity"] = 9.0 - math.log10(9.0)
        r_b["delta_g_kcal_mol"] = ob.R_KCAL * 298.15 * math.log(9e-9)
        r_c = r_a.copy()
        r_c["record_id"], r_c["affinity_metric_type"], r_c["experimental_method"], r_c["affinity_value_nM"] = "C_C", "Kd", "SPR", 100.0
        r_c["pAffinity"] = 7.0
        r_c["delta_g_kcal_mol"] = ob.R_KCAL * 298.15 * math.log(100e-9)

        base_p = tmp_path / "ce_base.parquet"
        delta_p = tmp_path / "ce_delta.parquet"
        ob.enforce_unified_dataframe(pd.DataFrame([r_a, r_b])[ob.UNIFIED_COLUMNS]).to_parquet(base_p, index=False)
        ob.enforce_unified_dataframe(pd.DataFrame([r_c])[ob.UNIFIED_COLUMNS]).to_parquet(delta_p, index=False)

        for bk in ("duckdb", "pandas"):
            v1_paths, _, _ = ob.FreezeBlindOperator(num_buckets=2, bucket_backend=bk).full_rebuild(base_p, tmp_path / f"v1_{bk}")
            reg = ob.FrozenCodeRegistry.from_directory(tmp_path / f"v1_{bk}")
            with pytest.raises(ob.NonAlgebraicMergeError):
                ob.FreezeBlindOperator(num_buckets=2, bucket_backend=bk).incremental_delta_merge(
                    v1_paths["pair_unique_full"], delta_p, tmp_path / f"v2_bad_{bk}", reg.clone()
                )
            v2_paths, _, _ = ob.FreezeBlindOperator(num_buckets=2, bucket_backend=bk).incremental_delta_merge(
                v1_paths["pair_unique_full"], delta_p, tmp_path / f"v2_ok_{bk}", reg.clone(), base_unified_parquet=base_p
            )
            out = pd.read_parquet(v2_paths["pair_unique_full"])
            assert len(out) == 1
            assert int(out.iloc[0]["n_merged_measurements"]) == 3
            assert math.isclose(float(out.iloc[0]["affinity_value_nM"]), 10.0, rel_tol=1e-12), f"{bk} gave {out.iloc[0]['affinity_value_nM']}"


# ===========================================================================
# GATE 2: All 12 Result Files Integrity & Live Disk Parquet Parity
# ===========================================================================
class TestGate2AllResultFilesAndLiveDiskParity:
    def test_all_12_result_files_exist_zero_nan_inf_placeholders_and_tmp_cleaned(self, results_dir: Path) -> None:
        required_jsons = [
            "exp1_scalability_and_db_baselines.json",
            "exp1_steelman_and_hybrid.json",
            "exp2_patent_extraction_ablation.json",
            "exp2b_independent_recall_and_llm.json",
            "exp2c_frontier_llm_results.json",
            "exp3_provenance_and_blinding_audit.json",
            "exp3b_sidechannel_coarsening.json",
            "exp4_downstream_ml_results.json",
            "exp5_lakehouse_query_workloads.json",
        ]
        for fname in required_jsons:
            p = results_dir / fname
            assert p.exists(), f"Missing benchmark JSON: {p}"
            data = json.loads(p.read_text(encoding="utf-8"))
            bad = _walk_invalid_json_values(data)
            assert not bad, f"Invalid NaN/Inf/Placeholder found in {fname}: {bad[:5]}"

        for fname in (
            "gpat_recall18_independent_gold.jsonl",
            "exp2b_llm_completions.jsonl",
            "exp2c_frontier_llm_completions.jsonl",
        ):
            p = results_dir / fname
            assert p.exists(), f"Missing benchmark JSONL: {p}"
            lines = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            bad = _walk_invalid_json_values(lines)
            assert not bad, f"Invalid NaN/Inf/Placeholder found in {fname}: {bad[:5]}"

        # Scratch directories must not remain inside the paper directory
        leftover_tmp = [p for p in results_dir.parent.iterdir() if p.is_dir() and p.name.startswith("tmp_")]
        assert not leftover_tmp, f"Leftover temp dirs in paper_dir: {leftover_tmp}"

        manifest = results_dir / "gpat_gold60_manifest.csv"
        assert manifest.exists()
        with manifest.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 60
        assert {r["modality"] for r in rows} == {"Antibody", "Peptide", "Small Molecule"}
        assert sum(int(r["stage1_pre_qa_rows"]) for r in rows) == 5290
        assert sum(int(r["stage2_gold_rows"]) for r in rows) == 3636

    def test_exp1_and_exp1_steelman_hybrid_parity_and_drift(
        self, exp1_json: Dict[str, Any], exp1_steelman_json: Dict[str, Any]
    ) -> None:
        # Original Exp 1A..1E intact
        by_scale = exp1_json["exp1a_scale_up_and_db_baselines"]["by_scale"]
        expected_scales = {"100000", "500000", "1000000", "2000000", "5000000", "10000000", "14137416"}
        assert expected_scales.issubset(set(by_scale.keys()))
        assert by_scale["14137416"]["engines"]["omnibio_b16"]["unique_pairs_out"] == EXPECTED_PAIR_UNIQUE_ROWS
        assert exp1_json["exp1b_bucket_sensitivity"]["all_buckets_pair_parity"] is True

        # New Exp 1 Steelman & OmniBio-Hybrid
        p100k = exp1_steelman_json["parity_verification_100k"]
        assert p100k["status"] == "OK"
        assert p100k["unique_pairs_pandas"] == p100k["unique_pairs_duckdb"] == 82879
        assert p100k["all_44_columns_bit_value_parity"] is True
        assert p100k["synthetic_edge_cases_passed"] is True

        st_scales = exp1_steelman_json["scale_up_steelman_and_hybrid"]["by_scale"]
        assert expected_scales.issubset(set(st_scales.keys()))
        for sk, sdata in st_scales.items():
            assert sdata["parity_check"]["parity_verified"] is True, f"Steelman parity failed at N={sk}"
            for ename, er in sdata["engines"].items():
                assert er.get("status") != "ERROR", f"Engine {ename} crashed at N={sk}"

        full_st = st_scales["14137416"]["engines"]
        assert full_st["duckdb_steelman_hash_6gb"]["status"] == "OK"
        assert full_st["omnibio_hybrid_b16_duckdb"]["status"] == "OK"
        assert int(full_st["duckdb_steelman_hash_6gb"]["unique_pairs_out"]) == EXPECTED_PAIR_UNIQUE_ROWS
        assert int(full_st["omnibio_hybrid_b16_duckdb"]["unique_pairs_out"]) == EXPECTED_PAIR_UNIQUE_ROWS
        assert full_st["omnibio_hybrid_b16_duckdb"]["wall_sec"] < full_st["duckdb_steelman_hash_6gb"]["wall_sec"]

        inc = exp1_steelman_json["live_14m_v3_to_v4_incremental_comparison"]
        assert inc["exact_11647306_parity"] is True
        assert inc["zero_drift_verified_both"] is True
        assert int(inc["omnibio_hybrid_incremental"]["rows_out"]) == EXPECTED_PAIR_UNIQUE_ROWS
        assert int(inc["omnibio_hybrid_full_rebuild"]["rows_out"]) == EXPECTED_PAIR_UNIQUE_ROWS
        eq_v4 = inc["full_11_65m_exact_value_equivalence"]
        assert eq_v4["exact_key_set_equal"] is True and eq_v4["exact_value_equal"] is True
        assert eq_v4["affinity_nm_mismatches_gt_1e12"] == 0 and eq_v4["max_affinity_nm_rel_diff"] < 1e-12
        mr = exp1_steelman_json["incremental_multiround_and_ooo_exactness"]
        assert mr["all_4_waves_exact_value_equal"] is True
        assert mr["out_of_order_reversed_exact_value_equal"] is True
        assert mr["fail_closed_nonalgebraic_guard_verified"] is True
        xo = exp1_steelman_json["incremental_conflict_rate_crossover_sweep"]
        assert xo["all_regimes_exact_value_equal"] is True and len(xo["regimes"]) == 5
        drift_sql = inc["pure_sql_dense_rank_frozen_code_drift"]
        assert drift_sql["target_code"]["drift_rate_pct"] == 100.0
        assert drift_sql["source_code"]["drift_rate_pct"] == 100.0
        assert drift_sql["origin_lab_code"]["drift_rate_pct"] == 100.0

    def test_exp2b_non_circular_recall_and_real_qwen_completions(
        self,
        exp2b_json: Dict[str, Any],
        gpat_recall18_jsonl: List[Dict[str, Any]],
        exp2b_llm_jsonl: List[Dict[str, Any]],
    ) -> None:
        # 1. GPAT-Recall-18 independent gold JSONL (18 patents, 2,747 rows)
        assert len(gpat_recall18_jsonl) == EXPECTED_RECALL18_PATENTS
        assert sum(r["independent_gold_row_count"] for r in gpat_recall18_jsonl) == EXPECTED_RECALL18_GOLD_ROWS
        assert sum(len(r["gold_rows"]) for r in gpat_recall18_jsonl) == EXPECTED_RECALL18_GOLD_ROWS
        for rec in gpat_recall18_jsonl:
            assert rec["independent_gold_row_count"] == len(rec["gold_rows"])
            assert rec["stage2_tp"] + rec["stage2_fp"] == rec["stage2_pred_rows"]
            assert rec["stage2_tp"] + rec["stage2_fn"] == rec["independent_gold_row_count"]
            assert sum(rec["fn_taxonomy_counts"].values()) == rec["stage2_fn"]

        # 2. Real Qwen2.5-1.5B-Instruct LLM completions JSONL (36 real calls)
        assert len(exp2b_llm_jsonl) == EXPECTED_LLM_COMPLETIONS
        l1_rows = [r for r in exp2b_llm_jsonl if r["pass_type"] == "L1_zeroshot"]
        l2_rows = [r for r in exp2b_llm_jsonl if r["pass_type"] == "L2_reflect"]
        assert len(l1_rows) == 18 and len(l2_rows) == 18
        for r in exp2b_llm_jsonl:
            assert r["model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
            assert str(r.get("table_ref", "")).strip() != "", f"Empty table_ref in {r['patent_id']}"
            assert str(r.get("raw_output", "")).strip() != "", f"Empty raw_output in {r['patent_id']}"
            assert int(r["prompt_tokens"]) > 0 and int(r["completion_tokens"]) > 0
            assert float(r["wall_seconds"]) > 0.0
        assert sum(r["prompt_tokens"] for r in l1_rows) == exp2b_json["llm_token_telemetry"]["l1_prompt_tokens"]
        assert sum(r["completion_tokens"] for r in l1_rows) == exp2b_json["llm_token_telemetry"]["l1_completion_tokens"]
        assert sum(r["prompt_tokens"] for r in l2_rows) == exp2b_json["llm_token_telemetry"]["l2_prompt_tokens"]
        assert sum(r["completion_tokens"] for r in l2_rows) == exp2b_json["llm_token_telemetry"]["l2_completion_tokens"]

        # 3. Non-circular OmniBio Stage-2 Recall MUST be strictly < 1.00!
        aud = exp2b_json["independent_stage2_recall_audit"]
        assert aud["total_independent_gold_rows"] == EXPECTED_RECALL18_GOLD_ROWS
        assert 0.0 < aud["micro_recall"] < 1.0, f"Non-circular Stage-2 recall must be strictly < 1.00, got {aud['micro_recall']}"
        assert aud["stage2_tp"] == 690 and aud["stage2_fp"] == 1 and aud["stage2_fn"] == 2057
        assert math.isclose(aud["micro_precision"], 690 / 691, abs_tol=1e-5)
        # Verify L3 (L1 + AdversarialGate) strictly improves over L1 on both Track A and Track B
        ta = exp2b_json["track_a_table_extraction_benchmark"]
        tb = exp2b_json["track_b_end_to_end_structured_db_benchmark"]
        assert ta["L3_llm_plus_adversarial_gate"]["overall"]["defect_escape_rate"]["point"] < ta["L1_llm_zeroshot"]["overall"]["defect_escape_rate"]["point"]
        assert tb["L3_llm_plus_adversarial_gate"]["overall"]["precision"]["point"] > 2.5 * tb["L1_llm_zeroshot"]["overall"]["precision"]["point"]

    def test_exp2c_frontier_gemini4_neon_completions_and_results_integrity(
        self,
        exp2c_frontier_json: Dict[str, Any],
        exp2c_frontier_jsonl: List[Dict[str, Any]],
        gpat_recall18_jsonl: List[Dict[str, Any]],
    ) -> None:
        # 1. Frontier completions JSONL: exact 36 rows (18 F1_zeroshot + 18 F2_reflect), blind zero-tool, 100% strict JSON
        assert len(exp2c_frontier_jsonl) == EXPECTED_FRONTIER_LLM_COMPLETIONS
        f1_rows = [r for r in exp2c_frontier_jsonl if r.get("pass_type") == "F1_zeroshot"]
        f2_rows = [r for r in exp2c_frontier_jsonl if r.get("pass_type") == "F2_reflect"]
        assert len(f1_rows) == EXPECTED_RECALL18_PATENTS and len(f2_rows) == EXPECTED_RECALL18_PATENTS

        gold_patents = {r["patent_id"] for r in gpat_recall18_jsonl}
        assert {r["patent_id"] for r in f1_rows} == gold_patents
        assert {r["patent_id"] for r in f2_rows} == gold_patents

        for r in exp2c_frontier_jsonl:
            assert r.get("model_id") == EXPECTED_FRONTIER_MODEL_ID, f"Unexpected model_id: {r.get('model_id')}"
            assert r.get("tool_calls_count") == 0, f"Non-zero tool_calls_count in {r['patent_id']}/{r['pass_type']}"
            assert r.get("strict_json_ok") is True, f"strict_json_ok not True in {r['patent_id']}/{r['pass_type']}"
            assert str(r.get("table_ref", "")).strip() != "", f"Empty table_ref in {r['patent_id']}/{r['pass_type']}"
            raw_out = str(r.get("raw_output", "")).strip()
            assert raw_out != "", f"Empty raw_output in {r['patent_id']}/{r['pass_type']}"
            parsed = json.loads(raw_out)
            assert isinstance(parsed, list) and len(parsed) == int(r["parsed_record_count"]) > 0
            assert int(r["prompt_tokens"]) > 0 and int(r["completion_tokens"]) > 0
            assert float(r["wall_seconds"]) > 0.0

        # 2. Results JSON metadata, token telemetry & wall-time parity vs completions JSONL
        assert exp2c_frontier_json.get("frontier_model_id") == EXPECTED_FRONTIER_MODEL_ID
        assert exp2c_frontier_json.get("total_patents") == EXPECTED_RECALL18_PATENTS
        assert exp2c_frontier_json.get("total_independent_gold_rows") == EXPECTED_RECALL18_GOLD_ROWS
        assert exp2c_frontier_json.get("total_in_window_gold_rows") == EXPECTED_RECALL18_IN_WINDOW_ROWS

        ft = exp2c_frontier_json["frontier_token_telemetry"]
        assert ft["total_calls"] == EXPECTED_FRONTIER_LLM_COMPLETIONS
        assert ft["f1_calls"] == EXPECTED_RECALL18_PATENTS and ft["f2_calls"] == EXPECTED_RECALL18_PATENTS
        assert ft["all_zero_tool_verified"] is True
        assert ft["f1_strict_json_rate"] == 1.0 and ft["f2_strict_json_rate"] == 1.0
        assert sum(int(r["prompt_tokens"]) for r in f1_rows) == int(ft["f1_prompt_tokens"])
        assert sum(int(r["completion_tokens"]) for r in f1_rows) == int(ft["f1_completion_tokens"])
        assert sum(int(r["prompt_tokens"]) for r in f2_rows) == int(ft["f2_prompt_tokens"])
        assert sum(int(r["completion_tokens"]) for r in f2_rows) == int(ft["f2_completion_tokens"])

        f1_wall_sum = sum(float(r["wall_seconds"]) for r in f1_rows)
        f2_wall_sum = sum(float(r["wall_seconds"]) for r in f2_rows)
        gate_sec = float(exp2c_frontier_json["f3_adversarial_gate_telemetry"]["gate_only_total_seconds"])
        cp = exp2c_frontier_json["cost_quality_pareto"]
        assert math.isclose(cp["F1_frontier_zeroshot"]["wall_total_seconds"], f1_wall_sum, abs_tol=1e-3)
        assert math.isclose(cp["F2_frontier_reflect"]["wall_total_seconds"], f1_wall_sum + f2_wall_sum, abs_tol=1e-3)
        assert math.isclose(cp["F3_frontier_plus_adversarial_gate"]["wall_total_seconds"], f1_wall_sum + gate_sec, abs_tol=1e-3)
        assert cp["F2_frontier_reflect"]["measured_prompt_tokens_total"] == int(ft["f1_prompt_tokens"]) + int(ft["f2_prompt_tokens"])
        assert cp["F2_frontier_reflect"]["measured_completion_tokens_total"] == int(ft["f1_completion_tokens"]) + int(ft["f2_completion_tokens"])
        assert cp["F3_frontier_plus_adversarial_gate"]["measured_prompt_tokens_total"] == int(ft["f1_prompt_tokens"])
        assert cp["F3_frontier_plus_adversarial_gate"]["measured_completion_tokens_total"] == int(ft["f1_completion_tokens"])

        # 3. Track A, Track B, In-Window & Cost-Pareto exact internal arithmetic & scientific invariants
        ta = exp2c_frontier_json["track_a_table_extraction_benchmark"]
        tb = exp2c_frontier_json["track_b_end_to_end_structured_db_benchmark"]
        iw = exp2c_frontier_json["in_window_llm_table_benchmark"]
        cfgs = ("F1_frontier_zeroshot", "F2_frontier_reflect", "F3_frontier_plus_adversarial_gate")

        for cfg in cfgs:
            for track_name, section, expected_gold in (
                ("track_a", ta[cfg], EXPECTED_RECALL18_GOLD_ROWS),
                ("track_b", tb[cfg], EXPECTED_RECALL18_GOLD_ROWS),
                ("in_window", iw[cfg], EXPECTED_RECALL18_IN_WINDOW_ROWS),
            ):
                ov = section["overall"]
                c = ov["counts"]
                assert c["total_gold"] == expected_gold, f"{track_name}/{cfg} gold mismatch"
                assert c["total_tp"] + c["total_fp"] == c["total_pred"]
                assert c["total_tp"] + c["total_fn"] == c["total_gold"]
                assert math.isclose(ov["precision"]["point"], c["total_tp"] / c["total_pred"], abs_tol=1e-5)
                assert math.isclose(ov["recall"]["point"], c["total_tp"] / c["total_gold"], abs_tol=1e-5)
                assert math.isclose(ov["defect_escape_rate"]["point"], c["total_fp"] / c["total_pred"], abs_tol=1e-5)
                if "per_patent" in section:
                    pp = section["per_patent"]
                    assert len(pp) == EXPECTED_RECALL18_PATENTS
                    assert sum(x["n_pred"] for x in pp) == c["total_pred"]
                    assert sum(x["n_gold"] for x in pp) == c["total_gold"]
                    assert sum(x["tp"] for x in pp) == c["total_tp"]
                    assert sum(x["fp"] for x in pp) == c["total_fp"]
                    assert sum(x["fn"] for x in pp) == c["total_fn"]

            # Cost Pareto parity vs Track A / In-Window / Track B
            assert math.isclose(cp[cfg]["track_a_table_precision"], ta[cfg]["overall"]["precision"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_a_table_recall"], ta[cfg]["overall"]["recall"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_a_table_der"], ta[cfg]["overall"]["defect_escape_rate"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["in_window_precision"], iw[cfg]["overall"]["precision"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["in_window_recall"], iw[cfg]["overall"]["recall"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_b_e2e_precision"], tb[cfg]["overall"]["precision"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_b_e2e_recall"], tb[cfg]["overall"]["recall"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_b_e2e_macro_recall"], tb[cfg]["overall"]["macro_patent_recall"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_b_e2e_chem_valid"], tb[cfg]["overall"]["chem_seq_validity"]["point"], abs_tol=1e-6)
            assert math.isclose(cp[cfg]["track_b_e2e_der"], tb[cfg]["overall"]["defect_escape_rate"]["point"], abs_tol=1e-6)

        assert ta["F1_frontier_zeroshot"]["overall"]["counts"]["total_pred"] == sum(int(r["parsed_record_count"]) for r in f1_rows)
        assert ta["F2_frontier_reflect"]["overall"]["counts"]["total_pred"] == sum(int(r["parsed_record_count"]) for r in f2_rows)

        # Scoring independence guarantee (zero Stage-2 exemption, zero hardcoded blocklist)
        sig = exp2c_frontier_json.get("scoring_independence_guarantee", {})
        assert sig.get("zero_stage2_exemption") is True
        assert sig.get("zero_stage2_entity_matching") is True
        assert sig.get("zero_hardcoded_patent_blocklist") is True

        # Headline frontier scientific invariants:
        # F3 Track A: P == 1.0, DER == 0.0, 0 TP lost vs F1
        assert ta["F3_frontier_plus_adversarial_gate"]["overall"]["precision"]["point"] == 1.0
        assert ta["F3_frontier_plus_adversarial_gate"]["overall"]["defect_escape_rate"]["point"] == 0.0
        assert ta["F3_frontier_plus_adversarial_gate"]["overall"]["counts"]["total_tp"] == ta["F1_frontier_zeroshot"]["overall"]["counts"]["total_tp"]
        assert iw["F3_frontier_plus_adversarial_gate"]["overall"]["precision"]["point"] == 1.0
        assert iw["F3_frontier_plus_adversarial_gate"]["overall"]["defect_escape_rate"]["point"] == 0.0
        assert iw["F3_frontier_plus_adversarial_gate"]["overall"]["counts"]["total_tp"] == iw["F1_frontier_zeroshot"]["overall"]["counts"]["total_tp"]

        # F3 Track B: P >= 2x F1, 100% chem_seq_validity, 0 TP lost vs F1, DER strictly reduced
        assert tb["F3_frontier_plus_adversarial_gate"]["overall"]["precision"]["point"] >= 2.0 * tb["F1_frontier_zeroshot"]["overall"]["precision"]["point"]
        assert tb["F3_frontier_plus_adversarial_gate"]["overall"]["chem_seq_validity"]["point"] == 1.0
        assert tb["F3_frontier_plus_adversarial_gate"]["overall"]["counts"]["total_tp"] == tb["F1_frontier_zeroshot"]["overall"]["counts"]["total_tp"]
        assert tb["F3_frontier_plus_adversarial_gate"]["overall"]["defect_escape_rate"]["point"] < tb["F1_frontier_zeroshot"]["overall"]["defect_escape_rate"]["point"]

        # F2 DocETL-style reflection loses In-Window TPs vs F1 at >2x tokens
        f1_tok = cp["F1_frontier_zeroshot"]["measured_prompt_tokens_total"] + cp["F1_frontier_zeroshot"]["measured_completion_tokens_total"]
        f2_tok = cp["F2_frontier_reflect"]["measured_prompt_tokens_total"] + cp["F2_frontier_reflect"]["measured_completion_tokens_total"]
        assert f2_tok > 2.0 * f1_tok
        assert iw["F2_frontier_reflect"]["overall"]["recall"]["point"] < iw["F1_frontier_zeroshot"]["overall"]["recall"]["point"]
        assert iw["F1_frontier_zeroshot"]["overall"]["counts"]["total_tp"] - iw["F2_frontier_reflect"]["overall"]["counts"]["total_tp"] == 23

    def test_exp3b_coarsening_and_exp2_3_4_5_statistical_integrity(
        self,
        exp2_json: Dict[str, Any],
        exp3_json: Dict[str, Any],
        exp3b_json: Dict[str, Any],
        exp4_json: Dict[str, Any],
        exp5_json: Dict[str, Any],
    ) -> None:
        # Exp 2
        assert len(exp2_json["gate_ablations"]["ablations"]) == 6
        assert all(f["post_qa_live_escapes"] == 0 for f in exp2_json["defect_taxonomy_v1_to_v4"])

        # Exp 3
        fc = exp3_json["part_a_corpus_evolution_and_frozen_codes"]["frozen_code_drift_verification"]
        assert fc["zero_drift_verified"] is True and fc["total_frozen_code_drift_events"] == 0
        leak = exp3_json["part_c_full_table_leak_utility_and_adversarial_reid"]["full_11_65M_zero_leak_and_utility_audit"]
        assert leak["cleared_cells_nonempty_leaks"] == 0 and leak["code_regex_violations"] == 0 and leak["substring_leak_hits_across_all_11_65M_rows"] == 0

        # Exp 3B
        assert exp3b_json["exp3_exact_parity_check"]["exact_parity_verified"] is True
        assert exp3b_json["exp3_exact_parity_check"]["max_abs_diff_vs_exp3_json"] == 0.0
        ca = exp3b_json["coarsening_policy_audit"]
        assert ca["cleared_cells_200k_leaks"] == 0
        assert ca["experimental_method_cardinality_before"] == 81 and ca["experimental_method_cardinality_after"] == 4
        assert ca["affinity_metric_cardinality_before"] == 18 and ca["affinity_metric_cardinality_after"] == 4
        pareto = {row["tier"]: row for row in exp3b_json["part_4_pareto_frontier_summary"]}
        assert all(row["cluster_split_ARI"] == 1.0 and row["cluster_split_NMI"] == 1.0 for row in pareto.values())
        assert pareto["L2b_assay_plus_quantized_physics"]["downstream_ml_spearman_retention_pct_vs_L1"] >= 99.0
        ab_l1 = exp3b_json["part_3_downstream_ml_utility_preservation"]["modalities"]["Antibody"]["tiers"]["L1_standard_omnibio_blinding"]["spearman_ens"]
        ab_l2b = exp3b_json["part_3_downstream_ml_utility_preservation"]["modalities"]["Antibody"]["tiers"]["L2b_assay_plus_quantized_physics"]["spearman_ens"]
        assert ab_l2b > ab_l1 + 0.02

        # Exp 3 (verify no proprietary cohort identifiers exposed)
        assert "ab_yd_inhouse_ha_wetlab" not in json.dumps(exp3_json).lower()

        # Exp 4 (100% Public GPU Suites — zero SJTU and zero proprietary 743-VHH wet-lab cohorts)
        pb = exp4_json["part_b_verified_gpu_pretraining_suites"]
        assert pb["suite_a_public_v3_to_v4_scaling"]["verification_passed"] is True
        assert pb["suite_b_omnidisplay_4m_multimodal"]["verification_passed"] is True
        assert pb["suite_b_omnidisplay_4m_multimodal"]["published_models_15_wilcoxon_summary"]["n_improved"] == 15
        exp4_raw_txt = json.dumps(exp4_json).lower()
        for banned in ("sjtu", "ha_fab", "coldha", "743vhh", "743-vhh", "16target", "suite1_wetlab", "湿实验"):
            assert banned not in exp4_raw_txt, f"Banned proprietary cohort token {banned!r} still present in exp4_downstream_ml_results.json!"

        # Exp 5
        assert exp5_json["all_queries_parity_verified"] is True
        assert set(exp5_json["queries"].keys()) == {"Q1", "Q2", "Q3", "Q4", "Q5", "Q6"}
        assert exp5_json["queries"]["Q5"]["verified_query_result"]["total_violations"] == 0
        assert exp5_json["queries"]["Q2"]["verified_query_result"]["zero_leak_split_target_overlap_count"] == 0

    def test_live_omnibio_parquet_row_counts_directly_against_disk(
        self,
        workspace_root: Path,
        exp3_json: Dict[str, Any],
        exp5_json: Dict[str, Any],
    ) -> None:
        pkg = workspace_root / "BioModal_EvoBridge_Benchmark_Package"
        bm = pkg / "data" / "multimillion_benchmark"
        prov_p = pkg / "upgrade_v2" / "provenance" / "reference_provenance_master.parquet"

        disk_counts = {
            "unified": pq.ParquetFile(bm / "omnibio_multimillion_unified.parquet").metadata.num_rows,
            "pair_full": pq.ParquetFile(bm / "omnibio_v2_pair_unique_full.parquet").metadata.num_rows,
            "pair_blinded": pq.ParquetFile(bm / "omnibio_v2_pair_unique_antigen_blinded.parquet").metadata.num_rows,
            "tgt_map": pq.ParquetFile(bm / "target_code_to_antigen_mapping.parquet").metadata.num_rows,
            "src_map": pq.ParquetFile(bm / "source_code_to_provenance_mapping.parquet").metadata.num_rows,
            "org_map": pq.ParquetFile(bm / "origin_lab_code_to_name_mapping.parquet").metadata.num_rows,
            "prov_master": pq.ParquetFile(prov_p).metadata.num_rows,
        }
        assert disk_counts["unified"] == EXPECTED_UNIFIED_ROWS
        assert disk_counts["pair_full"] == EXPECTED_PAIR_UNIQUE_ROWS
        assert disk_counts["pair_blinded"] == EXPECTED_PAIR_UNIQUE_ROWS
        assert disk_counts["tgt_map"] == EXPECTED_TGT_CODES
        assert disk_counts["src_map"] == EXPECTED_SRC_CODES
        assert disk_counts["org_map"] == EXPECTED_ORG_CODES
        assert disk_counts["prov_master"] == EXPECTED_PROV_MASTER_ROWS
        assert exp3_json["part_a_corpus_evolution_and_frozen_codes"]["V4_Live"]["total_rows"] == disk_counts["unified"]
        assert exp3_json["part_c_full_table_leak_utility_and_adversarial_reid"]["full_11_65M_zero_leak_and_utility_audit"]["rows_scanned"] == disk_counts["pair_blinded"]
        assert exp5_json["metadata"]["datasets"]["provenance_master_rows"] == disk_counts["prov_master"]


# ===========================================================================
# GATE 3: Zero Hand-Copied Numbers & Full Table / Manuscript Parity (SDS 8p)
# ===========================================================================
class TestGate3ZeroHandCopySDSTablesAndManuscriptParity:
    def test_tab1_corpus_and_defects_parity(
        self, latex_dir: Path, exp2_json: Dict[str, Any], exp3_json: Dict[str, Any]
    ) -> None:
        tab_p = latex_dir / "tables" / "tab1_corpus_and_defects.tex"
        rows = _parse_latex_table_rows(tab_p)
        v4_row = [r for r in rows if "V4 Live" in r[0]][0]
        v4 = exp3_json["part_a_corpus_evolution_and_frozen_codes"]["V4_Live"]
        fc = exp3_json["part_a_corpus_evolution_and_frozen_codes"]["frozen_code_drift_verification"]["v2p3_to_v4_cumulative"]
        assert int(v4_row[1].replace(",", "")) == v4["total_rows"]
        assert int(v4_row[2]) == v4["num_datasets"]
        assert int(v4_row[3].replace(",", "")) == v4["total_unique_patents"]
        assert math.isclose(float(v4_row[4].rstrip("\\%")), v4["primary_attributed_pct"], abs_tol=0.001)
        assert math.isclose(float(v4_row[5].rstrip("\\%")), v4["oa_url_coverage_pct"], abs_tol=0.01)
        assert int(v4_row[6].replace(",", "")) == fc["target_code"]["after_count"]
        assert int(v4_row[7].replace(",", "")) == fc["source_code"]["after_count"]
        assert int(v4_row[8].replace(",", "")) == fc["origin_lab_code"]["after_count"]
        assert int(v4_row[9]) == 0

        # All 7 defect families present with exact verified row counts
        txt = _extract_tex_numbers(tab_p.read_text(encoding="utf-8"))
        for fam in exp2_json["defect_taxonomy_v1_to_v4"]:
            cnt_str = f"{fam['verified_rows_remediated_or_purged']:,}"
            assert cnt_str in txt, f"Defect family {fam['family_id']} count {cnt_str} missing in tab1"

    def test_tab2_steelman_hybrid_and_exp5_parity(
        self,
        latex_dir: Path,
        exp1_json: Dict[str, Any],
        exp1_steelman_json: Dict[str, Any],
        exp5_json: Dict[str, Any],
    ) -> None:
        tab_p = latex_dir / "tables" / "tab2_exp1_steelman_and_hybrid.tex"
        txt = _extract_tex_numbers(tab_p.read_text(encoding="utf-8"))
        rows = _parse_latex_table_rows(tab_p)

        ddb6_14m = exp1_steelman_json["scale_up_steelman_and_hybrid"]["by_scale"]["14137416"]["engines"]["duckdb_steelman_hash_6gb"]
        hyb_14m = exp1_steelman_json["scale_up_steelman_and_hybrid"]["by_scale"]["14137416"]["engines"]["omnibio_hybrid_b16_duckdb"]
        py_14m = exp1_json["exp1a_scale_up_and_db_baselines"]["by_scale"]["14137416"]["engines"]["omnibio_b16"]

        r_ddb6 = [r for r in rows if "Steelman (Hash-Key, 6GB)" in r[0]][0]
        assert f"{ddb6_14m['wall_sec']:.1f}s" in r_ddb6[5]
        assert f"{ddb6_14m['peak_rss_mb']/1024:.2f}G" in r_ddb6[5]
        assert f"{ddb6_14m['peak_spill_disk_mb']/1024:.2f}G" in r_ddb6[6]

        r_py = [r for r in rows if "OmniBio-Python" in r[0] and "Pandas" in r[0]][0]
        assert f"{py_14m['wall_sec']:.1f}s" in r_py[5] and f"{py_14m['peak_rss_mb']/1024:.2f}G" in r_py[5]

        r_hyb = [r for r in rows if "OmniBio-Hybrid" in r[0] and "16+DuckDB" in r[0]][0]
        assert f"{hyb_14m['wall_sec']:.1f}s" in r_hyb[5] and f"{hyb_14m['peak_rss_mb']/1024:.2f}G" in r_hyb[5]
        # Must transparently report 2.39G sequential bucket scratch (never misleading 0.00G spill!)
        hyb_scratch_gib = hyb_14m["peak_work_disk_mb"] / 1024.0
        assert f"{hyb_scratch_gib:.2f}G" in r_hyb[6], (
            f"tab2 OmniBio-Hybrid spill/scratch cell must report {hyb_scratch_gib:.2f}G bucket scratch, got {r_hyb[6]!r}"
        )
        assert "0.00G" not in r_hyb[6], f"tab2 OmniBio-Hybrid must NOT report misleading 0.00G: {r_hyb[6]!r}"
        assert "scratch" in txt.lower(), "tab2 must qualify OmniBio-Hybrid's 2.39G as sequential bucket scratch!"

        # Live 14.14M incremental sub-table (exact lineage hydration + same-system total-wall speedup)
        inc = exp1_steelman_json["live_14m_v3_to_v4_incremental_comparison"]
        r_inc = [r for r in rows if "OmniBio-Hybrid" in r[0] and "Exact Hyd." in r[0]][0]
        assert f"{inc['omnibio_hybrid_incremental']['wall_sec']:.1f}s" in r_inc[1]
        assert f"{inc['omnibio_hybrid_incremental']['total_with_registry_sec']:.1f}s" in r_inc[1]
        assert f"{inc['omnibio_hybrid_full_rebuild']['wall_sec']:.1f}s" in r_inc[2]
        assert f"{inc['omnibio_hybrid_full_rebuild']['total_with_registry_sec']:.1f}s" in r_inc[2]
        assert f"{inc['speedup_same_system_total_wall_incl_registry']:.2f}" in r_inc[3]
        assert f"{inc['speedup_incremental_vs_hybrid_full']:.2f}" in r_inc[3]
        assert "0 (" in r_inc[5] or r_inc[5].startswith("0")
        assert "1M Conflict Crossover" in txt

        # Exp 5 summary footer
        q1_cold = exp5_json["queries"]["Q1"]["engines"]["duckdb"]["cold"]["median_sec"]
        q2_cold = exp5_json["queries"]["Q2"]["engines"]["duckdb"]["cold"]["median_sec"]
        q5_cold = exp5_json["queries"]["Q5"]["engines"]["duckdb"]["cold"]["median_sec"]
        assert f"{q1_cold:.3f}" in txt and f"{q2_cold:.3f}" in txt and f"{q5_cold:.3f}" in txt

    def test_tab3_exp2_recall_llm_and_gates_parity(
        self,
        latex_dir: Path,
        exp2_json: Dict[str, Any],
        exp2b_json: Dict[str, Any],
        exp2c_frontier_json: Dict[str, Any],
    ) -> None:
        tab_p = latex_dir / "tables" / "tab3_exp2_recall_llm_and_gates.tex"
        raw_tab = tab_p.read_text(encoding="utf-8")
        assert EXPECTED_FRONTIER_MODEL_ID in raw_tab, "tab3 missing 'Gemini 4 Neon' frontier baseline!"
        rows = _parse_latex_table_rows(tab_p)
        swa = exp2b_json["same_window_track_a_all_systems"]
        swb = exp2b_json["same_window_track_b_all_systems"]
        tb = exp2b_json["track_b_end_to_end_structured_db_benchmark"]
        cp = exp2b_json["cost_quality_pareto"]
        # Top table: 11 columns -> [0]Pipeline, [1]Win Tbl P, [2]Win Tbl R, [3]Win E2E P, [4]Win ChmV, [5]Win E2E DER, [6]Win E2E R, [7]Full E2E P, [8]Full Mic/Mac R, [9]s/pat, [10]$/1K E2E
        cfg_map = {
            "B1:": ("B1_naive_html", False),
            "B2:": ("B2_raw_regex_surechembl", False),
            "B3:": ("B3_syntax_deequ", False),
            "L1:": ("L1_llm_zeroshot", True),
            "L2:": ("L2_llm_reflect", True),
            "L3:": ("L3_llm_plus_adversarial_gate", True),
            "B4:": ("B4_omnibio_stage1", False),
            "B5:": ("B5_omnibio_stage2", False),
        }
        for prefix, (jkey, is_win_only) in cfg_map.items():
            matched = [x for x in rows if x[0].startswith(prefix)]
            assert matched, f"Missing row starting with {prefix!r} in tab3"
            r = matched[0]
            assert len(r) == 11, f"Expected 11 columns for {prefix} in tab3, got {len(r)}: {r}"
            assert math.isclose(_parse_leading_float(r[1]), swa[jkey]["overall"]["precision"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[2]), swa[jkey]["overall"]["recall"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[3]), swb[jkey]["overall"]["precision"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[4]), swb[jkey]["overall"]["chem_seq_validity"]["point"] * 100.0, abs_tol=0.06)
            assert math.isclose(_parse_leading_float(r[5]), swb[jkey]["overall"]["defect_escape_rate"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[6]), swb[jkey]["overall"]["recall"]["point"] * 100.0, abs_tol=0.02)
            if is_win_only:
                assert r[7].strip() == "--" and r[8].strip() == "--"
            else:
                assert math.isclose(_parse_leading_float(r[7]), tb[jkey]["overall"]["precision"]["point"] * 100.0, abs_tol=0.02)
                mic_s, mac_s = r[8].split("/")
                assert math.isclose(_parse_leading_float(mic_s), tb[jkey]["overall"]["recall"]["point"] * 100.0, abs_tol=0.06)
                assert math.isclose(_parse_leading_float(mac_s), tb[jkey]["overall"]["macro_patent_recall"]["point"] * 100.0, abs_tol=0.06)
            assert math.isclose(_parse_leading_float(r[9]), cp[jkey]["local_cpu_sec_per_patent"], abs_tol=0.05)

        # Frontier LLM (Gemini 4 Neon) rows F1 / F2 / F3 verified programmatically from exp2c_frontier_llm_results.json
        fswa = exp2c_frontier_json["in_window_llm_table_benchmark"]
        fswb = exp2c_frontier_json["in_window_llm_e2e_benchmark"]
        fcp = exp2c_frontier_json["cost_quality_pareto"]
        f_cfg_map = {
            "F1:": "F1_frontier_zeroshot",
            "F2:": "F2_frontier_reflect",
            "F3:": "F3_frontier_plus_adversarial_gate",
        }
        for prefix, jkey in f_cfg_map.items():
            matched = [x for x in rows if x[0].startswith(prefix)]
            assert matched, f"Missing frontier LLM row starting with {prefix!r} in tab3"
            r = matched[0]
            assert len(r) == 11, f"Expected 11 columns for {prefix} in tab3, got {len(r)}: {r}"
            assert math.isclose(_parse_leading_float(r[1]), fswa[jkey]["overall"]["precision"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[2]), fswa[jkey]["overall"]["recall"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[3]), fswb[jkey]["overall"]["precision"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[4]), fswb[jkey]["overall"]["chem_seq_validity"]["point"] * 100.0, abs_tol=0.06)
            assert math.isclose(_parse_leading_float(r[5]), fswb[jkey]["overall"]["defect_escape_rate"]["point"] * 100.0, abs_tol=0.02)
            assert math.isclose(_parse_leading_float(r[6]), fswb[jkey]["overall"]["recall"]["point"] * 100.0, abs_tol=0.02)
            assert r[7].strip() == "--" and r[8].strip() == "--"
            assert math.isclose(_parse_leading_float(r[9]), fcp[jkey]["wall_sec_per_patent"], abs_tol=0.06)
            frontier_usd_1k = fcp[jkey]["api_cost_projections"]["frontier_api_4o_sonnet"]["usd_per_1k_verified_e2e_records"]
            assert f"{frontier_usd_1k:.2f}" in r[10], f"{prefix} API cost cell {r[10]!r} missing ${frontier_usd_1k:.2f}"

        # Gold-60 B3b & 6 leave-one-gate-out ablations (unpacked 9-cell rows: [0]Label, [1]Pats, [2]Leaked, [3]Prec, [4]Rec, [5]Strict F1, [6]95% CI, [7]Chm/Sq, [8]DER%)
        r_b3b = [x for x in rows if x[0].startswith("B3b:")][0]
        b3b_ov = exp2_json["configurations_benchmark"]["B3b_deequ_on_stage1"]["overall"]
        assert int(r_b3b[2].replace(",", "")) == b3b_ov["counts"]["total_fp"]
        assert math.isclose(_parse_leading_float(r_b3b[8]), b3b_ov["defect_escape_rate"]["point"] * 100.0, abs_tol=0.02)
        for ab in exp2_json["gate_ablations"]["ablations"]:
            leaked = ab["gold60_leaked_rows"]
            der = ab["gold60_metrics"]["defect_escape_rate"]["point"] * 100.0
            matched = [x for x in rows if x[0].startswith("w/o") and int(x[2].replace(",", "")) == leaked]
            assert matched, f"Missing gate ablation row for {ab['gate_id']} (leaked={leaked})"
            assert math.isclose(_parse_leading_float(matched[0][8]), der, abs_tol=0.02)

    def test_tab4_exp3_blinding_pareto_parity(self, latex_dir: Path, exp3b_json: Dict[str, Any]) -> None:
        rows = _parse_latex_table_rows(latex_dir / "tables" / "tab4_exp3_blinding_pareto.tex")
        pareto = {p["tier"]: p for p in exp3b_json["part_4_pareto_frontier_summary"]}
        p3 = exp3b_json["part_3_downstream_ml_utility_preservation"]["modalities"]
        tier_map = {
            "L0:": "L0_unblinded_full",
            "L1:": "L1_standard_omnibio_blinding",
            "L2a:": "L2a_assay_class_coarsening",
            "L2b:": "L2b_assay_plus_quantized_physics",
            "L2b (No": "L2b_assay_plus_quantized_physics_no_modality",
            "L3:": "L3_wiped_metadata_lower_bound",
        }
        for prefix, tkey in tier_map.items():
            r = [x for x in rows if x[0].startswith(prefix)][0]
            p = pareto[tkey]
            lab_acc, lab_f1 = [z.strip() for z in r[1].split("/")]
            tgt_acc, tgt_nmi = [z.strip() for z in r[2].split("/")]
            assert math.isclose(float(lab_acc.rstrip("\\%")), p["full200k_origin_lab_acc"] * 100.0, abs_tol=0.02)
            assert math.isclose(float(lab_f1), p["full200k_origin_lab_macro_f1"], abs_tol=0.002)
            assert math.isclose(float(tgt_acc.rstrip("\\%")), p["full200k_target_acc"] * 100.0, abs_tol=0.02)
            assert math.isclose(float(tgt_nmi), p["full200k_target_nmi"], abs_tol=0.002)
            assert math.isclose(float(r[3]), p["full200k_patent_nmi"], abs_tol=0.002)
            assert math.isclose(float(r[9]), 1.0, abs_tol=0.001)
            if tkey != "L0_unblinded_full":
                macro_rho = float(r[5].split()[0])
                assert math.isclose(macro_rho, p["downstream_ml_macro_spearman"], abs_tol=0.001)
                ml_tkey = "L3_seq_mol_only_no_assay_metadata" if tkey.startswith("L3") else (
                    "L2b_assay_plus_quantized_physics" if tkey.startswith("L2b") else tkey
                )
                assert math.isclose(float(r[6]), p3["Small Molecule"]["tiers"][ml_tkey]["spearman_ens"], abs_tol=0.002)
                assert math.isclose(float(r[7]), p3["Peptide"]["tiers"][ml_tkey]["spearman_ens"], abs_tol=0.002)
                assert math.isclose(float(r[8]), p3["Antibody"]["tiers"][ml_tkey]["spearman_ens"], abs_tol=0.002)

    def test_tab5_exp4_ml_and_gpu_parity(self, latex_dir: Path, exp4_json: Dict[str, Any]) -> None:
        tab_p = latex_dir / "tables" / "tab5_exp4_ml_and_gpu_impact.tex"
        rows = _parse_latex_table_rows(tab_p)
        pa = exp4_json["part_a_cpu_data_engineering_ablations"]
        mod_map = {
            "Small Mol.": "Small Molecule",
            "Peptide": "Peptide",
            "Antibody": "Antibody",
            "Aptamer": "Nucleic Acid Aptamer",
        }
        for tlabel, mkey in mod_map.items():
            r = [x for x in rows if x[0].startswith(tlabel)][0]
            a1 = pa["A1_leakage_inflation_audit"][mkey]["models"]["HGB"]
            assert math.isclose(float(r[1]), a1["regimes"]["naive_random_pre_dedup"]["spearman_ens"], abs_tol=0.001)
            assert math.isclose(float(r[2]), a1["regimes"]["omnibio_blinded_tgt"]["spearman_ens"], abs_tol=0.001)
            a2_m = pa["A2_controlled_curation_ladder"][mkey]
            assert "strictly_matched_n_models" in a2_m, f"Missing strictly_matched_n_models for {mkey}"
            a2 = a2_m["strictly_matched_n_models"]["HGB"]["rungs"]
            assert math.isclose(float(r[6].split("/")[0]), a2["curated_v4_patents"]["spearman_ens"], abs_tol=0.001)
            a3 = pa["A3_cleanml_defect_injection"][mkey]["models"]["HGB"]["clean_seen_target_test"]
            assert math.isclose(float(r[7]), a3["clean_baseline"]["spearman_ens"], abs_tol=0.001)
            assert math.isclose(float(r[8]), a3["composite_pre_qa"]["spearman_ens"], abs_tol=0.001)

        txt = tab_p.read_text(encoding="utf-8")
        assert "+0.3418" in txt and "15/15" in txt and "+0.0409" in txt and "+0.4018" in txt and "+0.2951" in txt
        for banned in ("sjtu", "coldha", "fullpub", "743-vhh", "16-target", "gearbind", "esm-if1", "13/13"):
            assert banned not in txt.lower(), f"Banned proprietary cohort token {banned!r} found in Table 5!"

    def test_manuscript_main_tex_sds_headline_parity_and_no_contradictions(
        self,
        paper_dir: Path,
        latex_dir: Path,
        exp2_json: Dict[str, Any],
    ) -> None:
        tex = (latex_dir / "main.tex").read_text(encoding="utf-8")

        # Verify exact omnibio_sys core LOC (data_model + operators + adversarial_gate) matches live disk
        actual_core_loc = sum(
            len((paper_dir / "omnibio_sys" / fn).read_text(encoding="utf-8").splitlines())
            for fn in ("data_model.py", "operators.py", "adversarial_gate.py")
        )
        assert f"{actual_core_loc:,}" in tex, (
            f"main.tex core LOC does not match live disk count {actual_core_loc:,}!"
        )
        assert "6,840" not in tex, "Stale core LOC '6,840' still present in main.tex!"

        # Headline numbers across Exp 1 Steelman/Hybrid (incl. exact lineage hydration), Exp 2/2B/2C, Exp 3/3B, Exp 4, Exp 5
        for exact_str in (
            "Progressive Blinding",
            "14,137,416",
            "11,647,306",
            "16,357",
            "99.9551",
            "52,188",
            "81,321",
            "45,245",
            "174,742",
            "265.7",
            "3.96",
            "721.1",
            "6.52",
            "18.67",
            "2.71",
            "62.3",
            "50.6",
            "5.22",
            "6.19",
            "100.0\\%",
            "94.2",
            "2,747",
            "99.86",
            "0.14",
            "0.38",
            "25.12",
            "40.46",
            "60.25",
            "Qwen2.5-1.5B",
            "99.39",
            "78.3",
            "65.1",
            "+0.0273",
            "0.4953",
            "0.140",
            "0.755",
            "3.55",
            "0.3418",
            "15/15",
            "0.0409",
            "0.4018",
            "0.1043",
            # Frontier LLM (Gemini 4 Neon) zero-exemption F1/F2/F3 headline numbers
            "Gemini 4 Neon",
            "99.15",
            "0.85",
            "44.36",
            "41.44",
            "38.53",
            "61.47",
            "58.66",
            "0.00\\%",
            "189.6",
            "315.0",
            "2.60",
            "2.32",
            "1.55",
            "US20260184687A1",
            # Exact 2.39 GiB sequential bucket scratch phrasing
            "2.39",
            "7.8",
        ):
            assert exact_str in tex, f"Headline verified number {exact_str!r} missing from main.tex"
        assert "scratch" in tex.lower(), "main.tex must explicitly describe OmniBio-Hybrid's 2.39 GiB sequential bucket scratch!"
        # Anti-regression: forbid stale inflated / overclaimed numbers from prior draft
        for stale in ("Zero-Leakage Blinding", "1{,}185", "15.96", "45.2", "75.35", "538\\times", "7.93\\times"):
            assert stale not in tex, f"Stale overclaimed string {stale!r} still present in main.tex!"

        # Anti-regression: forbid misleading unqualified '0 GiB spill' / 'zero-spill' on OmniBio-Hybrid
        unqualified_spill_hits: List[str] = []
        for sent in re.split(r"(?<=[.!?])\s+|\n", tex):
            if sent.strip().startswith("%"):
                continue
            if re.search(r"(?:\b0(?:\.00?)?\s*(?:\\,|\s)?Gi?B\s+(?:disk\s+|SSD\s+|external\s+)?spill\b|\bzero[- ]spill\b)", sent, re.I):
                if "scratch" not in sent.lower() and "2.39" not in sent:
                    unqualified_spill_hits.append(sent.strip()[:160])
        assert not unqualified_spill_hits, (
            f"Misleading unqualified '0 GiB spill' / 'zero-spill' claim in main.tex without qualifying 2.39 GiB bucket scratch: {unqualified_spill_hits}"
        )

        # Anti-regression contradiction guards
        b4_fp = exp2_json["configurations_benchmark"]["B4_single_pass_stage1"]["overall"]["counts"]["total_fp"]
        b3b_fp = exp2_json["configurations_benchmark"]["B3b_deequ_on_stage1"]["overall"]["counts"]["total_fp"]
        assert b4_fp == 2045 and b3b_fp == 1927
        assert "73 of 2,045" not in tex and "96.4\\%" not in tex
        assert "3.63\\,GB" not in tex and "3.63 GB" not in tex, "Mixed 3.63 GB vs Table 2 3.55G GiB unit in main.tex!"
        for banned in ("sjtu", "coldha", "fullpub", "1,290", "743-vhh", "16-target", "esm-if1", "13/13", "0.0980"):
            assert banned not in tex.lower(), f"Banned proprietary cohort token {banned!r} still present in main.tex!"
        assert "will be populated automatically" not in tex


# ===========================================================================
# GATE 4: Official PVLDB Vol. 20 [Scalable Data Science] Format & Strict <=8p Body
# ===========================================================================
class TestGate4PVLDBSDSFormatAndStrict8PageLimit:
    def test_archived_12page_research_draft_preserved_untouched(self, latex_dir: Path) -> None:
        arch = latex_dir / "archive_research12p"
        assert (arch / "main.tex").exists(), "Archived 12p main.tex missing"
        assert (arch / "main.pdf").exists(), "Archived 12p main.pdf missing"
        assert len(list((arch / "tables").glob("*.tex"))) >= 8, "Archived 12p tables incomplete"
        assert len(list((arch / "figures").glob("*.pdf"))) >= 6, "Archived 12p figures incomplete"
        adoc = fitz.open(arch / "main.pdf")
        assert len(adoc) >= 13, f"Archived 12p PDF expected >=13 total pages, got {len(adoc)}"
        ref_page = next((i for i, p in enumerate(adoc, 1) if re.search(r"(?m)^REFERENCES\b", p.get_text("text"))), None)
        assert ref_page in (12, 13), f"Archived 12p PDF REFERENCES expected on page 12-13, got {ref_page}"

    def test_sds_vol20_template_title_proposition_and_lessons_learned(self, latex_dir: Path) -> None:
        tex = (latex_dir / "main.tex").read_text(encoding="utf-8")
        assert "\\documentclass[sigconf, nonacm]{acmart}" in tex
        assert "\\usepackage{pvldb}" in tex
        assert "\\vldbtopmatter" in tex
        assert "\\vldbavailabilityurl" in tex
        assert "\\vldbvolume{20}" in tex
        assert "\\vldbyear{2027}" in tex
        assert "[Scalable Data Science]" in tex, "Required '[Scalable Data Science]' suffix missing from title!"
        assert "\\begin{theorem}" not in tex, "Overpackaged \\begin{theorem} must be demoted to \\begin{proposition}!"
        assert "\\begin{proposition}" in tex, "Missing \\begin{proposition} in SDS manuscript!"
        assert re.search(r"\\section\{[^}]*Lessons Learned", tex, re.I), "Missing dedicated Lessons Learned section!"
        assert "\\affiliation{\\%" not in tex

    def test_latex_log_zero_undefined_refs_citations_and_zero_overfull(self, latex_dir: Path) -> None:
        log = (latex_dir / "main.log").read_text(encoding="utf-8", errors="replace")
        assert not re.findall(r"Citation .* undefined", log), "Undefined citations in main.log"
        assert not re.findall(r"Reference .* undefined", log), "Undefined references in main.log"
        assert "Label(s) may have changed" not in log, "Unstable labels in main.log — re-run pdflatex!"
        overfulls_gt10: List[Tuple[float, str]] = []
        overfulls_all: List[Tuple[float, str]] = []
        for line in log.splitlines():
            m = re.search(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)", line)
            if m:
                pt = float(m.group(1))
                overfulls_all.append((pt, line))
                if pt > 10.0:
                    overfulls_gt10.append((pt, line))
        assert not overfulls_gt10, f"Severe overfull hboxes (>10pt) detected: {overfulls_gt10}"
        assert not overfulls_all, f"Overfull hboxes detected (target 0 total): {overfulls_all}"

    def test_compiled_pdf_strict_8_page_body_clean_page1_and_zero_bad_tokens(self, latex_dir: Path) -> None:
        pdf_path = latex_dir / "main.pdf"
        assert pdf_path.exists(), "Compiled latex/main.pdf missing"
        doc = fitz.open(pdf_path)

        full_text: List[Tuple[int, str]] = []
        ref_page = None
        pre_ref_text = ""
        for pno, page in enumerate(doc, 1):
            txt = page.get_text("text")
            full_text.append((pno, txt))
            m = re.search(r"(?m)^REFERENCES\b", txt)
            if m and ref_page is None:
                ref_page = pno
                pre_ref_text = txt[: m.start()].strip()

        assert ref_page is not None, "REFERENCES section heading not found in main.pdf!"
        # PVLDB Vol. 20 [Scalable Data Science] STRICT <= 8-page main body cap (excluding references):
        if ref_page == 9:
            assert pre_ref_text == "", (
                f"PVLDB SDS 8-PAGE BUDGET VIOLATED: {len(pre_ref_text)} chars of body overflowed onto Page 9 before REFERENCES:\n"
                f"{pre_ref_text[:300]}"
            )
        else:
            assert ref_page <= 8, f"PVLDB SDS 8-PAGE BUDGET VIOLATED: REFERENCES begins on Page {ref_page} (>8)!"

        joined = "\n".join(t for _, t in full_text)
        assert "[Scalable Data Science]" in full_text[0][1]
        assert "Vol. 20" in full_text[0][1]
        assert "INTRODUCTION" in joined
        assert "LESSONS LEARNED" in joined
        assert "% Department" not in full_text[0][1]

        # Page 1 Col 1 clean doi fit check: PVLDB Reference Format + doi + PVLDB Artifact Availability must sit in left half (x0 < page_width/2)
        p1 = doc[0]
        half_w = p1.rect.width / 2.0
        for blk in p1.get_text("blocks"):
            x0, y0, x1, y1, btxt = blk[0], blk[1], blk[2], blk[3], blk[4]
            if any(k in btxt for k in ("PVLDB Reference Format", "PVLDB Artifact Availability", "doi:XX.XX/XXX.XX")):
                assert x0 < half_w, f"Page 1 PVLDB frontmatter block wrapped into Column 2: {btxt[:80]!r}"

        for pno, txt in full_text:
            for pat in (r"\?\?", r"\[\?\]", r"\bTBD\b", r"\bTODO\b", r"\bPENDING\b", r"(?i)\bSJTU\b", r"(?i)\bColdHA\b", r"(?i)743-VHH", r"(?i)16-Target", r"(?i)ESM-IF1"):
                hits = re.findall(pat, txt)
                assert not hits, f"Forbidden token {pat} found on Page {pno} of main.pdf: {hits}"

    def test_all_4_sds_vector_figures_exist_and_embedded(self, latex_dir: Path) -> None:
        fig_dir = latex_dir / "figures"
        tex = (latex_dir / "main.tex").read_text(encoding="utf-8")
        log = (latex_dir / "main.log").read_text(encoding="utf-8", errors="replace")
        expected = [
            "fig1_architecture_sds",
            "fig2_exp1_steelman_scalability",
            "fig3_exp2_llm_recall_pareto",
            "fig4_exp3_exp4_blinding_and_ml",
        ]
        for stem in expected:
            pdf_f = fig_dir / f"{stem}.pdf"
            png_f = fig_dir / f"{stem}.png"
            assert pdf_f.exists() and pdf_f.stat().st_size > 10_000, f"Missing or tiny vector PDF: {pdf_f}"
            assert png_f.exists() and png_f.stat().st_size > 20_000, f"Missing or tiny PNG: {png_f}"
            assert f"figures/{stem}.pdf" in tex, f"Figure {stem}.pdf not included in main.tex"
            assert f"figures/{stem}.pdf" in log, f"Figure {stem}.pdf not embedded in compiled main.pdf"


# ===========================================================================
# GATE 5: 100% Offline Dashboard & MLCommons Croissant 1.0 Metadata
# ===========================================================================
class TestGate5OfflineDashboardAndCroissantMetadata:
    def test_dashboard_zero_external_cdn_and_new_sds_data_embedded(self, paper_dir: Path) -> None:
        html_path = paper_dir / "OmniBio_PVLDB2027_Artifact_Dashboard.html"
        assert html_path.exists() and html_path.stat().st_size > 100_000
        html = html_path.read_text(encoding="utf-8", errors="replace")

        assert not re.findall(r'<script[^>]+src=["\'](https?://[^"\']+)["\']', html, re.I)
        assert not re.findall(r'<link[^>]+href=["\'](https?://[^"\']+)["\']', html, re.I)
        assert not re.findall(r'<img[^>]+src=["\'](https?://[^"\']+)["\']', html, re.I)
        assert not re.findall(r'url\(["\']?(https?://[^)"\']+)["\']?\)', html, re.I)

        embedded_imgs = re.findall(r'<img[^>]+src=["\']data:image/png;base64,', html, re.I)
        assert len(embedded_imgs) >= 4, f"Expected >=4 embedded base64 SDS figures in dashboard, got {len(embedded_imgs)}"

        for tok in (
            "Scalable Data Science",
            "Progressive Blinding",
            "14,137,416",
            "11,647,306",
            "Steelman",
            "OmniBio-Hybrid",
            "265.7",
            "721.1",
            "62.3",
            "5.22",
            "2.39",
            "GPAT-Recall-18",
            "Qwen2.5",
            "Gemini 4 Neon",
            "99.15",
            "61.47",
            "38.53",
            "189.6",
            "99.86",
            "0.38",
            "L2b",
            "99.39",
            "0.4953",
            "94.2",
        ):
            assert tok in html, f"New SDS/Frontier metric/token {tok!r} missing from offline dashboard HTML"

        assert "96.4%" not in html and "1,185" not in html and "75.35%" not in html
        html_text_only = re.sub(r'data:image/[^"\']+', '', html)
        for bad_tok in ("TBD", "TODO", "NaN", "Infinity"):
            assert not re.search(rf"\b{bad_tok}\b", html_text_only), f"Bad token '{bad_tok}' in offline dashboard HTML"
        for banned in ("SJTU", "ColdHA", "743-VHH", "16-Target", "13/13"):
            assert not re.search(rf"{banned}", html_text_only, re.I), f"Banned proprietary cohort token '{banned}' in offline dashboard HTML"

    def test_croissant_1_0_jsonld_schema_and_all_11_sha256_digests(
        self, paper_dir: Path, workspace_root: Path
    ) -> None:
        cr_path = paper_dir / "metadata" / "omnibio_v4_croissant.json"
        assert cr_path.exists()
        cr = json.loads(cr_path.read_text(encoding="utf-8"))

        assert cr.get("@type") == "sc:Dataset"
        assert cr.get("conformsTo") == "http://mlcommons.org/croissant/1.0"
        ctx = cr.get("@context", {})
        assert isinstance(ctx, dict) and ctx.get("cr") == "http://mlcommons.org/croissant/"
        if any(k.startswith("omnibio:") for k in cr.keys()):
            assert "omnibio" in ctx

        dists = cr.get("distribution", [])
        assert len(dists) >= 11, (
            f"Expected >=11 Croissant distributions (5 core + 4 SDS + 2 Exp2C Frontier files), got {len(dists)}"
        )
        sha_re = re.compile(r"^[0-9a-f]{64}$")

        oa_manifest = json.loads((paper_dir / "metadata" / "public_oa_sample_manifest.json").read_text(encoding="utf-8"))
        oa_by_name = {v["name"]: v for v in oa_manifest["files"].values()}

        pkg = workspace_root / "BioModal_EvoBridge_Benchmark_Package"
        bm = pkg / "data" / "multimillion_benchmark"
        expected_repo_files: Dict[str, Path] = {
            "gpat_gold60_manifest.csv": paper_dir / "results" / "gpat_gold60_manifest.csv",
            "gpat_recall18_independent_gold.jsonl": paper_dir / "results" / "gpat_recall18_independent_gold.jsonl",
            "exp2b_independent_recall_and_llm.json": paper_dir / "results" / "exp2b_independent_recall_and_llm.json",
            "exp3b_sidechannel_coarsening.json": paper_dir / "results" / "exp3b_sidechannel_coarsening.json",
            "exp1_steelman_and_hybrid.json": paper_dir / "results" / "exp1_steelman_and_hybrid.json",
            "exp2c_frontier_llm_completions.jsonl": paper_dir / "results" / "exp2c_frontier_llm_completions.jsonl",
            "exp2c_frontier_llm_results.json": paper_dir / "results" / "exp2c_frontier_llm_results.json",
        }
        verified_files = set()
        for d in dists:
            did = d.get("@id")
            sha = str(d.get("sha256", "")).strip().lower()
            curl = str(d.get("contentUrl", ""))
            assert "/releases/v4/" not in curl, f"Stale 404 URL pattern /releases/v4/ in {did}: {curl}"
            assert d.get("contentSize"), f"Distribution {did} missing contentSize"
            assert sha_re.match(sha), f"Distribution {did} invalid sha256: {sha!r}"
            fname = str(d.get("name", "")).strip() or Path(curl).name
            if fname in expected_repo_files:
                fp = expected_repo_files[fname]
                assert fp.exists(), f"Missing disk file for distribution {did} ({fname}): {fp}"
                assert d["contentSize"] == f"{fp.stat().st_size} B"
                assert _stream_sha256(fp) == sha
                verified_files.add(fname)
            elif fname in oa_by_name:
                meta = oa_by_name[fname]
                assert curl == meta["contentUrl"] and "/releases/download/v4.0/" in curl
                assert d["contentSize"] == f"{int(meta['contentSizeBytes'])} B"
                assert sha == meta["sha256"].lower()
                verified_files.add(fname)

        assert len(verified_files) == 11, f"Expected 11/11 SHA-256 verified distributions (4 OA Release v4.0 + 7 repo), got {len(verified_files)}"

        # Full corpus checksums archived transparently under omnibio:fullCorpusChecksums
        full_cs = cr.get("omnibio:fullCorpusChecksums", {})
        for fn, fp in (
            ("omnibio_multimillion_unified.parquet", bm / "omnibio_multimillion_unified.parquet"),
            ("omnibio_v2_pair_unique_full.parquet", bm / "omnibio_v2_pair_unique_full.parquet"),
            ("omnibio_v2_pair_unique_antigen_blinded.parquet", bm / "omnibio_v2_pair_unique_antigen_blinded.parquet"),
            ("reference_provenance_master.parquet", pkg / "upgrade_v2" / "provenance" / "reference_provenance_master.parquet"),
        ):
            assert fn in full_cs and sha_re.match(full_cs[fn]["sha256"])
            if fp.exists():
                assert full_cs[fn]["contentSize"] == f"{fp.stat().st_size} B"

        # Live disk Parquet schema match across all 4 recordSets
        expected_schemas = {
            "unified_measurements_v4": pq.ParquetFile(bm / "omnibio_multimillion_unified.parquet").schema_arrow.names,
            "pair_unique_full_v4": pq.ParquetFile(bm / "omnibio_v2_pair_unique_full.parquet").schema_arrow.names,
            "pair_unique_blinded_v4": pq.ParquetFile(bm / "omnibio_v2_pair_unique_antigen_blinded.parquet").schema_arrow.names,
            "reference_provenance_master": pq.ParquetFile(pkg / "upgrade_v2" / "provenance" / "reference_provenance_master.parquet").schema_arrow.names,
        }
        rs_by_id = {rs["@id"]: [f["name"] for f in rs["field"]] for rs in cr.get("recordSet", [])}
        for rs_id, disk_cols in expected_schemas.items():
            assert rs_by_id.get(rs_id) == disk_cols, f"Croissant recordSet '{rs_id}' schema mismatch vs live Parquet"


# ===========================================================================
# GATE 6: Zero-Overlap & Production Sibling Directory Integrity
# ===========================================================================
class TestGate6ZeroOverlapAndSiblingIntegrity:
    def test_production_bio_directories_unmodified_and_zero_sibling_writes(
        self, workspace_root: Path, paper_dir: Path
    ) -> None:
        cutoff_ts = datetime.datetime(2026, 11, 26, 13, 0, 0).timestamp()
        for sib_name in ("BioModal_EvoBridge_Benchmark_Package", "Complete_Antigen_Antibody_Peptide_Datasets"):
            sib = workspace_root / sib_name
            assert sib.exists(), f"Expected production directory {sib} missing"
            modified_recent = [
                (str(fp.relative_to(sib)), fp.stat().st_mtime)
                for fp in sib.rglob("*")
                if fp.is_file() and fp.stat().st_mtime > cutoff_ts
            ]
            assert not modified_recent, f"Files modified in read-only sibling {sib_name}: {modified_recent[:5]}"

        write_re = re.compile(r"(write_text|write_bytes|to_parquet|to_csv|open\([^)]*['\"]w)")
        for pyf in paper_dir.rglob("*.py"):
            if "tests" in pyf.parts:
                continue
            txt = pyf.read_text(encoding="utf-8", errors="replace")
            for sib in ("Metaffity_KDD2026_Paper", "Complete_Antigen_Antibody_Peptide_Datasets", "BioModal_EvoBridge_Benchmark_Package"):
                for line in txt.splitlines():
                    if sib in line and write_re.search(line):
                        pytest.fail(f"Potential write to sibling {sib} in {pyf}: {line}")

    def test_explicit_zero_overlap_documentation_and_readme_loc_parity(self, paper_dir: Path) -> None:
        readme = (paper_dir / "README.md").read_text(encoding="utf-8")
        repro = (paper_dir / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
        actual_core_loc = sum(
            len((paper_dir / "omnibio_sys" / fn).read_text(encoding="utf-8").splitlines())
            for fn in ("data_model.py", "operators.py", "adversarial_gate.py")
        )
        assert f"{actual_core_loc:,}" in readme, f"README.md missing exact core LOC {actual_core_loc:,}"
        assert "6,840" not in readme, "Stale core LOC '6,840' still present in README.md"
        for doc_name, txt in (("README.md", readme), ("REPRODUCIBILITY.md", repro)):
            assert "Metaffity" in txt, f"{doc_name} missing explicit zero-overlap statement vs Metaffity"
            assert "EvoBridge-DPO" in txt, f"{doc_name} missing explicit separation statement vs EvoBridge-DPO"
            assert "Zero" in txt or "disjoint" in txt.lower()
            assert "Scalable Data Science" in txt, f"{doc_name} missing [Scalable Data Science] track positioning"
            assert "Gemini 4 Neon" in txt, f"{doc_name} missing Gemini 4 Neon frontier LLM baseline documentation"
            assert "2.39" in txt and "scratch" in txt.lower(), f"{doc_name} missing 2.39 GiB sequential bucket scratch wording"
        assert "exp2c_frontier_llm_baseline.py" in repro, "REPRODUCIBILITY.md missing exp2c_frontier_llm_baseline.py documentation"


# ===========================================================================
# GATE 7: Independent PVLDB Vol. 20 [Scalable Data Science] Reviewer-Bar Audit
# ===========================================================================
class TestGate7PVLDBSDSReviewerBarChecklist:
    def test_pvldb_sds_reviewer_bar_pillars_and_clean_workspace(self, paper_dir: Path, latex_dir: Path) -> None:
        tex = (latex_dir / "main.tex").read_text(encoding="utf-8")
        bib = (latex_dir / "references.bib").read_text(encoding="utf-8")

        # 1. Disciplined SDS formalism (Proposition, no overpackaged Theorem)
        assert "\\begin{proposition}" in tex and "\\begin{theorem}" not in tex
        assert "PhysicsConstraintRegistry" in tex or "Physics\\-Constraint\\-Registry" in tex
        assert "catalysis" in tex.lower()

        # 2. Fair Steelman + Hybrid DB engines & Real LLM baselines + 2023-2026 PVLDB/SIGMOD literature
        for engine in ("DuckDB", "Polars", "Pandas", "PyArrow", "Steelman", "Hybrid"):
            assert engine in tex, f"Missing systems term '{engine}' in main.tex"
        for ref in (
            "fu2026omnitable",
            "zhang2026doc2db",
            "lin2026blip",
            "patel2025lotus",
            "shankar2025docetl",
            "wei2026moar",
            "lin2026twix",
            "russo2026abacus",
            "yang2024qwen25",
        ):
            assert ref in bib and ref in tex, f"Required ref '{ref}' missing from bib or text!"

        # 3. Honest disclosures: residual FP, non-circular recall, side-channel coarsening, paywalls
        assert "US9592293B2" in tex, "Missing candid disclosure of 1 residual Stage-2 FP (US9592293B2)"
        assert "side-channel" in tex.lower()
        assert "Elsevier" in tex and "ACS" in tex

        # 4. Complete reproducibility artifacts
        for req_file in (
            "README.md",
            "REPRODUCIBILITY.md",
            "metadata/omnibio_v4_croissant.json",
            "metadata/public_oa_sample_manifest.json",
            "scripts/reproduce_public_artifact.py",
            "scripts/build_public_oa_sample.py",
            "OmniBio_PVLDB2027_Artifact_Dashboard.html",
            "omnibio_sys/data_model.py",
            "omnibio_sys/operators.py",
            "omnibio_sys/adversarial_gate.py",
            "omnibio_sys/selftest.py",
            "latex/archive_research12p/main.pdf",
            "benchmarks/exp2c_frontier_llm_baseline.py",
            "results/exp2c_frontier_llm_completions.jsonl",
            "results/exp2c_frontier_llm_results.json",
        ):
            assert (paper_dir / req_file).exists(), f"Missing reproducibility artifact: {req_file}"
        assert not (paper_dir / "tests" / "_pdf_preview").exists(), "Temporary tests/_pdf_preview/ directory must be deleted!"
