#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniBio Independent Read-Only Forensic Verifier (`AdversarialGate`).

Enforces strict architectural separation between builder/miner operators and
promotion gating. Operates strictly READ-ONLY on candidate DataFrames or Parquet
artifacts and returns structured `AuditVerdict` reports across 8 forensic gates:
  1. Arrow Schema & Controlled-Vocabulary / Sequence Alphabet Integrity
  2. RDKit SMILES Validity & Isonitrile / Synthesis-Intermediate Scan
  3. Thermodynamic Parity (pAffinity / deltaG / 1 fM..10 M / Folding / V2 Label)
  4. Bin-Midpoint & Constant-Uncensored-Column Trap Detection
  5. Forbidden Kinetic / RU / Optical `nm` / Error-Column Regex Detection
  6. Provenance Anti-Aggregator / Depositor / Curator Disguise Gate
  7. Global Pair Uniqueness & Zero-Drift Bijection Gate
  8. Zero-Leakage Blinding Gate (9-Column Erasure + Opaque Prefix Regexes)
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

from .data_model import (
    AA_RE,
    ALLOWED_MEASUREMENT_SCOPES,
    ALLOWED_MODALITIES,
    ALLOWED_ORIGINAL_SOURCE_TYPES,
    ALLOWED_REPRESENTATION_FORMATS,
    ALLOWED_SPLITS,
    DEFAULT_BLINDING_POLICY,
    DNA_RE,
    GENOTYPE_OR_HASH_RE,
    PAIR_UNIQUE_ARROW_SCHEMA,
    PAIR_UNIQUE_COLUMNS,
    RNA_RE,
    UNIFIED_ARROW_SCHEMA,
    UNIFIED_COLUMNS,
    BlindingPolicy,
    compute_target_key,
)
from .operators import (
    BIOLIPOX_RE,
    DISGUISED_ORIGIN_RE,
    ISONITRILE_RE,
    FrozenCodeDriftError,
    FrozenCodeRegistry,
    validate_thermodynamic_parity,
    verify_zero_frozen_code_drift,
)

RDLogger.DisableLog("rdApp.*")

# Exact forbidden kinetic / SPR RU / Octet optical nm / error / non-IC50 assay regex
FORBIDDEN_ASSAY_COL_RE = re.compile(
    r"(?:Bound\s*\(\s*RU\s*\)|Captured\s*\(\s*RU\s*\)|Binding\s*\(\s*RU\s*\)|Response\s*\(\s*RU\s*\)|\bRmax\b|"
    r"Loading\s*\(\s*nm\b|Response\s*\(\s*nm\b|Shift\s*\(\s*nm\b|"
    r"\bk\s*d\s*\(\s*[×x]?\s*10\s*\^?\s*[-−]|\bk\s*a\s*\(\s*[×x]?\s*10\s*\^?|\bk_?\s*off\b|\bk_?\s*on\b|"
    r"Biacore\s+Kd\b|\bt\s*1/2\b|\bhalf[\-\s]?life\b|"
    r"\bKD\s+Error\b|\bStandard\s+Error\s+of\s+KD\b|(?:^|;\s*Col=)(?:Mean\s+)?(?:Std\.?|SD|SEM)\s*\(|"
    r"\b(?:EC50|IC50|KD|Kd|Ki)_SD\b|\bStDev\b|\bStdDev\b|"
    r"EC50\s+n\s*=|Multiple\s+of\s+(?:EC50|IC50|KD)|\bSelectivity\s+Ratio\b|\bFold[\-\s]?Change\b|"
    r"\bRel(?:ative)?\s+IC\s*50\b|\bMCF\s+at\b|\bMFI\b|\bEmax\b|%\s*Max\b|%\s*BE\b|%\s*Blocking\b|%\s*Inhibition\b|"
    r"Velocity\s+Index\s+at\b|\bIC\s*(?:10|20|25|80|90)\b|\bEC\s*(?:10|20|25|80|90)\b|"
    r"Blocking\s+Assay\s*-\s*\d+\s*[uµμ]M)",
    re.IGNORECASE,
)

RIGHT_CENSORED_V2_RE = re.compile(r"(?:^|;)rel=>=?")

DEFAULT_BLINDED_FORBIDDEN_KEYWORDS: Tuple[str, ...] = (
    "HER2", "MAPK14", "SARS", "Influenza", "Thrombin", "EGFR", "DDR1", "ADAMTS13", "VEGFA",
)


@dataclass
class AuditVerdict:
    """Structured PASS/FAIL verdict emitted by `AdversarialGate`."""

    target_name: str
    verdict: str  # "PASS" or "FAIL"
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    @property
    def passed(self) -> bool:
        return self.verdict == "PASS" and len(self.errors) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_name": self.target_name,
            "verdict": self.verdict,
            "passed": self.passed,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": self.checks,
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


def detect_bin_midpoint_and_constant_col_traps(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Forensic detector for symbolic potency bins converted to repeated midpoints
    (e.g., decade midpoints 550 / 5500 nM, 5/50/500 traps, low-cardinality uncensored
    patents) and constant uncensored columns (e.g., fixed reagent concentration parsed as IC50).
    """
    anomalies: List[Dict[str, Any]] = []
    if df.empty or "affinity_value_nM" not in df.columns:
        return anomalies

    cond_s = df["assay_conditions_or_replicate"].fillna("").astype(str) if "assay_conditions_or_replicate" in df.columns else pd.Series("", index=df.index)
    lbl_s = pd.to_numeric(df["binding_label"], errors="coerce").fillna(-1) if "binding_label" in df.columns else pd.Series(-1, index=df.index)
    is_cens = (lbl_s == -1) | cond_s.str.contains(r"(?:rel|op|censor)\s*=\s*[<>]=?", regex=True, na=False)

    bin_kw_mask = cond_s.str.contains(r"(?:\bbin\s*=|\bmidpoint\b|\+\+\+|\bgrade\s*=\s*[A-D]\b)", case=False, regex=True, na=False)
    if bin_kw_mask.any():
        anomalies.append({
            "reason": "explicit_bin_or_midpoint_keyword_in_conditions",
            "row_count": int(bin_kw_mask.sum()),
            "sample_conditions": cond_s[bin_kw_mask].drop_duplicates().head(5).tolist(),
        })

    ref_col = "normalized_ref_id" if "normalized_ref_id" in df.columns else "dataset_id"
    valid_aff = pd.to_numeric(df["affinity_value_nM"], errors="coerce")
    uncens_mask = (~is_cens) & valid_aff.notna() & (valid_aff > 0)
    if not uncens_mask.any():
        return anomalies

    uncens = pd.DataFrame({
        "ref": df.loc[uncens_mask, ref_col].fillna("").astype(str),
        "val": valid_aff.loc[uncens_mask].round(6),
        "metric": df.loc[uncens_mask, "affinity_metric_type"].fillna("").astype(str) if "affinity_metric_type" in df.columns else "",
        "cond": cond_s.loc[uncens_mask],
        "src_type": df.loc[uncens_mask, "original_source_type"].fillna("").astype(str) if "original_source_type" in df.columns else "",
    })

    # Apply patent-level midpoint cardinality heuristics on Patent rows (or explicit patent IDs)
    pat_uncens = uncens[(uncens["src_type"] == "Patent") | uncens["ref"].str.startswith("PATENT:")]
    for pat_id, grp in pat_uncens.groupby("ref"):
        n_rows = len(grp)
        if n_rows < 12:
            continue
        vc = grp["val"].value_counts()
        n_uniq = len(vc)
        top_val = float(vc.index[0])
        top_cnt = int(vc.iloc[0])
        top_frac = top_cnt / n_rows
        is_round_censor_like = top_val in {100.0, 500.0, 1000.0, 5000.0, 10000.0, 20000.0, 30000.0, 50000.0, 100000.0}

        if n_rows >= 12 and n_uniq <= 4:
            anomalies.append({
                "patent": str(pat_id),
                "reason": f"low_cardinality_uncensored_values (n_rows={n_rows}, n_unique={n_uniq})",
                "value_counts": {str(k): int(v) for k, v in vc.head(5).items()},
            })
        elif (
            {550.0, 5500.0}.issubset(set(vc.index.tolist()))
            and (n_uniq <= 10 or (int(vc.get(550.0, 0)) + int(vc.get(5500.0, 0))) / n_rows >= 0.20)
        ) or (550.0 in vc.index and int(vc[550.0]) >= 4 and n_uniq <= 5):
            anomalies.append({
                "patent": str(pat_id),
                "reason": f"suspected_decade_bin_midpoints_550_5500 (n_rows={n_rows}, n_unique={n_uniq})",
                "value_counts": {str(k): int(v) for k, v in vc.head(5).items()},
            })
        elif n_rows >= 15 and top_cnt >= 15 and top_frac >= 0.65 and not is_round_censor_like:
            anomalies.append({
                "patent": str(pat_id),
                "reason": f"repeated_identical_uncensored_value (n_rows={n_rows}, val={top_val} x {top_cnt})",
                "value_counts": {str(k): int(v) for k, v in vc.head(5).items()},
            })
        elif n_rows >= 25 and top_cnt >= 20 and top_frac >= 0.60 and top_val in {5.0, 50.0, 500.0, 250.0, 2500.0}:
            anomalies.append({
                "patent": str(pat_id),
                "reason": f"suspected_bin_midpoint_5_50_500 (n_rows={n_rows}, val={top_val} x {top_cnt})",
                "value_counts": {str(k): int(v) for k, v in vc.head(5).items()},
            })

    # Per-(ref, Col) constant uncensored column trap
    uncens["_col"] = uncens["cond"].str.extract(r"Col=([^;]+)")[0].fillna("")
    with_col = uncens[uncens["_col"] != ""]
    if not with_col.empty:
        for (ref_id, col_name, metric), cgrp in with_col.groupby(["ref", "_col", "metric"]):
            if len(cgrp) >= 8 and cgrp["val"].nunique() == 1:
                only_val = float(cgrp["val"].iloc[0])
                anomalies.append({
                    "patent": str(ref_id),
                    "reason": f"constant_uncensored_column (col={col_name}, metric={metric}, n={len(cgrp)}, val={only_val})",
                    "value_counts": {str(only_val): int(len(cgrp))},
                })
    return anomalies


def detect_forbidden_assay_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Scan assay/condition/metric columns for forbidden kinetic, RU, optical nm, or error-col leaks."""
    if df.empty:
        return {"hit_count": 0, "samples": []}
    hit_mask = pd.Series(False, index=df.index)
    sample_vals: List[str] = []
    for col in ("assay_conditions_or_replicate", "platform_or_assay", "affinity_metric_type"):
        if col not in df.columns:
            continue
        s = df[col].fillna("").astype(str)
        m = s.str.contains(FORBIDDEN_ASSAY_COL_RE, regex=True, na=False)
        if m.any():
            hit_mask |= m
            for v in s[m].drop_duplicates().head(5).tolist():
                if len(sample_vals) < 10:
                    sample_vals.append(f"{col}:{v}")
    return {"hit_count": int(hit_mask.sum()), "samples": sample_vals}


def validate_smiles_column(
    df: pd.DataFrame,
    max_unique_check: Optional[int] = None,
    check_isonitrile: bool = True,
) -> Dict[str, Any]:
    """Validate unique Canonical_SMILES entries via RDKit MolFromSmiles and isonitrile scan."""
    if df.empty or "binder_representation_format" not in df.columns:
        return {"checked_unique_smiles": 0, "invalid_smiles_count": 0, "empty_atom_count": 0, "isonitrile_count": 0}
    smi_mask = df["binder_representation_format"] == "Canonical_SMILES"
    if not smi_mask.any():
        return {"checked_unique_smiles": 0, "invalid_smiles_count": 0, "empty_atom_count": 0, "isonitrile_count": 0}

    uniq = pd.Series(df.loc[smi_mask, "binder_seq_or_smiles"].dropna().astype(str).unique())
    uniq = uniq[uniq != ""]
    if max_unique_check is not None and max_unique_check > 0 and len(uniq) > max_unique_check:
        uniq = uniq.sample(n=max_unique_check, random_state=42)

    invalid: List[str] = []
    empty_atoms: List[str] = []
    isonitriles: List[str] = []
    mol_from = Chem.MolFromSmiles
    for smi in uniq.tolist():
        mol = mol_from(smi)
        if mol is None:
            invalid.append(smi)
        elif mol.GetNumAtoms() == 0:
            empty_atoms.append(smi)
        if check_isonitrile and ISONITRILE_RE.search(smi):
            isonitriles.append(smi)

    return {
        "checked_unique_smiles": int(len(uniq)),
        "invalid_smiles_count": int(len(invalid)),
        "invalid_smiles_samples": invalid[:5],
        "empty_atom_count": int(len(empty_atoms)),
        "isonitrile_count": int(len(isonitriles)),
        "isonitrile_samples": isonitriles[:5],
    }


def audit_provenance_origins(df: pd.DataFrame) -> Dict[str, Any]:
    """Detect numeric PubChem depositor IDs, curator leaks, or secondary aggregators in primary origins."""
    if df.empty:
        return {"unresolved_secondary": 0, "disguised_primary_origins": 0, "samples": []}
    ost = df["original_source_type"].fillna("").astype(str)
    unres_mask = ost == "Unresolved_Secondary"
    non_unres = ~unres_mask
    if not non_unres.any():
        return {"unresolved_secondary": int(unres_mask.sum()), "disguised_primary_origins": 0, "samples": []}
    orig = df.loc[non_unres, "experiment_origin_lab_or_company"].fillna("").astype(str).str.strip()
    orig_clean = orig.str.replace(BIOLIPOX_RE, "", regex=True).str.strip()
    bad_mask = (orig == "") | orig_clean.str.contains(DISGUISED_ORIGIN_RE, regex=True, na=False)
    return {
        "unresolved_secondary": int(unres_mask.sum()),
        "disguised_primary_origins": int(bad_mask.sum()),
        "samples": orig[bad_mask].drop_duplicates().head(10).tolist(),
    }


class AdversarialGate:
    """
    Independent read-only forensic verifier (`AdversarialGate`).

    Every candidate unified corpus, pair-unique table, and blinded export must pass
    `AdversarialGate` with `verdict == "PASS"` before atomic promotion.
    """

    def __init__(
        self,
        policy: BlindingPolicy = DEFAULT_BLINDING_POLICY,
        paff_tol_unified: float = 0.05,
        paff_tol_pair_unique: float = 1e-4,
        dg_tol: float = 0.35,
        max_smiles_check: Optional[int] = None,
        check_isonitrile_in_unified: bool = False,
    ) -> None:
        self.policy = policy
        self.paff_tol_unified = paff_tol_unified
        self.paff_tol_pair_unique = paff_tol_pair_unique
        self.dg_tol = dg_tol
        self.max_smiles_check = max_smiles_check
        self.check_isonitrile_in_unified = check_isonitrile_in_unified

    @staticmethod
    def _check_schema_and_enums(
        df: pd.DataFrame,
        expected_cols: Sequence[str],
        check_target_seq: bool = True,
        check_placeholders: bool = True,
    ) -> Tuple[List[str], Dict[str, Any]]:
        errs: List[str] = []
        info: Dict[str, Any] = {"rows": len(df), "columns": len(df.columns)}

        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            errs.append(f"Missing required columns: {missing}")
            return errs, info
        if list(df.columns[: len(expected_cols)]) != list(expected_cols):
            errs.append("Column ordering mismatch against canonical Arrow schema")
        if df.empty:
            errs.append("Table is empty (0 rows)")
            return errs, info

        bad_mod = set(df["modality"].fillna("").astype(str).unique()) - ALLOWED_MODALITIES
        if bad_mod:
            errs.append(f"Invalid modality values: {sorted(bad_mod)}")
        bad_scope = set(df["measurement_scope"].fillna("").astype(str).unique()) - ALLOWED_MEASUREMENT_SCOPES
        if bad_scope:
            errs.append(f"Invalid measurement_scope values: {sorted(bad_scope)}")
        bad_fmt = set(df["binder_representation_format"].fillna("").astype(str).unique()) - ALLOWED_REPRESENTATION_FORMATS
        if bad_fmt:
            errs.append(f"Invalid binder_representation_format values: {sorted(bad_fmt)}")
        bad_src = set(df["original_source_type"].fillna("").astype(str).unique()) - ALLOWED_ORIGINAL_SOURCE_TYPES
        if bad_src:
            errs.append(f"Invalid original_source_type values: {sorted(bad_src)}")
        bad_split = set(df["split"].fillna("").astype(str).unique()) - ALLOWED_SPLITS
        if bad_split:
            errs.append(f"Invalid split values: {sorted(bad_split)}")

        fmt = df["binder_representation_format"].fillna("").astype(str)
        b1 = df["binder_seq_or_smiles"].fillna("").astype(str)
        non_ccd = fmt != "PDB_CCD"
        n_empty_binder = int((b1[non_ccd] == "").sum())
        if n_empty_binder > 0:
            errs.append(f"Found {n_empty_binder} non-CCD rows with empty binder_seq_or_smiles")

        aa_m = fmt == "AA_Sequence"
        if aa_m.any():
            n_bad_aa = int((~b1.loc[aa_m].str.match(AA_RE)).sum())
            if n_bad_aa > 0:
                errs.append(f"Found {n_bad_aa} invalid AA_Sequence rows")
        dna_m = fmt == "DNA_Base_Sequence"
        if dna_m.any():
            n_bad_dna = int((~b1.loc[dna_m].str.match(DNA_RE)).sum())
            if n_bad_dna > 0:
                errs.append(f"Found {n_bad_dna} invalid DNA_Base_Sequence rows")
        rna_m = fmt == "RNA_Base_Sequence"
        if rna_m.any():
            n_bad_rna = int((~b1.loc[rna_m].str.match(RNA_RE)).sum())
            if n_bad_rna > 0:
                errs.append(f"Found {n_bad_rna} invalid RNA_Base_Sequence rows")

        if check_placeholders:
            n_ph = int(b1.str.contains(GENOTYPE_OR_HASH_RE, na=False).sum())
            if n_ph > 0:
                errs.append(f"Found {n_ph} forbidden genotype/hash/placeholder tokens in binder_seq_or_smiles")
            prot_ph = int(
                (
                    df["target_id"].fillna("").astype(str).str.startswith("PROT_SEQ_")
                    | df["target_sequence"].fillna("").astype(str).str.startswith("PROT_SEQ_")
                ).sum()
            )
            if prot_ph > 0:
                errs.append(f"Found {prot_ph} truncated PROT_SEQ_ target placeholders")

        if check_target_seq:
            need_t = (df["measurement_scope"] != "Folding_Stability") & (~df["target_id"].fillna("").astype(str).str.startswith("CELL_LINE:"))
            n_empty_t = int((need_t & (df["target_sequence"].fillna("").astype(str) == "")).sum())
            if n_empty_t > 0:
                errs.append(f"Found {n_empty_t} non-folding binding rows with empty target_sequence")

        info["schema_errors"] = len(errs)
        return errs, info

    def audit_unified_dataframe(
        self,
        df: pd.DataFrame,
        target_name: str = "unified_dataframe",
        check_isonitrile: Optional[bool] = None,
        strict_patent_gates: bool = True,
    ) -> AuditVerdict:
        """Run full forensic audit on a 39-column unified DataFrame."""
        t0 = time.perf_counter()
        errors: List[str] = []
        warnings: List[str] = []
        checks: Dict[str, Any] = {}

        # 1. Schema & Enums
        sch_errs, sch_info = self._check_schema_and_enums(df, UNIFIED_COLUMNS)
        errors.extend(sch_errs)
        checks["schema"] = sch_info
        if df.empty or any(c not in df.columns for c in UNIFIED_COLUMNS):
            return AuditVerdict(target_name, "FAIL", errors, warnings, checks, time.perf_counter() - t0)

        # 2. RDKit SMILES
        iso_flag = self.check_isonitrile_in_unified if check_isonitrile is None else check_isonitrile
        smi_res = validate_smiles_column(df, max_unique_check=self.max_smiles_check, check_isonitrile=iso_flag)
        checks["smiles"] = smi_res
        if smi_res["invalid_smiles_count"] > 0 or smi_res["empty_atom_count"] > 0:
            errors.append(
                f"RDKit SMILES failure: invalid={smi_res['invalid_smiles_count']}, empty={smi_res['empty_atom_count']}"
            )
        if iso_flag and smi_res["isonitrile_count"] > 0:
            errors.append(f"Isonitrile [C-]#[N+] artifact detected in {smi_res['isonitrile_count']} unique SMILES")

        # 3. Thermodynamic invariants & V2 right-censored label rule
        thermo = validate_thermodynamic_parity(df, paff_tol=self.paff_tol_unified, dg_tol=self.dg_tol)
        thermo_clean = {k: v for k, v in thermo.items() if k != "violation_mask"}
        checks["thermodynamics"] = thermo_clean
        if not thermo["passed"]:
            errors.append(f"Thermodynamic invariant violation: {thermo_clean}")

        cond_s = df["assay_conditions_or_replicate"].fillna("").astype(str)
        ds_s = df["dataset_id"].fillna("").astype(str)
        rc_mask = cond_s.str.contains(RIGHT_CENSORED_V2_RE, regex=True, na=False) & (df["affinity_value_nM"] < 10_000.0)
        bad_rc_mask = rc_mask & (df["binding_label"] == 1)
        bad_rc = int(bad_rc_mask.sum())
        checks["v2_right_censor_violations"] = bad_rc
        if bad_rc > 0:
            is_legacy_agg_only = (~strict_patent_gates) and bool(
                ds_s.loc[bad_rc_mask].str.startswith(("CHEMBL37_", "SM_BDB")).all()
            )
            msg = f"V2 right-censored ;rel=> rows (<10 uM) marked binding_label=1: {bad_rc}"
            if is_legacy_agg_only:
                warnings.append(f"[legacy-upstream] {msg}")
            else:
                errors.append(msg)

        # 4. Bin-midpoint & constant-column traps
        traps = detect_bin_midpoint_and_constant_col_traps(df)
        checks["bin_midpoint_and_constant_col_traps"] = traps
        if traps:
            if strict_patent_gates:
                errors.append(f"Bin-midpoint / constant-column traps detected: {len(traps)} ({traps[0]['reason']})")
            else:
                # Enforce hard FAIL on OmniBio-mined GP_* rows; warn on upstream legacy ChEMBL/BindingDB patent midpoints
                gp_df = df[ds_s.str.startswith("GP_")]
                gp_traps = detect_bin_midpoint_and_constant_col_traps(gp_df) if not gp_df.empty else []
                checks["gp_mined_bin_traps"] = gp_traps
                if gp_traps:
                    errors.append(f"Bin-midpoint / constant-column traps in GP_* mined patents: {len(gp_traps)}")
                else:
                    warnings.append(
                        f"[legacy-upstream] {len(traps)} upstream ChEMBL/BindingDB patent midpoint traps detected (0 in GP_*)"
                    )

        # 5. Forbidden kinetic / RU / nm regexes
        forb = detect_forbidden_assay_columns(df)
        checks["forbidden_assay_columns"] = forb
        if forb["hit_count"] > 0:
            errors.append(f"Forbidden kinetic/RU/nm assay columns detected: {forb['hit_count']} samples={forb['samples'][:3]}")

        # 6. Provenance anti-aggregator disguises
        prov = audit_provenance_origins(df)
        checks["provenance_origins"] = prov
        if prov["disguised_primary_origins"] > 0:
            errors.append(
                f"Disguised aggregator/depositor/curator origins detected: {prov['disguised_primary_origins']} samples={prov['samples'][:3]}"
            )

        verdict = "PASS" if not errors else "FAIL"
        return AuditVerdict(target_name, verdict, errors, warnings, checks, time.perf_counter() - t0)

    def audit_pair_unique_and_blinded(
        self,
        full_df: pd.DataFrame,
        blind_df: pd.DataFrame,
        map_df: pd.DataFrame,
        src_map_df: pd.DataFrame,
        org_map_df: pd.DataFrame,
        ds_map_df: pd.DataFrame,
        frozen_baseline: Optional[FrozenCodeRegistry] = None,
        blinded_summary_text: Optional[str] = None,
        forbidden_keywords: Sequence[str] = DEFAULT_BLINDED_FORBIDDEN_KEYWORDS,
        target_name: str = "pair_unique_and_blinded",
    ) -> AuditVerdict:
        """
        Comprehensive independent verification of 44-column FULL + BLINDED tables,
        all 4 bijective code mapping tables, zero-drift frozen-code preservation,
        and zero-leakage blinding.
        """
        t0 = time.perf_counter()
        errors: List[str] = []
        warnings: List[str] = []
        checks: Dict[str, Any] = {}

        # 1. Schema checks
        f_errs, f_info = self._check_schema_and_enums(full_df, PAIR_UNIQUE_COLUMNS)
        b_errs, b_info = self._check_schema_and_enums(blind_df, PAIR_UNIQUE_COLUMNS, check_target_seq=False)
        errors.extend([f"[FULL] {e}" for e in f_errs])
        errors.extend([f"[BLIND] {e}" for e in b_errs])
        checks["full_schema"] = f_info
        checks["blind_schema"] = b_info
        if len(full_df) != len(blind_df):
            errors.append(f"Row count mismatch: full={len(full_df)} vs blind={len(blind_df)}")
        if errors:
            return AuditVerdict(target_name, "FAIL", errors, warnings, checks, time.perf_counter() - t0)

        # 2. Post-aggregation strict thermodynamic parity (tol=1e-4 on pAffinity)
        thermo = validate_thermodynamic_parity(full_df, paff_tol=self.paff_tol_pair_unique, dg_tol=self.dg_tol)
        thermo_clean = {k: v for k, v in thermo.items() if k != "violation_mask"}
        checks["thermodynamics_post_agg"] = thermo_clean
        if not thermo["passed"]:
            errors.append(f"Post-aggregation thermodynamic violation: {thermo_clean}")

        # 3. RDKit SMILES validity on FULL
        smi_res = validate_smiles_column(full_df, max_unique_check=self.max_smiles_check, check_isonitrile=False)
        checks["smiles"] = smi_res
        if smi_res["invalid_smiles_count"] > 0 or smi_res["empty_atom_count"] > 0:
            errors.append(f"Invalid RDKit SMILES in FULL pair-unique: {smi_res}")

        # 4. Global pair uniqueness in FULL & BLINDED + provenance bijection collision check
        b2b = hashlib.blake2b
        seen_full: Set[bytes] = set()
        dup_full = 0
        for fmt, b1, b2, ccd, tseq, tid in zip(
            full_df["binder_representation_format"],
            full_df["binder_seq_or_smiles"],
            full_df["binder_chain2_seq"],
            full_df["ligand_ccd"],
            full_df["target_sequence"],
            full_df["target_id"],
        ):
            tk = compute_target_key(str(tseq or ""), str(tid or ""))
            d = b2b(f"{tk}\x1f{fmt}\x1f{b1}\x1f{b2}\x1f{ccd}".encode("utf-8"), digest_size=16).digest()
            if d in seen_full:
                dup_full += 1
            else:
                seen_full.add(d)

        seen_blind: Set[bytes] = set()
        dup_blind = 0
        for fmt, b1, b2, ccd, tseq, tcode in zip(
            blind_df["binder_representation_format"],
            blind_df["binder_seq_or_smiles"],
            blind_df["binder_chain2_seq"],
            blind_df["ligand_ccd"],
            blind_df["target_sequence"],
            blind_df["target_code"],
        ):
            tk = str(tseq) if tseq else f"CODE:{tcode}"
            d = b2b(f"{tk}\x1f{fmt}\x1f{b1}\x1f{b2}\x1f{ccd}".encode("utf-8"), digest_size=16).digest()
            if d in seen_blind:
                dup_blind += 1
            else:
                seen_blind.add(d)

        checks["pair_uniqueness"] = {
            "unique_pairs_full": len(seen_full),
            "duplicate_pairs_full": dup_full,
            "unique_pairs_blind": len(seen_blind),
            "duplicate_pairs_blind": dup_blind,
        }
        if dup_full > 0:
            errors.append(f"Found {dup_full} duplicate pairs in FULL table")
        if dup_blind > 0:
            errors.append(f"Found {dup_blind} duplicate pairs in BLINDED table")

        # 5. Bijection & mapping table consistency (0 collisions, exact sums)
        src_to_nrefs: Dict[str, Set[str]] = defaultdict(set)
        for sc, nr in full_df[["source_code", "normalized_ref_id"]].drop_duplicates().itertuples(index=False):
            key_ref = "Unresolved_Secondary" if str(nr or "") in ("", "Unresolved_Secondary") else str(nr)
            src_to_nrefs[str(sc)].add(key_ref)
        org_to_names: Dict[str, Set[str]] = defaultdict(set)
        for oc, onm in full_df[["origin_lab_code", "experiment_origin_lab_or_company"]].drop_duplicates().itertuples(index=False):
            key_org = "Unresolved_Secondary" if str(onm or "") in ("", "Unresolved_Secondary") else str(onm)
            org_to_names[str(oc)].add(key_org)

        src_collisions = sum(1 for v in src_to_nrefs.values() if len(v) > 1)
        org_collisions = sum(1 for v in org_to_names.values() if len(v) > 1)
        tgt_map_dups = int(map_df["target_code"].duplicated().sum())
        src_map_dups = int(src_map_df["source_code"].duplicated().sum())
        org_map_dups = int(org_map_df["origin_lab_code"].duplicated().sum())
        ds_map_dups = int(ds_map_df["dataset_code"].duplicated().sum())

        checks["bijection"] = {
            "source_code_collisions": src_collisions,
            "origin_lab_code_collisions": org_collisions,
            "target_map_duplicates": tgt_map_dups,
            "source_map_duplicates": src_map_dups,
            "origin_map_duplicates": org_map_dups,
            "dataset_map_duplicates": ds_map_dups,
            "target_pairs_sum": int(map_df["unique_pairs_count"].sum()),
            "source_pairs_sum": int(src_map_df["unique_pairs_count"].sum()),
            "origin_pairs_sum": int(org_map_df["unique_pairs_count"].sum()),
        }
        if src_collisions > 0:
            errors.append(f"source_code collisions: {src_collisions}")
        if org_collisions > 0:
            errors.append(f"origin_lab_code collisions: {org_collisions}")
        if tgt_map_dups or src_map_dups or org_map_dups or ds_map_dups:
            errors.append("Duplicate codes found in mapping tables")
        if int(map_df["unique_pairs_count"].sum()) != len(full_df):
            errors.append("Target mapping unique_pairs_count sum != full row count")
        if int(src_map_df["unique_pairs_count"].sum()) != len(full_df):
            errors.append("Source mapping unique_pairs_count sum != full row count")
        if int(org_map_df["unique_pairs_count"].sum()) != len(full_df):
            errors.append("Origin mapping unique_pairs_count sum != full row count")

        # 6. Zero-drift gate against frozen baseline if supplied
        if frozen_baseline is not None:
            try:
                drift = verify_zero_frozen_code_drift(frozen_baseline, map_df, src_map_df, org_map_df, ds_map_df)
                checks["frozen_code_drift"] = drift
            except FrozenCodeDriftError as exc:
                checks["frozen_code_drift"] = {"error": str(exc)}
                errors.append(str(exc))

        # 7. Zero-leakage blinding check
        leak_counts = self.policy.audit_zero_leakage(blind_df)
        checks["blinding_leakage"] = leak_counts
        if leak_counts["total_leaks"] > 0:
            errors.append(f"Blinding leakage detected: {leak_counts}")

        if blinded_summary_text is not None:
            low_txt = blinded_summary_text.lower()
            leaked_kws = [kw for kw in forbidden_keywords if kw.lower() in low_txt]
            checks["blinded_summary_keyword_leaks"] = leaked_kws
            if leaked_kws:
                errors.append(f"Blinded summary leaked forbidden keywords: {leaked_kws}")

        # 8. Provenance anti-aggregator & forbidden assay check on FULL
        prov = audit_provenance_origins(full_df)
        checks["provenance_origins"] = prov
        if prov["disguised_primary_origins"] > 0:
            errors.append(f"Disguised origins in FULL: {prov['disguised_primary_origins']} samples={prov['samples'][:3]}")

        forb = detect_forbidden_assay_columns(full_df)
        checks["forbidden_assay_columns"] = forb
        if forb["hit_count"] > 0:
            errors.append(f"Forbidden kinetic/RU/nm assay columns in FULL: {forb['hit_count']}")

        verdict = "PASS" if not errors else "FAIL"
        return AuditVerdict(target_name, verdict, errors, warnings, checks, time.perf_counter() - t0)

    def audit_output_directory(
        self,
        out_dir: Union[str, Path],
        frozen_baseline: Optional[FrozenCodeRegistry] = None,
    ) -> AuditVerdict:
        """Read-only directory audit loading promoted pair-unique FULL, BLINDED, and mapping files."""
        d = Path(out_dir)
        full_df = pq.read_table(str(d / "omnibio_v2_pair_unique_full.parquet")).to_pandas()
        blind_df = pq.read_table(str(d / "omnibio_v2_pair_unique_antigen_blinded.parquet")).to_pandas()
        map_df = pd.read_parquet(d / "target_code_to_antigen_mapping.parquet")
        src_map_df = pd.read_parquet(d / "source_code_to_provenance_mapping.parquet")
        org_map_df = pd.read_parquet(d / "origin_lab_code_to_name_mapping.parquet")
        ds_map_df = pd.read_csv(d / "dataset_code_to_id_mapping.csv", dtype=str).fillna("")
        return self.audit_pair_unique_and_blinded(
            full_df=full_df,
            blind_df=blind_df,
            map_df=map_df,
            src_map_df=src_map_df,
            org_map_df=org_map_df,
            ds_map_df=ds_map_df,
            frozen_baseline=frozen_baseline,
            target_name=str(d.name),
        )
