#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniBio Formal Data Model, Precedence Lattice, Pluggable Physics Constraint Registry
(Sigma_phys), and Zero-Leakage Blinding Policy.

Provides the domain-agnostic relational & invariant contracts shared across all 5
OmniBio streaming operators (`operators.py`) and the independent read-only forensic
verifier (`adversarial_gate.py`).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore

# ---------------------------------------------------------------------------
# Physical & Thermodynamic Constants
# ---------------------------------------------------------------------------
R_KCAL: float = 1.98720425864083e-3  # Ideal gas constant in kcal / (mol * K)
RT_298K: float = 0.59248             # R * 298.15 K in kcal/mol
LN10: float = 2.302585092994046      # ln(10)
DEFAULT_TEMP_C: float = 25.0
AFFINITY_MIN_NM: float = 1e-6        # 1 fM lower physical bound
AFFINITY_MAX_NM: float = 1e10        # 10 M upper physical bound
BINDING_THRESHOLD_NM: float = 10_000.0

# ---------------------------------------------------------------------------
# Exact 39-Column Unified & 44-Column Pair-Unique / Blinded Arrow Schemas
# ---------------------------------------------------------------------------
UNIFIED_ARROW_SCHEMA: pa.Schema = pa.schema([
    # 1. Core Identifiers & Modality Classification
    ("record_id", pa.string()),
    ("dataset_id", pa.string()),
    ("modality", pa.string()),
    ("binder_format", pa.string()),
    ("ligand_or_binder_type", pa.string()),
    # 2. Experimental Assay & Quantitative Affinity / Selection Readouts
    ("platform_or_assay", pa.string()),
    ("experimental_method", pa.string()),
    ("measurement_scope", pa.string()),
    ("affinity_metric_type", pa.string()),
    ("affinity_value_nM", pa.float64()),
    ("pAffinity", pa.float64()),
    ("delta_g_kcal_mol", pa.float64()),
    ("enrichment_score", pa.float64()),
    ("assay_temperature_C", pa.float64()),
    ("assay_conditions_or_replicate", pa.string()),
    # 3. Canonical Binder Representation
    ("binder_seq_or_smiles", pa.string()),
    ("binder_chain2_seq", pa.string()),
    ("ligand_ccd", pa.string()),
    ("binder_representation_format", pa.string()),
    ("cdr_or_core_motif", pa.string()),
    # 4. Canonical Target Representation
    ("target_id", pa.string()),
    ("target_name", pa.string()),
    ("target_sequence", pa.string()),
    ("target_pdb_id", pa.string()),
    ("target_uniprot_id", pa.string()),
    # 5. Primary Source Provenance
    ("original_source_type", pa.string()),
    ("original_reference_id", pa.string()),
    ("normalized_ref_id", pa.string()),
    ("experiment_origin_lab_or_company", pa.string()),
    ("original_title_or_patent_title", pa.string()),
    ("open_access_source_url", pa.string()),
    ("source_citation", pa.string()),
    ("source_location", pa.string()),
    ("aggregator_source", pa.string()),
    # 6. Labels, Quality Flags & Splits
    ("binding_label", pa.int32()),
    ("is_nonspecific", pa.bool_()),
    ("split", pa.string()),
    # 7. Backward-Compatible Aliases
    ("seq_or_smiles", pa.string()),
    ("doi_or_pmid", pa.string()),
])

PAIR_EXTRA_FIELDS: List[pa.Field] = [
    pa.field("target_code", pa.string()),
    pa.field("source_code", pa.string()),
    pa.field("origin_lab_code", pa.string()),
    pa.field("n_merged_measurements", pa.int32()),
    pa.field("merged_methods_summary", pa.string()),
]

PAIR_UNIQUE_ARROW_SCHEMA: pa.Schema = pa.schema(list(UNIFIED_ARROW_SCHEMA) + PAIR_EXTRA_FIELDS)

BUCKET_ARROW_SCHEMA: pa.Schema = pa.schema(
    list(UNIFIED_ARROW_SCHEMA)
    + [
        pa.field("_target_key", pa.string()),
        pa.field("_pair_digest", pa.binary(16)),
    ]
)

# Compatibility aliases matching live OmniBio V2/V4 naming
V2_ARROW_SCHEMA = UNIFIED_ARROW_SCHEMA
PAIR_FULL_SCHEMA = PAIR_UNIQUE_ARROW_SCHEMA
PAIR_BLIND_SCHEMA = PAIR_UNIQUE_ARROW_SCHEMA
UNIFIED_COLUMNS: List[str] = [f.name for f in UNIFIED_ARROW_SCHEMA]
PAIR_UNIQUE_COLUMNS: List[str] = [f.name for f in PAIR_UNIQUE_ARROW_SCHEMA]

# ---------------------------------------------------------------------------
# Controlled Vocabularies & Validation Regexes
# ---------------------------------------------------------------------------
ALLOWED_MODALITIES: Set[str] = {
    "Small Molecule",
    "Antibody",
    "Peptide",
    "Nucleic Acid Aptamer",
    "Protein_Binder",
    "Protein_Folding_Stability",
}

ALLOWED_MEASUREMENT_SCOPES: Set[str] = {
    "Binding_Affinity",
    "Folding_Stability",
    "Display_Selection",
    "Functional_Bioassay",
}

ALLOWED_REPRESENTATION_FORMATS: Set[str] = {
    "AA_Sequence",
    "DNA_Base_Sequence",
    "RNA_Base_Sequence",
    "Canonical_SMILES",
    "PDB_CCD",
}

ALLOWED_ORIGINAL_SOURCE_TYPES: Set[str] = {
    "Primary_Literature",
    "Patent",
    "Preprint_OA",
    "In_House_WetLab",
    "PDB_Deposition",
    "Unresolved_Secondary",
}

ALLOWED_SPLITS: Set[str] = {"train", "val", "test"}

GENERIC_TARGET_NAMES: Set[str] = {
    "",
    "unresolved_secondary_target",
    "unknown",
    "unknown_protein",
    "unknown_uniprot",
    "target",
    "domain",
    "antigen",
}

FORBIDDEN_AGGREGATORS: Set[str] = {
    "bindingdb",
    "chembl",
    "biolip",
    "biolip2",
    "ppb-affinity",
    "ppb_affinity",
    "skempi",
    "skempi2",
    "pdbbind",
    "bindingmoad",
    "huggingface",
    "jglaser",
    "bindingnorm",
    "404ll",
    "omnidisplay",
    "sabdab",
    "surechembl",
    "pubchem",
    "iedb",
    "drugcentral",
    "iuphar",
    "gtopdb",
    "wombat",
    "zinc",
    "drugbank",
    "pdsp",
}

AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
DNA_RE = re.compile(r"^[ACGT]+$")
RNA_RE = re.compile(r"^[ACGU]+$")
GENOTYPE_OR_HASH_RE = re.compile(
    r"(?:GENOTYPE_|bn:measurement:|PROT_SEQ_|^SR\d|^CH65_|^CR9114_|^CR6261_|_ddg_|^pdb$|"
    r"^T\d+[LC]$|^G\d+[LC]$|\bTBA\b|PLACEHOLDER|DUMMY|MOCK_SEQ|SYNTHETIC_TEST)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Formal 7-Tuple Precedence Lattice
#   L(r) = (prov_rank, frozen_prim, mod_rank, quant_valid,
#           metric_priority, method_tier, record_id)
#   Total order: first 6 components DESCENDING, tie-breaker `record_id` ASCENDING.
# ---------------------------------------------------------------------------
MODALITY_PRIORITY: Dict[str, int] = {
    "Antibody": 6,
    "Peptide": 5,
    "Protein_Binder": 4,
    "Nucleic Acid Aptamer": 3,
    "Small Molecule": 2,
    "Protein_Folding_Stability": 1,
}

METRIC_PRIORITY: Dict[str, int] = {
    "Kd": 10,
    "Ki": 9,
    "deltaG": 8,
    "deltaG_unfolding": 8,
    "Kd/Ki": 7,
    "IC50": 6,
    "EC50": 5,
    "IC50/EC50": 4,
    "pChEMBL": 3,
    "Kd_or_Ki_or_IC50": 3,
    "Dose_Response_Censored": 2,
    "Kd_NonBinder_Censored": 2,
    "NGS_Enrichment": 1,
    "DEL_Enrichment": 1,
    "PBM_Normalized_Intensity": 1,
    "DESeq2_log2FoldChange": 1,
    "Binding_Binary": 1,
    "AlphaSeq_Below_LOD": 1,
    "CoCrystal_Complex_Binder": 1,
    "BLI_Screen_NonBinder": 1,
    "FACS_Binding_Score": 1,
    "SPR_Response_RU": 1,
    "SELEX_Enrichment_Pct": 1,
}

HIGH_TIER_METHODS: Set[str] = {
    "SPR",
    "ITC",
    "BLI",
    "KinExA",
    "MST",
    "AUC",
    "Tite-Seq",
    "SORTCERY",
    "IASP",
    "IAFL",
    "IARA",
    "IAGE",
    "SPR; ITC",
    "BLI; SPR",
    "GCI / KinExA / SwitchSENSE",
}

MID_TIER_METHODS: Set[str] = {
    "FPA",
    "RBA",
    "AlphaSeq",
    "AlphaSeq_Yeast_Display",
    "TR-FRET",
    "FRET",
    "ELISA",
    "ELISA_or_Neutralization_Assay",
    "Enzymatic",
    "Fluorescence_Titration",
    "Fluorescence_Binding",
    "MAGMA-Seq",
    "NanoBRET",
    "HTRF_Biochemical_Assay",
    "AlphaScreen",
    "MS_Binding",
    "Radioligand_Binding",
    "Radioligand Binding",
}


def method_tier(method: str) -> int:
    """Map an experimental method string to its biophysical quality tier in {1, 2, 3, 4}."""
    m = str(method or "")
    if m in HIGH_TIER_METHODS or any(
        tok in m for tok in ("SPR", "ITC", "BLI", "KinExA", "Tite-Seq", "SORTCERY", "AUC")
    ):
        return 4
    if m in MID_TIER_METHODS or any(
        tok in m for tok in ("FPA", "RBA", "AlphaSeq", "TR-FRET", "FRET", "ELISA", "Enzymatic")
    ):
        return 3
    if any(tok in m for tok in ("Cell_Assay", "Biochemical", "DEL", "Binding_Assay", "Functional_Assay")):
        return 2
    return 1


@dataclass(frozen=True)
class PrecedenceKey:
    """Single-record 7-tuple in OmniBio's deterministic pair-dedup precedence lattice."""

    prov_rank: int
    frozen_prim: int
    mod_rank: int
    quant_valid: int
    metric_priority: int
    method_tier_val: int
    record_id: str

    def sort_tuple(self) -> Tuple[int, int, int, int, int, int, str]:
        """Return tuple ordered for ascending sort so the winning record sorts first."""
        return (
            -self.prov_rank,
            -self.frozen_prim,
            -self.mod_rank,
            -self.quant_valid,
            -self.metric_priority,
            -self.method_tier_val,
            self.record_id,
        )


class PrecedenceLattice:
    """
    Formal 7-tuple total-order precedence lattice:
        L(r) = (prov_rank, frozen_prim, mod_rank, quant_valid,
                metric_priority, method_tier, record_id)

    Guarantees antisymmetry, transitivity, determinism (stable mergesort), and
    idempotence across repeated deduplication passes and incremental snapshot merges.
    """

    def __init__(
        self,
        modality_priority: Optional[Dict[str, int]] = None,
        metric_priority: Optional[Dict[str, int]] = None,
        method_tier_fn: Optional[Callable[[str], int]] = None,
    ) -> None:
        self.modality_priority = dict(modality_priority or MODALITY_PRIORITY)
        self.metric_priority = dict(metric_priority or METRIC_PRIORITY)
        self.method_tier_fn = method_tier_fn or method_tier

    @staticmethod
    def _rid_hash12(rid: str) -> bytes:
        return hashlib.blake2b(rid.encode("utf-8"), digest_size=12).digest()

    def key_for_record(
        self,
        record: Dict[str, Any],
        frozen_srcs: Optional[Set[str]] = None,
        frozen_orgs: Optional[Set[str]] = None,
        frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
    ) -> PrecedenceKey:
        """Compute the 7-tuple PrecedenceKey for a single mapping record."""
        ot = str(record.get("original_source_type") or "")
        nr = str(record.get("normalized_ref_id") or "")
        og = str(record.get("experiment_origin_lab_or_company") or "")
        rid = str(record.get("record_id") or "")
        mod = str(record.get("modality") or "")
        mt = str(record.get("affinity_metric_type") or "")
        meth = str(record.get("experimental_method") or "")
        val_nm = record.get("affinity_value_nM")
        dg = record.get("delta_g_kcal_mol")

        prov_rank = 0 if ot == "Unresolved_Secondary" else 1
        win_set = frozen_winner_rid_hashes or set()
        f_srcs = frozen_srcs or set()
        f_orgs = frozen_orgs or set()
        if ot != "Unresolved_Secondary" and win_set and self._rid_hash12(rid) in win_set:
            frozen_prim = 2
        elif ot != "Unresolved_Secondary" and nr in f_srcs and og in f_orgs:
            frozen_prim = 1
        else:
            frozen_prim = 0

        mod_rank = self.modality_priority.get(mod, 0)
        nm_ok = val_nm is not None and isinstance(val_nm, (int, float, np.floating)) and math.isfinite(float(val_nm)) and float(val_nm) > 0.0
        dg_ok = dg is not None and isinstance(dg, (int, float, np.floating)) and math.isfinite(float(dg))
        quant_valid = 1 if (nm_ok or dg_ok) else 0
        met_rank = self.metric_priority.get(mt, 2)
        meth_rank = self.method_tier_fn(meth)

        return PrecedenceKey(
            prov_rank=prov_rank,
            frozen_prim=frozen_prim,
            mod_rank=mod_rank,
            quant_valid=quant_valid,
            metric_priority=met_rank,
            method_tier_val=meth_rank,
            record_id=rid,
        )

    def compare_records(
        self,
        a: Dict[str, Any],
        b: Dict[str, Any],
        frozen_srcs: Optional[Set[str]] = None,
        frozen_orgs: Optional[Set[str]] = None,
        frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
    ) -> int:
        """Return -1 if a outranks b, +1 if b outranks a, 0 if identical 7-tuple."""
        ka = self.key_for_record(a, frozen_srcs, frozen_orgs, frozen_winner_rid_hashes).sort_tuple()
        kb = self.key_for_record(b, frozen_srcs, frozen_orgs, frozen_winner_rid_hashes).sort_tuple()
        return -1 if ka < kb else (1 if ka > kb else 0)

    def attach_and_sort(
        self,
        df: pd.DataFrame,
        group_col: str = "_pair_digest",
        frozen_srcs: Optional[Set[str]] = None,
        frozen_orgs: Optional[Set[str]] = None,
        frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
    ) -> pd.DataFrame:
        """
        Compute the 7-tuple rank columns vectorized and stably sort via `mergesort`
        so the winning representative is at index `start` of each `group_col` run.
        """
        if df.empty:
            return df.copy()

        n = len(df)
        orig_types = df["original_source_type"].fillna("").astype(str).tolist()
        nrefs = df["normalized_ref_id"].fillna("").astype(str).tolist()
        orgs = df["experiment_origin_lab_or_company"].fillna("").astype(str).tolist()
        rids = df["record_id"].fillna("").astype(str).tolist()
        mods = df["modality"].fillna("").astype(str).tolist()
        metrics = df["affinity_metric_type"].fillna("").astype(str).tolist()
        methods = df["experimental_method"].fillna("").astype(str).tolist()
        vals_nm = df["affinity_value_nM"].to_numpy(dtype=np.float64)
        dgs = df["delta_g_kcal_mol"].to_numpy(dtype=np.float64)

        b2b = hashlib.blake2b
        win_set = frozen_winner_rid_hashes or set()
        f_srcs = frozen_srcs or set()
        f_orgs = frozen_orgs or set()
        mod_map = self.modality_priority
        met_map = self.metric_priority
        tier_fn = self.method_tier_fn

        prov_rank = np.fromiter((0 if ot == "Unresolved_Secondary" else 1 for ot in orig_types), dtype=np.int8, count=n)
        if win_set or (f_srcs and f_orgs):
            frozen_prim = np.fromiter(
                (
                    2
                    if (ot != "Unresolved_Secondary" and win_set and b2b(rd.encode("utf-8"), digest_size=12).digest() in win_set)
                    else (1 if (ot != "Unresolved_Secondary" and nr in f_srcs and og in f_orgs) else 0)
                    for ot, nr, og, rd in zip(orig_types, nrefs, orgs, rids)
                ),
                dtype=np.int8,
                count=n,
            )
        else:
            frozen_prim = np.zeros(n, dtype=np.int8)

        mod_rank = np.fromiter((mod_map.get(m, 0) for m in mods), dtype=np.int8, count=n)
        met_rank = np.fromiter((met_map.get(mt, 2) for mt in metrics), dtype=np.int8, count=n)
        meth_rank = np.fromiter((tier_fn(m) for m in methods), dtype=np.int8, count=n)
        quant_valid = np.where((np.isfinite(vals_nm) & (vals_nm > 0.0)) | np.isfinite(dgs), 1, 0).astype(np.int8)

        work = df.copy()
        work["_prov_rank"] = prov_rank
        work["_frozen_prim"] = frozen_prim
        work["_mod_rank"] = mod_rank
        work["_quant_valid"] = quant_valid
        work["_met_rank"] = met_rank
        work["_meth_rank"] = meth_rank

        sort_cols = [
            group_col,
            "_prov_rank",
            "_frozen_prim",
            "_mod_rank",
            "_quant_valid",
            "_met_rank",
            "_meth_rank",
            "record_id",
        ]
        asc = [True, False, False, False, False, False, False, True]
        return work.sort_values(by=sort_cols, ascending=asc, kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pluggable Domain-Physics Constraint Registry (Sigma_phys)
# ---------------------------------------------------------------------------
@dataclass
class ConstraintResult:
    """Outcome of evaluating one domain-physics invariant in Sigma_phys."""

    constraint_name: str
    domain: str
    severity: str  # "error" or "warning"
    passed: bool
    violation_count: int
    violation_mask: np.ndarray  # bool array of length len(df); True = violated
    samples: List[Any] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PhysicsConstraint:
    """Domain-agnostic pluggable invariant rule registered in PhysicsConstraintRegistry."""

    name: str
    domain: str
    description: str
    check_fn: Callable[[pd.DataFrame], ConstraintResult]
    severity: str = "error"
    enabled: bool = True


@dataclass
class PhysicsAuditSummary:
    """Aggregated outcome across all active constraints in Sigma_phys."""

    total_rows: int
    passing_rows: int
    violated_rows: int
    passed: bool
    results: Dict[str, ConstraintResult]
    pass_mask: np.ndarray

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "passing_rows": self.passing_rows,
            "violated_rows": self.violated_rows,
            "passed": self.passed,
            "constraints": {
                k: {
                    "domain": v.domain,
                    "severity": v.severity,
                    "passed": v.passed,
                    "violation_count": v.violation_count,
                    "samples": v.samples[:5],
                    "details": v.details,
                }
                for k, v in self.results.items()
            },
        }


class PhysicsConstraintRegistry:
    """
    Generalizable, domain-agnostic registry for deterministic physical/domain invariants (Sigma_phys).

    Any scientific curation domain (e.g., biomolecular affinity, materials catalysis,
    clinical trials) can register declarative check functions without modifying any
    streaming, deduplication, or blinding operator.
    """

    def __init__(self) -> None:
        self._constraints: Dict[str, PhysicsConstraint] = {}

    def register(
        self,
        name: str,
        check_fn: Callable[[pd.DataFrame], ConstraintResult],
        domain: str = "generic",
        description: str = "",
        severity: str = "error",
        enabled: bool = True,
        overwrite: bool = True,
    ) -> None:
        if not overwrite and name in self._constraints:
            raise ValueError(f"Constraint already registered: {name}")
        self._constraints[name] = PhysicsConstraint(
            name=name,
            domain=domain,
            description=description,
            check_fn=check_fn,
            severity=severity,
            enabled=enabled,
        )

    def register_predicate(
        self,
        name: str,
        violation_mask_fn: Callable[[pd.DataFrame], np.ndarray],
        domain: str = "generic",
        description: str = "",
        severity: str = "error",
        sample_col: Optional[str] = None,
    ) -> None:
        """Convenience wrapper to register a simple boolean violation-mask predicate."""

        def _check(df: pd.DataFrame) -> ConstraintResult:
            mask = np.asarray(violation_mask_fn(df), dtype=bool)
            if len(mask) != len(df):
                raise ValueError(f"Constraint '{name}' mask len {len(mask)} != df len {len(df)}")
            v_cnt = int(mask.sum())
            samples: List[Any] = []
            if v_cnt > 0 and sample_col and sample_col in df.columns:
                samples = df.loc[mask, sample_col].head(5).tolist()
            return ConstraintResult(
                constraint_name=name,
                domain=domain,
                severity=severity,
                passed=(v_cnt == 0),
                violation_count=v_cnt,
                violation_mask=mask,
                samples=samples,
            )

        self.register(name=name, check_fn=_check, domain=domain, description=description, severity=severity)

    def unregister(self, name: str) -> bool:
        return self._constraints.pop(name, None) is not None

    def set_enabled(self, name: str, enabled: bool) -> None:
        if name not in self._constraints:
            raise KeyError(f"Unknown constraint: {name}")
        self._constraints[name].enabled = enabled

    def list_constraints(self, domain: Optional[str] = None, only_enabled: bool = False) -> List[PhysicsConstraint]:
        out = list(self._constraints.values())
        if domain is not None:
            out = [c for c in out if c.domain == domain]
        if only_enabled:
            out = [c for c in out if c.enabled]
        return out

    def evaluate(
        self,
        df: pd.DataFrame,
        domains: Optional[Sequence[str]] = None,
        names: Optional[Sequence[str]] = None,
    ) -> PhysicsAuditSummary:
        n = len(df)
        pass_mask = np.ones(n, dtype=bool)
        results: Dict[str, ConstraintResult] = {}
        all_errors_passed = True

        domain_set = set(domains) if domains is not None else None
        name_set = set(names) if names is not None else None

        for cname, c in self._constraints.items():
            if not c.enabled:
                continue
            if domain_set is not None and c.domain not in domain_set:
                continue
            if name_set is not None and cname not in name_set:
                continue
            res = c.check_fn(df)
            results[cname] = res
            if c.severity == "error":
                if not res.passed:
                    all_errors_passed = False
                if len(res.violation_mask) == n:
                    pass_mask &= ~res.violation_mask

        passing = int(pass_mask.sum())
        return PhysicsAuditSummary(
            total_rows=n,
            passing_rows=passing,
            violated_rows=n - passing,
            passed=all_errors_passed,
            results=results,
            pass_mask=pass_mask,
        )


# ---------------------------------------------------------------------------
# Zero-Leakage Blinding Policy (Exact 9 Stripped Fields + Frozen Code Rules)
# ---------------------------------------------------------------------------
CLEARED_METADATA_COLUMNS: Tuple[str, ...] = (
    "target_pdb_id",
    "target_uniprot_id",
    "platform_or_assay",
    "assay_conditions_or_replicate",
    "original_title_or_patent_title",
    "open_access_source_url",
    "source_citation",
    "source_location",
    "aggregator_source",
)


@dataclass(frozen=True)
class FrozenCodeSpec:
    prefix: str
    width: int
    unresolved_code: Optional[str] = None

    @property
    def regex(self) -> re.Pattern:
        return re.compile(rf"^{re.escape(self.prefix)}\d{{{self.width}}}$")

    def format_code(self, num: int) -> str:
        return f"{self.prefix}{num:0{self.width}d}"

    def parse_int(self, code: str) -> int:
        s = str(code or "").strip()
        if s.startswith(self.prefix):
            tail = s[len(self.prefix):]
            if tail.isdigit():
                return int(tail)
        return 0


@dataclass(frozen=True)
class BlindingPolicy:
    """
    Declarative zero-leakage entity blinding policy.

    Enforces:
      - Exact 9 metadata/provenance columns wiped to empty string `""`.
      - Bijective opaque code substitution across targets (`TGT_XXXXXX`),
        sources (`SRC_XXXXXX`, `SRC_000000` unresolved), origin labs/companies
        (`ORG_XXXXXX`, `ORG_000000` unresolved), datasets (`DS_XXX`), and
        blinded pair records (`OB2P_XXXXXXXX`).
      - Scrubbing of `.pdb` filename leakage inside `cdr_or_core_motif`.
    """

    cleared_columns: Tuple[str, ...] = CLEARED_METADATA_COLUMNS
    target_spec: FrozenCodeSpec = FrozenCodeSpec("TGT_", 6)
    source_spec: FrozenCodeSpec = FrozenCodeSpec("SRC_", 6, unresolved_code="SRC_000000")
    origin_spec: FrozenCodeSpec = FrozenCodeSpec("ORG_", 6, unresolved_code="ORG_000000")
    dataset_spec: FrozenCodeSpec = FrozenCodeSpec("DS_", 3, unresolved_code="DS_000")
    record_spec: FrozenCodeSpec = FrozenCodeSpec("OB2P_", 8)
    motif_scrub_regex: str = r"\.pdb"
    unresolved_keys: Tuple[str, ...] = ("", "Unresolved_Secondary")

    def apply(
        self,
        df: pd.DataFrame,
        ds_to_code: Dict[str, str],
        start_idx: int = 0,
    ) -> pd.DataFrame:
        """Apply zero-leakage blinding to a 44-column pair-unique full DataFrame."""
        b = df.copy()
        n = len(b)
        b["record_id"] = [self.record_spec.format_code(start_idx + i) for i in range(n)]
        b["dataset_id"] = b["dataset_id"].map(ds_to_code).fillna(self.dataset_spec.unresolved_code or "DS_000")
        b["target_id"] = b["target_code"]
        b["target_name"] = b["target_code"]
        b["normalized_ref_id"] = b["source_code"]
        b["original_reference_id"] = b["source_code"]
        b["doi_or_pmid"] = b["source_code"]
        b["experiment_origin_lab_or_company"] = b["origin_lab_code"]

        for col in self.cleared_columns:
            b[col] = ""

        if "cdr_or_core_motif" in b.columns and n > 0:
            pdb_mask = b["cdr_or_core_motif"].fillna("").astype(str).str.contains(
                self.motif_scrub_regex, case=False, regex=True, na=False
            )
            if pdb_mask.any():
                b.loc[pdb_mask, "cdr_or_core_motif"] = ""
        return b

    def audit_zero_leakage(self, df: pd.DataFrame) -> Dict[str, int]:
        """Return exact per-rule violation counts on a blinded DataFrame (all 0 == zero leakage)."""
        counts: Dict[str, int] = {
            "bad_target_code": int((~df["target_code"].fillna("").astype(str).str.match(self.target_spec.regex)).sum()),
            "bad_source_code": int((~df["source_code"].fillna("").astype(str).str.match(self.source_spec.regex)).sum()),
            "bad_origin_code": int((~df["origin_lab_code"].fillna("").astype(str).str.match(self.origin_spec.regex)).sum()),
            "bad_dataset_code": int((~df["dataset_id"].fillna("").astype(str).str.match(self.dataset_spec.regex)).sum()),
            "bad_record_code": int((~df["record_id"].fillna("").astype(str).str.match(self.record_spec.regex)).sum()),
            "bad_target_id_or_name": int(
                ((df["target_id"] != df["target_code"]) | (df["target_name"] != df["target_code"])).sum()
            ),
            "bad_source_fields": int(
                (
                    (df["normalized_ref_id"] != df["source_code"])
                    | (df["original_reference_id"] != df["source_code"])
                    | (df["doi_or_pmid"] != df["source_code"])
                ).sum()
            ),
            "bad_origin_field": int((df["experiment_origin_lab_or_company"] != df["origin_lab_code"]).sum()),
            "leaked_cleared_columns": sum(int((df[c].fillna("").astype(str) != "").sum()) for c in self.cleared_columns),
            "pdb_in_motif": int(
                df["cdr_or_core_motif"]
                .fillna("")
                .astype(str)
                .str.contains(self.motif_scrub_regex, case=False, regex=True, na=False)
                .sum()
            ),
        }
        counts["total_leaks"] = sum(counts.values())
        return counts


DEFAULT_BLINDING_POLICY = BlindingPolicy()


# ---------------------------------------------------------------------------
# Telemetry & Shared Deterministic Helpers
# ---------------------------------------------------------------------------
def get_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    if psutil is not None:
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    return 0.0


@dataclass
class OperatorMetrics:
    """Structured systems benchmark telemetry emitted by every OmniBio operator."""

    operator: str
    elapsed_sec: float
    rows_in: int
    rows_out: int
    peak_rss_mb: float
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def throughput_rows_per_sec(self) -> float:
        return self.rows_in / self.elapsed_sec if self.elapsed_sec > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operator": self.operator,
            "elapsed_sec": round(self.elapsed_sec, 4),
            "rows_in": int(self.rows_in),
            "rows_out": int(self.rows_out),
            "throughput_rows_per_sec": round(self.throughput_rows_per_sec, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "extra": self.extra,
        }


def normalize_ref_id(raw_ref: Optional[str]) -> str:
    """Canonicalize reference IDs (`PMID:`, `DOI:`, `PATENT:`, `ARXIV:`, `ZENODO:`, `GEO:`, `PDB:`, `INHOUSE:`)."""
    if raw_ref is None:
        return ""
    s = str(raw_ref).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return ""
    if "|" in s:
        s = s.split("|")[0].strip()

    low = s.lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "https://dx.doi.org/", "doi:"):
        if low.startswith(prefix):
            return "DOI:" + s[len(prefix):].strip().lower()
    if s.startswith("10.") and "/" in s:
        return "DOI:" + s.lower()

    if low.startswith("pmid:"):
        num = re.sub(r"\D+", "", s[5:])
        return f"PMID:{num}" if num else ""
    if low.startswith("pmc") and s[3:].isdigit():
        return "PMCID:" + s.upper()
    if low.startswith("arxiv:"):
        return "ARXIV:" + s[6:].strip()
    if low.startswith("zenodo:"):
        return "ZENODO:" + s[7:].strip()
    if low.startswith("gse") and s[3:].isdigit():
        return "GEO:" + s.upper()
    if low.startswith("geo:"):
        return "GEO:" + s[4:].strip().upper()
    if low.startswith("pdb:"):
        return "PDB:" + s[4:].strip().upper()[:4]
    if low.startswith("patent:"):
        tok = re.sub(r"[^A-Za-z0-9]", "", s[7:]).upper()
        return f"PATENT:{tok}" if tok else ""
    if re.match(r"^(US|WO|EP|CN|JP|KR|AU|CA|GB|DE|FR)[-\s]?([A-Za-z0-9\-]+)$", s, re.IGNORECASE):
        tok = re.sub(r"[^A-Za-z0-9]", "", s).upper()
        return f"PATENT:{tok}" if tok else ""
    if low.startswith("inhouse:"):
        return "INHOUSE:" + s[8:].strip()
    if low.startswith("inhouse"):
        return "INHOUSE:" + s
    if re.fullmatch(r"\d{6,9}", s):
        return f"PMID:{s}"
    return s


def compute_binder_seq_alias(seq1: pd.Series, seq2: pd.Series) -> pd.Series:
    s1 = seq1.fillna("").astype(str)
    s2 = seq2.fillna("").astype(str)
    return pd.Series(np.where(s2 != "", s1 + ":" + s2, s1), index=seq1.index)


def deterministic_blake2b_split(record_id: str) -> str:
    """Deterministic 80/10/10 BLAKE2b hash split (`train` / `val` / `test`)."""
    h = int.from_bytes(hashlib.blake2b(str(record_id).encode("utf-8"), digest_size=4).digest(), "little") / 2**32
    return "train" if h < 0.8 else ("val" if h < 0.9 else "test")


def compute_target_key(target_sequence: str, target_id: str) -> str:
    return target_sequence if target_sequence else f"TID:{target_id}"


def compute_pair_digest(
    target_key: str,
    fmt: str,
    binder1: str,
    binder2: str,
    ccd: str,
) -> bytes:
    """128-bit BLAKE2b canonical pair key digest."""
    pair_str = f"{target_key}\x1f{fmt}\x1f{binder1}\x1f{binder2}\x1f{ccd}"
    return hashlib.blake2b(pair_str.encode("utf-8"), digest_size=16).digest()


def is_informative_target_name(name: str, tid: str = "") -> bool:
    s = name.strip()
    low = s.lower()
    if not s or low in GENERIC_TARGET_NAMES:
        return False
    if tid and s == tid:
        return False
    if re.fullmatch(r"(?:CHEMBL\d+|PUBCHEM_CID_\d+|SEQHASH_[0-9A-F]+|UNIPROT:[A-Z0-9]+|\d+)", s, re.I):
        return False
    return True


def choose_primary_target_name(
    names_counter: Counter,
    ids_set: Set[str],
    uniprots_set: Set[str],
    tkey: str,
) -> str:
    if names_counter:
        informative = [(cnt, nm) for nm, cnt in names_counter.items() if is_informative_target_name(nm)]
        if informative:
            informative.sort(key=lambda x: (-x[0], -len(x[1]), x[1]))
            return informative[0][1]
        non_empty = [(cnt, nm) for nm, cnt in names_counter.items() if nm.strip()]
        if non_empty:
            non_empty.sort(key=lambda x: (-x[0], x[1]))
            return non_empty[0][1]
    if uniprots_set:
        return sorted(uniprots_set)[0]
    if ids_set:
        return sorted(ids_set)[0]
    return tkey[:60]


def enforce_unified_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce columns, defaults, canonical normalized_ref_id, aliases, and exact dtypes for UNIFIED_ARROW_SCHEMA."""
    out = df.copy()

    string_cols = [f.name for f in UNIFIED_ARROW_SCHEMA if pa.types.is_string(f.type)]
    float_cols = [f.name for f in UNIFIED_ARROW_SCHEMA if pa.types.is_floating(f.type)]

    for col in string_cols:
        if col not in out.columns:
            out[col] = ""
        else:
            out[col] = out[col].fillna("").astype(str)

    for col in float_cols:
        if col not in out.columns:
            out[col] = np.nan
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)

    if "binding_label" not in out.columns:
        out["binding_label"] = np.int32(-1)
    else:
        out["binding_label"] = pd.to_numeric(out["binding_label"], errors="coerce").fillna(-1).astype(np.int32)

    if "is_nonspecific" not in out.columns:
        out["is_nonspecific"] = False
    else:
        out["is_nonspecific"] = out["is_nonspecific"].fillna(False).astype(bool)

    empty_nref = out["normalized_ref_id"] == ""
    if empty_nref.any():
        uniq_refs = out.loc[empty_nref, "original_reference_id"].unique()
        ref_map = {r: normalize_ref_id(r) for r in uniq_refs}
        out.loc[empty_nref, "normalized_ref_id"] = out.loc[empty_nref, "original_reference_id"].map(ref_map)

    empty_seq_alias = out["seq_or_smiles"] == ""
    if empty_seq_alias.any():
        out.loc[empty_seq_alias, "seq_or_smiles"] = compute_binder_seq_alias(
            out.loc[empty_seq_alias, "binder_seq_or_smiles"],
            out.loc[empty_seq_alias, "binder_chain2_seq"],
        )

    empty_ref_alias = out["doi_or_pmid"] == ""
    if empty_ref_alias.any():
        out.loc[empty_ref_alias, "doi_or_pmid"] = out.loc[empty_ref_alias, "original_reference_id"]

    empty_split = ~out["split"].isin(ALLOWED_SPLITS)
    if empty_split.any():
        out.loc[empty_split, "split"] = [
            deterministic_blake2b_split(r) for r in out.loc[empty_split, "record_id"].tolist()
        ]

    return out[UNIFIED_COLUMNS]
