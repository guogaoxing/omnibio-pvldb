#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 3B: Progressive Side-Channel Coarsening Privacy-Utility Pareto Study
on OmniBio Live Pair-Unique Parquets (PVLDB 2027).

STRICT READ-ONLY over:
  - BioModal_EvoBridge_Benchmark_Package/
  - Complete_Antigen_Antibody_Peptide_Datasets/
  - Metaffity_KDD2026_Paper/
  - OmniBio_PVLDB2027_Paper/results/exp3_provenance_and_blinding_audit.json

Writes ONLY:
  - OmniBio_PVLDB2027_Paper/results/exp3b_sidechannel_coarsening.json

Evaluates a progressive Privacy-Utility Pareto ladder on the EXACT same
deterministic 200,000-row modality-stratified sample as Exp 3 (3 seeds,
1,000-bootstrap 95% CIs):
  - L0 : Unblinded Full (raw metadata + raw experimental physics)
  - L1 : Standard OmniBio Blinding (9 metadata cols wiped, raw assay/physics retained)
  - L2a: Assay-Class Coarsening (81 experimental_method -> 4 canonical assay classes;
         18 affinity_metric_type -> 4 canonical metric families; coarsened merged
         method summary; platform-leaky binder_format/ligand_type sub-tags scrubbed)
  - L2b: Assay-Class + Quantized-Physics Coarsening (L2a + coarse temperature bucket
         {ambient, physiological, other} + merged_methods_summary removed + single-lab
         uncalibrated HTS numeric side-channels scrubbed + 0.5-log quantized pAffinity)
         (evaluated both WITH modality retained and WITHOUT modality to separate the
          corpus-level modality dominance prior from assay-physics leakage)
  - L3 : Wiped-Metadata-Only Lower Bound (0.0000 nats MI, exact majority accuracy)

Measures BOTH sides of the Pareto frontier:
  1. Adversarial Re-Identification Risk (HistGradientBoostingClassifier + Mutual
     Information, 3 seeds [2027, 2028, 2029], 1,000-bootstrap 95% CIs) on:
       (a) Full 200,000-row stratified sample (Top-50 Origin Labs, Top-50 Antigen
           Targets, Patent vs. Primary Literature) + Modality-Only Bayes Floor +
           exact seed-2027 parity verification against Exp 3;
       (b) Quantitative pAffinity Cohort (N=67,724 non-null pAffinity rows where
           downstream affinity regression operates);
       (c) Within-Modality Top-20 Origin Labs (Small Molecule, Antibody, Peptide)
           holding modality constant to isolate pure assay/physics side-channels.
  2. Downstream ML Utility Preservation (strictly TGT_-disjoint unseen-target
     evaluation across Small Molecule, Peptide, and Antibody using
     HistGradientBoostingRegressor, 3 seeds [42, 1042, 2042], 1,000-bootstrap
     95% CIs, and paired Wilcoxon signed-rank tests) comparing L1 vs L2a vs L2b
     vs L3 (sequence/molecule-only), alongside exact ARI=NMI=1.0000 cluster-split
     preservation across all tiers.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OrdinalEncoder

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=stats.ConstantInputWarning)

# ---------------------------------------------------------------------------
# Paths & Constants (STRICT READ-ONLY on inputs; writes ONLY OUT_JSON)
# ---------------------------------------------------------------------------
PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parent
PKG = Path(os.environ.get("OMNIBIO_PKG_DIR", str(ROOT / "BioModal_EvoBridge_Benchmark_Package")))
MB_DIR = Path(os.environ.get("OMNIBIO_DATA_DIR", str(PKG / "data" / "multimillion_benchmark")))
FULL_PQ = MB_DIR / "omnibio_v2_pair_unique_full.parquet"
BLIND_PQ = MB_DIR / "omnibio_v2_pair_unique_antigen_blinded.parquet"

RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EXP3_JSON = RESULTS_DIR / "exp3_provenance_and_blinding_audit.json"
OUT_JSON = RESULTS_DIR / "exp3b_sidechannel_coarsening.json"

SAMPLE_N = 200_000
SAMPLE_SEED = 2027
ADV_SEEDS = [2027, 2028, 2029]
ML_SEEDS = [42, 1042, 2042]
N_BOOT = 1000

CLEARED_COLS = [
    "target_pdb_id",
    "target_uniprot_id",
    "platform_or_assay",
    "assay_conditions_or_replicate",
    "original_title_or_patent_title",
    "open_access_source_url",
    "source_citation",
    "source_location",
    "aggregator_source",
]

EXP_CAT_RAW = [
    "modality",
    "binder_format",
    "ligand_or_binder_type",
    "experimental_method",
    "measurement_scope",
    "affinity_metric_type",
    "binder_representation_format",
    "merged_methods_summary",
]

EXP_NUM_RAW = [
    "affinity_value_nM",
    "pAffinity",
    "delta_g_kcal_mol",
    "enrichment_score",
    "assay_temperature_C",
    "binding_label",
    "is_nonspecific",
    "n_merged_measurements",
]

UNBL_TXT_BY_TASK = {
    "top50_antigen_targets": [
        "platform_or_assay", "assay_conditions_or_replicate", "target_pdb_id", "target_uniprot_id",
        "original_title_or_patent_title", "open_access_source_url", "source_citation",
        "source_location", "aggregator_source", "dataset_id", "experiment_origin_lab_or_company",
        "normalized_ref_id",
    ],
    "top50_origin_labs": [
        "platform_or_assay", "assay_conditions_or_replicate", "target_pdb_id", "target_uniprot_id",
        "target_name", "original_title_or_patent_title", "open_access_source_url", "source_citation",
        "source_location", "aggregator_source", "dataset_id", "normalized_ref_id",
    ],
    "patent_vs_literature": [
        "platform_or_assay", "assay_conditions_or_replicate", "original_title_or_patent_title",
        "open_access_source_url", "source_citation", "source_location", "aggregator_source",
        "dataset_id", "normalized_ref_id", "original_reference_id", "doi_or_pmid",
        "experiment_origin_lab_or_company",
    ],
}

CANONICAL_METHOD_CLASSES = [
    "Biophysical_Direct",
    "Biochemical_Assay",
    "Cell_Functional",
    "Display_Selection",
]

CANONICAL_METRIC_CLASSES = [
    "Equilibrium_Kd_Ki",
    "Potency_IC50_EC50",
    "Selection_Enrichment",
    "Stability_dG",
]

CANONICAL_TEMP_BUCKETS = ["ambient", "physiological", "other"]


# ---------------------------------------------------------------------------
# Deterministic Side-Channel Coarsening Operators (L2a / L2b)
# ---------------------------------------------------------------------------
def coarsen_experimental_method(method: Any) -> str:
    """
    Deterministically map 40+ (81 observed) fine-grained experimental_method strings
    into 4 canonical coarse assay classes:
      {Biophysical_Direct, Biochemical_Assay, Cell_Functional, Display_Selection}.
    """
    s = str(method or "").strip().lower()
    if any(
        k in s
        for k in (
            "del",
            "phage",
            "yeast",
            "pbm",
            "cdna_display",
            "selex",
            "alphaseq",
            "tite-seq",
            "ribosome",
            "sortcery",
            "magma",
            "mrna_display",
            "facs_display",
            "facs_equilibrium",
        )
    ):
        return "Display_Selection"
    if any(
        k in s
        for k in (
            "cell_assay",
            "functional",
            "neutralization",
            "nanobret",
            "flow_cytometry",
        )
    ):
        return "Cell_Functional"
    if any(
        k in s
        for k in (
            "spr",
            "itc",
            "bli",
            "nmr",
            "mst",
            "kinexa",
            "x-ray",
            "thermal_shift",
            "mass photometry",
            "auc",
            "stopped-flow",
            "gci",
            "fluorescence_titration",
            "fluorescence titration",
            "biophysical",
            "capillary_electrophoresis",
            "sffl",
            "sfpf",
        )
    ):
        return "Biophysical_Direct"
    return "Biochemical_Assay"


def coarsen_metric_type(metric: Any) -> str:
    """
    Deterministically collapse rare/lab-unique affinity_metric_type tags (18 observed)
    into 4 canonical metric families:
      {Equilibrium_Kd_Ki, Potency_IC50_EC50, Selection_Enrichment, Stability_dG}.
    """
    s = str(metric or "").strip().lower()
    if any(k in s for k in ("deltag", "unfolding")):
        return "Stability_dG"
    if any(k in s for k in ("kd", "ki")):
        return "Equilibrium_Kd_Ki"
    if any(k in s for k in ("ic50", "ec50", "dose_response")):
        return "Potency_IC50_EC50"
    return "Selection_Enrichment"


def coarsen_temperature_c(temp: Any) -> str:
    """
    Deterministically quantize assay_temperature_C into 3 coarse physical buckets:
      - ambient       : [18.0, 28.0] C (room/standard 20-25 C, incl. 298 K = 24.85 C)
      - physiological : [34.0, 39.0] C (mammalian 37 C, incl. 310 K = 36.85 C)
      - other         : missing/NaN, cold (<18 C), or elevated (>39 C)
    """
    try:
        v = float(temp)
        if not np.isfinite(v):
            return "other"
        if 18.0 <= v <= 28.0:
            return "ambient"
        if 34.0 <= v <= 39.0:
            return "physiological"
        return "other"
    except Exception:
        return "other"


def coarsen_merged_methods_summary(summary: Any) -> str:
    """Coarsen each semicolon-delimited token in merged_methods_summary to canonical 4-class set."""
    s = str(summary or "").strip()
    if not s:
        return "Biochemical_Assay"
    classes = sorted({coarsen_experimental_method(tok) for tok in s.split(";") if tok.strip()})
    return "; ".join(classes) if classes else "Biochemical_Assay"


def attach_coarsened_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with deterministic L2a/L2b coarsened columns attached."""
    out = df.copy()
    out["experimental_method_coarse"] = out["experimental_method"].map(coarsen_experimental_method)
    out["affinity_metric_coarse"] = out["affinity_metric_type"].map(coarsen_metric_type)
    out["temp_bucket"] = out["assay_temperature_C"].map(coarsen_temperature_c)
    out["merged_methods_coarse"] = out["merged_methods_summary"].map(coarsen_merged_methods_summary)
    paff_num = pd.to_numeric(out["pAffinity"], errors="coerce")
    out["pAffinity_q05"] = np.round(paff_num * 2.0) / 2.0
    return out


# ---------------------------------------------------------------------------
# Fast Exact Contingency-Matrix Metrics & 1,000-Bootstrap Engine
# ---------------------------------------------------------------------------
def _contingency_metrics(M: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute exact (accuracy, macro_f1, arithmetic_nmi) directly from a CxC contingency matrix.
    Mathematically identical (to <1e-11) to sklearn accuracy_score, f1_score(average='macro',
    zero_division=0), and normalized_mutual_info_score(average_method='arithmetic').
    """
    n = float(M.sum())
    if n <= 0.0:
        return 0.0, 0.0, 0.0
    diag = np.diag(M).astype(np.float64)
    row_sum = M.sum(axis=1).astype(np.float64)
    col_sum = M.sum(axis=0).astype(np.float64)

    acc = float(diag.sum() / n)

    denom = row_sum + col_sum
    present = denom > 0.0
    if np.any(present):
        f1 = float(np.mean((2.0 * diag[present]) / denom[present]))
    else:
        f1 = 0.0

    # Arithmetic NMI: 2 * I(Y; P) / (H(Y) + H(P))
    pi = row_sum[row_sum > 0.0] / n
    pj = col_sum[col_sum > 0.0] / n
    hy = float(-np.sum(pi * np.log(pi)))
    hp = float(-np.sum(pj * np.log(pj)))
    if hy + hp <= 1e-15:
        nmi = 1.0 if (hy <= 1e-15 and hp <= 1e-15) else 0.0
    else:
        nz = M > 0
        nz_i, nz_j = np.nonzero(nz)
        pij = M[nz_i, nz_j].astype(np.float64) / n
        mi = float(np.sum(pij * np.log((pij * n * n) / (row_sum[nz_i] * col_sum[nz_j]))))
        nmi = float(max(0.0, min(1.0, (2.0 * mi) / (hy + hp))))
    return acc, f1, nmi


_FAST_METRIC_VERIFIED = False


def bootstrap_classification_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    seed: int = 2027,
    n_boot: int = N_BOOT,
) -> Dict[str, Any]:
    """Compute point estimates and fast exact 1,000-bootstrap 95% CIs via CxC contingency matrices."""
    global _FAST_METRIC_VERIFIED
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = len(yt)
    c = int(max(n_classes, int(yt.max()) + 1, int(yp.max()) + 1))

    M0 = np.bincount(yt * c + yp, minlength=c * c).reshape(c, c)
    acc0, f10, nmi0 = _contingency_metrics(M0)

    if not _FAST_METRIC_VERIFIED:
        sk_acc = float(accuracy_score(yt, yp))
        sk_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        sk_nmi = float(normalized_mutual_info_score(yt, yp))
        assert abs(acc0 - sk_acc) < 1e-10, f"Acc mismatch: {acc0} vs {sk_acc}"
        assert abs(f10 - sk_f1) < 1e-10, f"F1 mismatch: {f10} vs {sk_f1}"
        assert abs(nmi0 - sk_nmi) < 1e-10, f"NMI mismatch: {nmi0} vs {sk_nmi}"
        _FAST_METRIC_VERIFIED = True

    # Multinomial bootstrap over the cell counts of M0 is mathematically IDENTICAL
    # to resampling (y_true[i], y_pred[i]) with replacement n times, and 500x faster!
    rng = np.random.default_rng(seed)
    flat_counts = M0.ravel()
    nz_cells = np.flatnonzero(flat_counts > 0)
    probs = flat_counts[nz_cells].astype(np.float64) / float(n)

    b_acc = np.empty(n_boot, dtype=np.float64)
    b_f1 = np.empty(n_boot, dtype=np.float64)
    b_nmi = np.empty(n_boot, dtype=np.float64)

    draws = rng.multinomial(n, probs, size=n_boot)
    M_buf = np.zeros(c * c, dtype=np.int64)
    for b in range(n_boot):
        M_buf[:] = 0
        M_buf[nz_cells] = draws[b]
        a, f, nm = _contingency_metrics(M_buf.reshape(c, c))
        b_acc[b] = a
        b_f1[b] = f
        b_nmi[b] = nm

    return {
        "accuracy": {
            "point": round(acc0, 6),
            "ci95_lo": round(float(np.percentile(b_acc, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(b_acc, 97.5)), 6),
        },
        "macro_f1": {
            "point": round(f10, 6),
            "ci95_lo": round(float(np.percentile(b_f1, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(b_f1, 97.5)), 6),
        },
        "nmi": {
            "point": round(nmi0, 6),
            "ci95_lo": round(float(np.percentile(b_nmi, 2.5)), 6),
            "ci95_hi": round(float(np.percentile(b_nmi, 97.5)), 6),
        },
    }


# ---------------------------------------------------------------------------
# Single-Pass Deterministic Loader (Exact Exp 3 200K Sample + Downstream ML Pools)
# ---------------------------------------------------------------------------
def _stable_hash_int(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", errors="ignore"), digest_size=8).digest(), "little")


def load_aligned_200k_and_ml_pools() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    1. Reconstruct the EXACT 200,000-row modality-stratified indices from Exp 3
       (seed=2027 over omnibio_v2_pair_unique_full.parquet).
    2. Stream BOTH pair_unique_full and pair_unique_antigen_blinded in a single pass
       to extract:
         - df_full_200k, df_blind_200k (exact Exp 3 200K aligned sample)
         - quantitative TGT_-coded pools for Small Molecule, Peptide, and Antibody
           from pair_unique_antigen_blinded for Part 3 downstream ML utility.
    """
    t0 = time.time()
    pf_full = pq.ParquetFile(str(FULL_PQ))
    pf_blind = pq.ParquetFile(str(BLIND_PQ))
    n_total = int(pf_full.metadata.num_rows)
    assert n_total == int(pf_blind.metadata.num_rows), "Full/blinded row count mismatch!"

    # Exact Exp 3 stratified 200K row-index generation (seed=2027)
    mod_arr = pq.read_table(str(FULL_PQ), columns=["modality"]).column(0).to_pandas().values
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen_indices_list: List[np.ndarray] = []
    mod_vals, mod_counts = np.unique(mod_arr, return_counts=True)
    allocated = 0
    for i, (m, c) in enumerate(zip(mod_vals, mod_counts)):
        idxs = np.flatnonzero(mod_arr == m)
        if i == len(mod_vals) - 1:
            k = SAMPLE_N - allocated
        else:
            k = max(500, int(round(SAMPLE_N * (c / n_total))))
            k = min(k, len(idxs))
        chosen = rng.choice(idxs, size=k, replace=False)
        chosen_indices_list.append(chosen)
        allocated += len(chosen)
    chosen_indices = np.sort(np.concatenate(chosen_indices_list))
    if len(chosen_indices) > SAMPLE_N:
        chosen_indices = chosen_indices[:SAMPLE_N]
    del mod_arr
    gc.collect()

    # Pre-select deterministic 800 Small Molecule targets with >=5 quantitative rows
    sm_tgt_counts: Counter = Counter()
    for b in pf_blind.iter_batches(
        batch_size=500_000, columns=["modality", "pAffinity", "target_sequence", "target_code"]
    ):
        df = b.to_pandas()
        m = (
            (df["modality"] == "Small Molecule")
            & df["pAffinity"].notna()
            & np.isfinite(df["pAffinity"])
            & df["target_sequence"].notna()
            & (df["target_sequence"].str.len() >= 10)
        )
        if m.any():
            for tc, cnt in df.loc[m, "target_code"].value_counts().items():
                sm_tgt_counts[str(tc)] += int(cnt)
    sm_cand = [tc for tc, cnt in sm_tgt_counts.items() if cnt >= 5]
    sm_cand.sort(key=lambda x: _stable_hash_int(f"exp3b:Small Molecule:{x}"))
    sm_selected_tgts = set(sm_cand[:800])

    # Single synchronized streaming pass for 200K sample + ML pools
    full_cols = [
        "record_id", "dataset_id", "modality", "binder_format", "ligand_or_binder_type",
        "platform_or_assay", "experimental_method", "measurement_scope", "affinity_metric_type",
        "affinity_value_nM", "pAffinity", "delta_g_kcal_mol", "enrichment_score",
        "assay_temperature_C", "assay_conditions_or_replicate", "binder_representation_format",
        "cdr_or_core_motif", "target_id", "target_name", "target_pdb_id", "target_uniprot_id",
        "original_source_type", "original_reference_id", "normalized_ref_id",
        "experiment_origin_lab_or_company", "original_title_or_patent_title",
        "open_access_source_url", "source_citation", "source_location", "aggregator_source",
        "binding_label", "is_nonspecific", "split", "doi_or_pmid",
        "target_code", "source_code", "origin_lab_code",
        "n_merged_measurements", "merged_methods_summary",
    ]
    blind_cols = full_cols + ["binder_seq_or_smiles", "binder_chain2_seq", "target_sequence"]

    full_chunks: List[pd.DataFrame] = []
    blind_chunks: List[pd.DataFrame] = []

    ml_caps = {"Small Molecule": 30, "Peptide": 25, "Antibody": 30}
    ml_taken: Dict[str, Counter] = {m: Counter() for m in ml_caps}
    ml_chunks: Dict[str, List[pd.DataFrame]] = {m: [] for m in ml_caps}
    ml_keep_cols = [
        "modality", "binder_seq_or_smiles", "binder_chain2_seq", "binder_representation_format",
        "target_code", "target_sequence", "pAffinity",
        "binder_format", "ligand_or_binder_type", "experimental_method", "measurement_scope",
        "affinity_metric_type", "merged_methods_summary", "assay_temperature_C", "n_merged_measurements",
    ]

    row_offset = 0
    cursor = 0
    n_chosen = len(chosen_indices)
    batch_size = 350_000

    it_f = pf_full.iter_batches(batch_size=batch_size, columns=full_cols)
    it_b = pf_blind.iter_batches(batch_size=batch_size, columns=blind_cols)

    for bf, bb in zip(it_f, it_b):
        df_f = bf.to_pandas()
        df_b = bb.to_pandas()
        blen = len(df_f)
        end_offset = row_offset + blen

        # Extract 200K aligned rows
        local_idxs = []
        while cursor < n_chosen and chosen_indices[cursor] < end_offset:
            local_idxs.append(int(chosen_indices[cursor] - row_offset))
            cursor += 1
        if local_idxs:
            full_chunks.append(df_f.iloc[local_idxs].copy())
            blind_chunks.append(df_b.iloc[local_idxs][full_cols].copy())

        # Extract quantitative ML pools from blinded parquet
        q_base = (
            df_b["pAffinity"].notna()
            & np.isfinite(df_b["pAffinity"])
            & df_b["target_sequence"].notna()
            & (df_b["target_sequence"].str.len() >= 10)
        )
        if q_base.any():
            sub_q = df_b.loc[q_base, ml_keep_cols]
            for mod, cap in ml_caps.items():
                sub_m = sub_q[sub_q["modality"] == mod]
                if len(sub_m) == 0:
                    continue
                if mod == "Small Molecule":
                    sub_m = sub_m[sub_m["target_code"].isin(sm_selected_tgts)]
                    if len(sub_m) == 0:
                        continue
                taken = ml_taken[mod]
                keep_pos = []
                for pos, tc in enumerate(sub_m["target_code"].tolist()):
                    if taken[tc] < cap:
                        taken[tc] += 1
                        keep_pos.append(pos)
                if keep_pos:
                    ml_chunks[mod].append(sub_m.iloc[keep_pos].copy())

        row_offset = end_offset

    df_full_200k = pd.concat(full_chunks, ignore_index=True)
    df_blind_200k = pd.concat(blind_chunks, ignore_index=True)
    assert len(df_full_200k) == SAMPLE_N and len(df_blind_200k) == SAMPLE_N

    ml_pools: Dict[str, pd.DataFrame] = {}
    for mod in ("Small Molecule", "Peptide", "Antibody"):
        pool = pd.concat(ml_chunks[mod], ignore_index=True)
        pool["binder_chain2_seq"] = pool["binder_chain2_seq"].fillna("").astype(str)
        pool["binder_representation_format"] = pool["binder_representation_format"].fillna("").astype(str)
        pool["pAffinity"] = pool["pAffinity"].astype(np.float64)
        ml_pools[mod] = attach_coarsened_columns(pool)

    print(
        f"  Loaded aligned 200K sample + ML pools (SM={len(ml_pools['Small Molecule']):,}, "
        f"Pep={len(ml_pools['Peptide']):,}, Ab={len(ml_pools['Antibody']):,}) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return df_full_200k, df_blind_200k, ml_pools


# ---------------------------------------------------------------------------
# Feature Matrix Builder & Multi-Seed Adversary Evaluation Engine
# ---------------------------------------------------------------------------
def build_adversary_features(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    text_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    svd_dim: int = 32,
    seed: int = 2027,
    precomputed_hv: Any = None,
    tr_idx: np.ndarray | None = None,
    te_idx: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Leak-free train/test feature matrix matching Exp 3 conventions."""
    tr_parts = []
    te_parts = []
    feat_names = []

    if text_cols:
        if precomputed_hv is not None and tr_idx is not None and te_idx is not None:
            svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
            tr_parts.append(svd.fit_transform(precomputed_hv[tr_idx]).astype(np.float32))
            te_parts.append(svd.transform(precomputed_hv[te_idx]).astype(np.float32))
            feat_names.extend([f"text_svd_{i}" for i in range(svd_dim)])
        else:
            tr_txt = df_tr[text_cols].fillna("").astype(str).agg(" | ".join, axis=1).values
            te_txt = df_te[text_cols].fillna("").astype(str).agg(" | ".join, axis=1).values
            if any(len(s.replace("|", "").strip()) > 0 for s in tr_txt[:5000]):
                hv = HashingVectorizer(n_features=2048, alternate_sign=False, ngram_range=(1, 2), lowercase=True)
                Xtr_sp = hv.transform(tr_txt)
                Xte_sp = hv.transform(te_txt)
                svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
                tr_parts.append(svd.fit_transform(Xtr_sp).astype(np.float32))
                te_parts.append(svd.transform(Xte_sp).astype(np.float32))
                feat_names.extend([f"text_svd_{i}" for i in range(svd_dim)])
            else:
                tr_parts.append(np.zeros((len(df_tr), 1), dtype=np.float32))
                te_parts.append(np.zeros((len(df_te), 1), dtype=np.float32))
                feat_names.append("wiped_text_zero")

    if cat_cols:
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        tr_c = df_tr[cat_cols].fillna("").astype(str).values
        te_c = df_te[cat_cols].fillna("").astype(str).values
        tr_parts.append(oe.fit_transform(tr_c).astype(np.float32))
        te_parts.append(oe.transform(te_c).astype(np.float32))
        feat_names.extend([f"cat_{c}" for c in cat_cols])

    if num_cols:
        tr_n = df_tr[num_cols].apply(pd.to_numeric, errors="coerce").fillna(-999.0).values.astype(np.float32)
        te_n = df_te[num_cols].apply(pd.to_numeric, errors="coerce").fillna(-999.0).values.astype(np.float32)
        tr_parts.append(tr_n)
        te_parts.append(te_n)
        feat_names.extend([f"num_{c}" for c in num_cols])

    return np.hstack(tr_parts), np.hstack(te_parts), feat_names


def eval_single_adversary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    feat_names: List[str],
    n_classes: int,
    seed: int,
    l2_reg: float = 1.0,
    compute_mi: bool = True,
) -> Dict[str, Any]:
    """Train HistGradientBoostingClassifier + Mutual Information + 1,000-bootstrap 95% CIs."""
    if np.all(X_tr == X_tr[0:1, :]):
        maj_class = int(Counter(y_tr.tolist()).most_common(1)[0][0])
        y_pred = np.full_like(y_te, maj_class)
        max_mi = 0.0
        mean_mi = 0.0
        per_feat_mi = {fn: 0.0 for fn in feat_names}
        n_iter = 0
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=8,
            learning_rate=0.08,
            max_leaf_nodes=63,
            min_samples_leaf=20,
            l2_regularization=l2_reg,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        n_iter = int(clf.n_iter_)
        if compute_mi:
            rng_mi = np.random.default_rng(seed)
            mi_n = min(15_000, len(X_te))
            mi_idx = rng_mi.choice(len(X_te), size=mi_n, replace=False)
            mi_scores = mutual_info_classif(X_te[mi_idx], y_te[mi_idx], random_state=seed, n_neighbors=5)
            mi_scores = np.nan_to_num(mi_scores, nan=0.0, posinf=0.0, neginf=0.0)
            max_mi = float(np.max(mi_scores))
            mean_mi = float(np.mean(mi_scores))
            per_feat_mi = {fn: round(float(v), 6) for fn, v in zip(feat_names, mi_scores)}
        else:
            max_mi, mean_mi, per_feat_mi = 0.0, 0.0, {}

    ci = bootstrap_classification_ci(y_te, y_pred, n_classes=n_classes, seed=seed, n_boot=N_BOOT)
    maj_baseline = float(Counter(y_te.tolist()).most_common(1)[0][1] / len(y_te))
    return {
        "seed": int(seed),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "n_classes": int(len(np.unique(y_te))),
        "n_features": int(X_tr.shape[1]),
        "hgb_n_iter": n_iter,
        "majority_class_baseline_acc": round(maj_baseline, 6),
        "accuracy": ci["accuracy"],
        "macro_f1": ci["macro_f1"],
        "nmi": ci["nmi"],
        "feature_mutual_info_nats": {
            "max_feature_mi": round(max_mi, 6),
            "mean_feature_mi": round(mean_mi, 6),
        },
        "per_feature_mi_nats": per_feat_mi,
    }


def aggregate_multiseed_adversary(seed_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate 3-seed adversary runs into mean +/- std plus primary seed (2027) 1,000-bootstrap CIs."""
    accs = [r["accuracy"]["point"] for r in seed_runs]
    f1s = [r["macro_f1"]["point"] for r in seed_runs]
    nmis = [r["nmi"]["point"] for r in seed_runs]
    max_mis = [r["feature_mutual_info_nats"]["max_feature_mi"] for r in seed_runs]
    mean_mis = [r["feature_mutual_info_nats"]["mean_feature_mi"] for r in seed_runs]

    s0 = seed_runs[0]
    # Average per-feature MI across seeds
    feat_keys = list(s0["per_feature_mi_nats"].keys())
    avg_pf_mi = {
        k: round(float(np.mean([r["per_feature_mi_nats"].get(k, 0.0) for r in seed_runs])), 6)
        for k in feat_keys
    }
    top_pf_mi = dict(sorted(avg_pf_mi.items(), key=lambda kv: -kv[1])[:12])

    return {
        "n_train": s0["n_train"],
        "n_test": s0["n_test"],
        "n_classes": s0["n_classes"],
        "n_features": s0["n_features"],
        "majority_class_baseline_acc": s0["majority_class_baseline_acc"],
        "accuracy": {
            "mean_3seed": round(float(np.mean(accs)), 6),
            "std_3seed": round(float(np.std(accs, ddof=1)), 6) if len(accs) > 1 else 0.0,
            "seed2027_point": s0["accuracy"]["point"],
            "ci95_lo": s0["accuracy"]["ci95_lo"],
            "ci95_hi": s0["accuracy"]["ci95_hi"],
            "per_seed": [round(float(x), 6) for x in accs],
        },
        "macro_f1": {
            "mean_3seed": round(float(np.mean(f1s)), 6),
            "std_3seed": round(float(np.std(f1s, ddof=1)), 6) if len(f1s) > 1 else 0.0,
            "seed2027_point": s0["macro_f1"]["point"],
            "ci95_lo": s0["macro_f1"]["ci95_lo"],
            "ci95_hi": s0["macro_f1"]["ci95_hi"],
            "per_seed": [round(float(x), 6) for x in f1s],
        },
        "nmi": {
            "mean_3seed": round(float(np.mean(nmis)), 6),
            "std_3seed": round(float(np.std(nmis, ddof=1)), 6) if len(nmis) > 1 else 0.0,
            "seed2027_point": s0["nmi"]["point"],
            "ci95_lo": s0["nmi"]["ci95_lo"],
            "ci95_hi": s0["nmi"]["ci95_hi"],
            "per_seed": [round(float(x), 6) for x in nmis],
        },
        "feature_mutual_info_nats": {
            "max_feature_mi_mean": round(float(np.mean(max_mis)), 6),
            "max_feature_mi_std": round(float(np.std(max_mis, ddof=1)), 6) if len(max_mis) > 1 else 0.0,
            "mean_feature_mi_mean": round(float(np.mean(mean_mis)), 6),
            "mean_feature_mi_std": round(float(np.std(mean_mis, ddof=1)), 6) if len(mean_mis) > 1 else 0.0,
            "top_features_mi_nats": top_pf_mi,
        },
    }


def get_tier_specs(task_name: str, include_modality: bool = True) -> List[Tuple[str, str, List[str], List[str], List[str], int]]:
    """
    Return ordered privacy tiers as tuples:
      (tier_key, source_df_tag ['full'|'blind'], text_cols, cat_cols, num_cols, svd_dim).
    """
    unbl_txt = UNBL_TXT_BY_TASK[task_name]
    mod_prefix = ["modality"] if include_modality else []
    exp_cat_l1 = [c for c in EXP_CAT_RAW if include_modality or c != "modality"]
    tiers = [
        ("L0_unblinded_full", "full", unbl_txt, exp_cat_l1, EXP_NUM_RAW, 32),
        ("L1_standard_omnibio_blinding", "blind", CLEARED_COLS, exp_cat_l1, EXP_NUM_RAW, 8),
        (
            "L2a_assay_class_coarsening",
            "blind",
            CLEARED_COLS,
            mod_prefix + [
                "experimental_method_coarse",
                "measurement_scope",
                "affinity_metric_coarse",
                "binder_representation_format",
                "merged_methods_coarse",
            ],
            EXP_NUM_RAW,
            8,
        ),
        (
            "L2b_assay_plus_quantized_physics",
            "blind",
            CLEARED_COLS,
            mod_prefix + [
                "experimental_method_coarse",
                "affinity_metric_coarse",
                "temp_bucket",
            ],
            ["pAffinity_q05", "binding_label", "is_nonspecific"],
            8,
        ),
    ]
    if include_modality:
        tiers.append(
            (
                "L2b_assay_plus_quantized_physics_no_modality",
                "blind",
                CLEARED_COLS,
                [
                    "experimental_method_coarse",
                    "affinity_metric_coarse",
                    "temp_bucket",
                ],
                ["pAffinity_q05", "binding_label", "is_nonspecific"],
                8,
            )
        )
    tiers.append(("L3_wiped_metadata_lower_bound", "blind", CLEARED_COLS, [], [], 8))
    return tiers


def evaluate_task_tiers(
    df_full: pd.DataFrame,
    df_blind_c: pd.DataFrame,
    task_name: str,
    mask: np.ndarray,
    y_all: np.ndarray,
    seeds: List[int],
    include_modality: bool = True,
    l2_reg: float = 1.0,
    run_raw_subformat_diag: bool = False,
) -> Dict[str, Any]:
    """Run all progressive tiers across `seeds` for one adversarial re-identification task."""
    f_sub = df_full.loc[mask].reset_index(drop=True)
    b_sub = df_blind_c.loc[mask].reset_index(drop=True)
    y_sub = y_all[mask]

    # Ensure every present class has >=4 samples for clean 75/25 stratified split across all seeds
    vc = pd.Series(y_sub).value_counts()
    valid_cls = set(vc[vc >= 4].index.tolist())
    if len(valid_cls) < len(vc):
        vmask = pd.Series(y_sub).isin(valid_cls).values
        f_sub = f_sub.loc[vmask].reset_index(drop=True)
        b_sub = b_sub.loc[vmask].reset_index(drop=True)
        y_sub = pd.Categorical(y_sub[vmask]).codes.astype(int)

    n_classes = int(len(np.unique(y_sub)))

    # Pre-hash L0 text once for speed (TruncatedSVD still fits STRICTLY on train split per seed!)
    unbl_txt = UNBL_TXT_BY_TASK[task_name]
    hv = HashingVectorizer(n_features=2048, alternate_sign=False, ngram_range=(1, 2), lowercase=True)
    full_txt_sp = hv.transform(f_sub[unbl_txt].fillna("").astype(str).agg(" | ".join, axis=1).values)

    # Precompute stratified 75/25 splits per seed
    splits = {}
    for s in seeds:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=s)
        splits[s] = next(sss.split(np.zeros(len(y_sub)), y_sub))

    tier_specs = get_tier_specs(task_name, include_modality=include_modality)
    tier_out: Dict[str, Any] = {}

    for tkey, src_tag, txt_cols, cat_cols, num_cols, svd_dim in tier_specs:
        seed_runs = []
        src_df = f_sub if src_tag == "full" else b_sub
        for s in seeds:
            tr, te = splits[s]
            Xtr, Xte, fnames = build_adversary_features(
                src_df.iloc[tr],
                src_df.iloc[te],
                txt_cols,
                cat_cols,
                num_cols,
                svd_dim=svd_dim,
                seed=s,
                precomputed_hv=full_txt_sp if src_tag == "full" else None,
                tr_idx=tr if src_tag == "full" else None,
                te_idx=te if src_tag == "full" else None,
            )
            r = eval_single_adversary(
                Xtr, y_sub[tr], Xte, y_sub[te], fnames, n_classes=n_classes, seed=s, l2_reg=l2_reg
            )
            seed_runs.append(r)
        agg = aggregate_multiseed_adversary(seed_runs)
        tier_out[tkey] = agg
        print(
            f"    [{task_name:22s}] {tkey:44s} | Acc={agg['accuracy']['mean_3seed']:.4f}±{agg['accuracy']['std_3seed']:.4f} "
            f"| MacF1={agg['macro_f1']['mean_3seed']:.4f} | NMI={agg['nmi']['mean_3seed']:.4f} "
            f"| MaxMI={agg['feature_mutual_info_nats']['max_feature_mi_mean']:.4f}",
            flush=True,
        )

    # Optional diagnostic: L2a leaving raw binder_format & ligand_or_binder_type untouched (seed=2027)
    diag = None
    if run_raw_subformat_diag:
        tr0, te0 = splits[seeds[0]]
        diag_cats = [
            "modality", "binder_format", "ligand_or_binder_type",
            "experimental_method_coarse", "measurement_scope",
            "affinity_metric_coarse", "binder_representation_format", "merged_methods_coarse",
        ]
        Xtr, Xte, fnames = build_adversary_features(
            b_sub.iloc[tr0], b_sub.iloc[te0], CLEARED_COLS, diag_cats, EXP_NUM_RAW, svd_dim=8, seed=seeds[0]
        )
        diag = eval_single_adversary(
            Xtr, y_sub[tr0], Xte, y_sub[te0], fnames, n_classes=n_classes, seed=seeds[0], l2_reg=l2_reg
        )

    # Modality-only Bayes floor (when include_modality=True and task is multiclass)
    mod_floor = None
    if include_modality:
        tr0, te0 = splits[seeds[0]]
        tr_mod = b_sub.iloc[tr0]["modality"].astype(str).values
        te_mod = b_sub.iloc[te0]["modality"].astype(str).values
        mod_map = {}
        for m in np.unique(tr_mod):
            mod_map[m] = int(Counter(y_sub[tr0][tr_mod == m].tolist()).most_common(1)[0][0])
        maj_global = int(Counter(y_sub[tr0].tolist()).most_common(1)[0][0])
        yp_mod = np.array([mod_map.get(m, maj_global) for m in te_mod], dtype=int)
        mod_floor = bootstrap_classification_ci(y_sub[te0], yp_mod, n_classes=n_classes, seed=seeds[0], n_boot=N_BOOT)

    # Summary reductions
    l0 = tier_out["L0_unblinded_full"]
    l1 = tier_out["L1_standard_omnibio_blinding"]
    l2a = tier_out["L2a_assay_class_coarsening"]
    l2b = tier_out["L2b_assay_plus_quantized_physics"]
    deltas: Dict[str, Any] = {
        "L1_to_L2a_acc_drop": round(l1["accuracy"]["mean_3seed"] - l2a["accuracy"]["mean_3seed"], 6),
        "L1_to_L2a_macro_f1_rel_reduction_pct": round(
            100.0 * (l1["macro_f1"]["mean_3seed"] - l2a["macro_f1"]["mean_3seed"]) / max(l1["macro_f1"]["mean_3seed"], 1e-9),
            2,
        ),
        "L1_to_L2a_nmi_drop": round(l1["nmi"]["mean_3seed"] - l2a["nmi"]["mean_3seed"], 6),
        "L1_to_L2b_acc_drop": round(l1["accuracy"]["mean_3seed"] - l2b["accuracy"]["mean_3seed"], 6),
        "L1_to_L2b_macro_f1_rel_reduction_pct": round(
            100.0 * (l1["macro_f1"]["mean_3seed"] - l2b["macro_f1"]["mean_3seed"]) / max(l1["macro_f1"]["mean_3seed"], 1e-9),
            2,
        ),
        "L1_to_L2b_nmi_drop": round(l1["nmi"]["mean_3seed"] - l2b["nmi"]["mean_3seed"], 6),
        "L1_to_L2b_mean_mi_rel_reduction_pct": round(
            100.0
            * (l1["feature_mutual_info_nats"]["mean_feature_mi_mean"] - l2b["feature_mutual_info_nats"]["mean_feature_mi_mean"])
            / max(l1["feature_mutual_info_nats"]["mean_feature_mi_mean"], 1e-9),
            2,
        ),
        "L0_to_L2b_acc_drop": round(l0["accuracy"]["mean_3seed"] - l2b["accuracy"]["mean_3seed"], 6),
        "L0_to_L2b_nmi_drop": round(l0["nmi"]["mean_3seed"] - l2b["nmi"]["mean_3seed"], 6),
    }
    if mod_floor is not None:
        m_acc = mod_floor["accuracy"]["point"]
        excess_l1 = max(l1["accuracy"]["mean_3seed"] - m_acc, 1e-9)
        excess_l2b = max(0.0, l2b["accuracy"]["mean_3seed"] - m_acc)
        deltas["modality_only_floor_acc"] = round(m_acc, 6)
        deltas["L1_to_L2b_excess_above_modality_floor_reduction_pct"] = round(
            100.0 * (excess_l1 - excess_l2b) / excess_l1, 2
        )
    if "L2b_assay_plus_quantized_physics_no_modality" in tier_out:
        l2b_nm = tier_out["L2b_assay_plus_quantized_physics_no_modality"]
        deltas["L1_to_L2b_no_modality_acc_drop"] = round(l1["accuracy"]["mean_3seed"] - l2b_nm["accuracy"]["mean_3seed"], 6)
        deltas["L1_to_L2b_no_modality_nmi_drop"] = round(l1["nmi"]["mean_3seed"] - l2b_nm["nmi"]["mean_3seed"], 6)
        deltas["L1_to_L2b_no_modality_max_mi_rel_reduction_pct"] = round(
            100.0
            * (l1["feature_mutual_info_nats"]["max_feature_mi_mean"] - l2b_nm["feature_mutual_info_nats"]["max_feature_mi_mean"])
            / max(l1["feature_mutual_info_nats"]["max_feature_mi_mean"], 1e-9),
            2,
        )

    res: Dict[str, Any] = {
        "tiers": tier_out,
        "privacy_gain_summary": deltas,
    }
    if mod_floor is not None:
        res["modality_only_bayes_floor"] = mod_floor
    if diag is not None:
        res["diagnostic_L2a_without_subformat_scrub"] = diag
    return res


def verify_exp3_exact_parity(df_full: pd.DataFrame, df_blind: pd.DataFrame) -> Dict[str, Any]:
    """Verify exact seed=2027, l2=0.0 parity against exp3_provenance_and_blinding_audit.json."""
    exp3 = json.loads(EXP3_JSON.read_text(encoding="utf-8"))
    exp3_tasks = exp3["part_c_full_table_leak_utility_and_adversarial_reid"]["adversarial_reid_200k_stress_test"]["tasks"]
    exp3_mods = exp3["part_c_full_table_leak_utility_and_adversarial_reid"]["adversarial_reid_200k_stress_test"]["sample_modality_distribution"]

    cur_mods = {str(k): int(v) for k, v in df_full["modality"].value_counts().items()}
    assert cur_mods == exp3_mods, f"200K modality distribution mismatch! {cur_mods} vs {exp3_mods}"

    # Verify exact L1 seed-2027 l2=0.0 accuracy & NMI across all 3 tasks
    top50_tgts = df_full["target_code"].value_counts().head(50).index.tolist()
    rm = (df_full["origin_lab_code"] != "ORG_000000") & (df_full["experiment_origin_lab_or_company"].fillna("") != "")
    top50_orgs = df_full.loc[rm, "origin_lab_code"].value_counts().head(50).index.tolist()

    task_defs = [
        ("top50_antigen_targets", df_full["target_code"].isin(top50_tgts).values, pd.Categorical(df_full["target_code"], categories=top50_tgts).codes.astype(int), 50),
        ("top50_origin_labs", df_full["origin_lab_code"].isin(top50_orgs).values, pd.Categorical(df_full["origin_lab_code"], categories=top50_orgs).codes.astype(int), 50),
        ("patent_vs_literature", df_full["original_source_type"].isin(["Patent", "Primary_Literature"]).values, (df_full["original_source_type"] == "Patent").astype(int).values, 2),
    ]
    checks = {}
    max_diff = 0.0
    for tname, mask, y_all, n_cls in task_defs:
        b_sub = df_blind.loc[mask].reset_index(drop=True)
        y_sub = y_all[mask]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=SAMPLE_SEED)
        tr, te = next(sss.split(np.zeros(len(y_sub)), y_sub))
        Xtr, Xte, fnames = build_adversary_features(
            b_sub.iloc[tr], b_sub.iloc[te], CLEARED_COLS, EXP_CAT_RAW, EXP_NUM_RAW, svd_dim=8, seed=SAMPLE_SEED
        )
        r = eval_single_adversary(
            Xtr, y_sub[tr], Xte, y_sub[te], fnames, n_classes=n_cls, seed=SAMPLE_SEED, l2_reg=0.0, compute_mi=False
        )
        ref = exp3_tasks[tname]["blinded_released_experimental_metadata"]
        diff_acc = abs(r["accuracy"]["point"] - ref["accuracy"]["point"])
        diff_nmi = abs(r["nmi"]["point"] - ref["nmi"]["point"])
        max_diff = max(max_diff, diff_acc, diff_nmi)
        checks[tname] = {
            "exp3_ref_L1_acc": ref["accuracy"]["point"],
            "reproduced_L1_acc": r["accuracy"]["point"],
            "abs_diff_acc": round(diff_acc, 6),
            "exp3_ref_L1_nmi": ref["nmi"]["point"],
            "reproduced_L1_nmi": r["nmi"]["point"],
            "abs_diff_nmi": round(diff_nmi, 6),
        }
    return {
        "exact_200k_modality_match": True,
        "max_abs_diff_vs_exp3_json": round(max_diff, 6),
        "exact_parity_verified": bool(max_diff < 1e-5),
        "per_task_L1_l2_0_checks": checks,
        "regularization_upgrade_note": (
            "Exp 3 used sklearn's default l2_regularization=0.0, which can trigger early-stopping logit "
            "drift on 50-class cross-entropy (yielding L1 Origin-Lab Acc=87.63%). Exp 3B upgrades ALL "
            "tiers uniformly to l2_regularization=1.0 (matching Exp 4 HGB), yielding a strictly stronger, "
            "numerically stable worst-case adversary (raising L1 Origin-Lab Acc to ~97.2%) so privacy "
            "reductions under L2a/L2b are conservatively evaluated with zero adversary underestimation."
        ),
    }


# ---------------------------------------------------------------------------
# Part 3: Downstream ML Utility Preservation (Exact Exp 4 Featurizer + TGT_ Disjoint)
# ---------------------------------------------------------------------------
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
KD_HYDRO = np.array([
    1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
    1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
], dtype=np.float32)
AA_MW = np.array([
    89.1, 121.2, 133.1, 147.1, 165.2, 75.1, 155.2, 131.2, 146.2, 131.2,
    149.2, 132.1, 115.1, 146.2, 174.2, 105.1, 119.1, 117.1, 204.2, 181.2,
], dtype=np.float32)
AA_CHARGE = np.array([
    0, 0, -1, -1, 0, 0, 0.1, 0, 1, 0,
    0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
], dtype=np.float32)
AA_AROM = np.array([
    0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
], dtype=np.float32)
AA_POLAR = np.array([
    0, 0, 1, 1, 0, 0, 1, 0, 1, 0,
    0, 1, 0, 1, 1, 1, 1, 0, 0, 1,
], dtype=np.float32)
MORGAN_128 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128)


def _featurize_protein_seq(seq: str, k2_bins: int = 32, k3_bins: int = 32) -> np.ndarray:
    dim = 20 + 12 + k2_bins + k3_bins + 1
    out = np.zeros(dim, dtype=np.float32)
    if not isinstance(seq, str) or len(seq) < 3:
        return out
    s = seq.strip().upper()
    idxs = [AA_TO_IDX[c] for c in s if c in AA_TO_IDX]
    n = len(idxs)
    if n < 3:
        return out
    arr = np.fromiter(idxs, dtype=np.int32, count=n)
    freqs = np.bincount(arr, minlength=20).astype(np.float32) / n
    out[:20] = freqs
    p = out[20:32]
    p[0] = min(n, 2000) / 500.0
    p[1] = math.log1p(n)
    p[2] = float(np.dot(freqs, KD_HYDRO))
    p[3] = float(np.sqrt(max(0.0, np.dot(freqs, (KD_HYDRO - p[2]) ** 2))))
    p[4] = float(np.dot(freqs, AA_CHARGE))
    p[5] = float(freqs[8] + freqs[14])
    p[6] = float(freqs[2] + freqs[3])
    p[7] = float(np.dot(freqs, AA_AROM))
    p[8] = float(np.dot(freqs, AA_POLAR))
    p[9] = float(np.dot(freqs, AA_MW) / 200.0)
    p[10] = float(freqs[1] + freqs[5] + freqs[12])
    nz = freqs[freqs > 0]
    p[11] = float(-np.sum(nz * np.log2(nz)))
    if n >= 2 and k2_bins > 0:
        h2 = (arr[:-1] * 31 + arr[1:] * 7) % k2_bins
        out[32:32 + k2_bins] = np.bincount(h2, minlength=k2_bins).astype(np.float32) / (n - 1)
    if n >= 3 and k3_bins > 0:
        h3 = (arr[:-2] * 401 + arr[1:-1] * 29 + arr[2:]) % k3_bins
        out[32 + k2_bins:32 + k2_bins + k3_bins] = np.bincount(h3, minlength=k3_bins).astype(np.float32) / (n - 2)
    out[-1] = 1.0
    return out


def _featurize_smiles(smi: str, fp_bits: int = 128) -> np.ndarray:
    dim = fp_bits + 14
    out = np.zeros(dim, dtype=np.float32)
    if not isinstance(smi, str) or len(smi) < 1 or len(smi) > 400:
        return out
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    out[:fp_bits] = MORGAN_128.GetFingerprintAsNumPy(mol).astype(np.float32)
    d = out[fp_bits:]
    try:
        logp, mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
        d[0] = rdMolDescriptors.CalcExactMolWt(mol) / 500.0
        d[1] = logp / 5.0
        d[2] = rdMolDescriptors.CalcTPSA(mol) / 150.0
        d[3] = rdMolDescriptors.CalcNumHBD(mol) / 5.0
        d[4] = rdMolDescriptors.CalcNumHBA(mol) / 10.0
        d[5] = rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0
        d[6] = rdMolDescriptors.CalcNumRings(mol) / 5.0
        d[7] = rdMolDescriptors.CalcNumAromaticRings(mol) / 4.0
        d[8] = rdMolDescriptors.CalcNumAliphaticRings(mol) / 4.0
        d[9] = rdMolDescriptors.CalcFractionCSP3(mol)
        d[10] = mol.GetNumHeavyAtoms() / 40.0
        d[11] = rdMolDescriptors.CalcNumHeteroatoms(mol) / 15.0
        d[12] = mr / 150.0
        d[13] = 1.0
    except Exception:
        d[13] = 0.0
    np.nan_to_num(out, copy=False, nan=0.0, posinf=10.0, neginf=-10.0)
    return out


class ModalityFeaturizer:
    """Cached deterministic molecular/sequence featurizer matching Exp 4."""

    def __init__(self, modality: str):
        self.modality = modality
        self.target_cache: Dict[str, np.ndarray] = {}
        self.binder_cache: Dict[Tuple[str, str, str], np.ndarray] = {}

    def featurize_target(self, tseq: str) -> np.ndarray:
        key = tseq if isinstance(tseq, str) else ""
        vec = self.target_cache.get(key)
        if vec is None:
            vec = _featurize_protein_seq(key, k2_bins=32, k3_bins=32)
            self.target_cache[key] = vec
        return vec

    def featurize_binder(self, b1: str, b2: str = "", rep: str = "") -> np.ndarray:
        s1 = b1 if isinstance(b1, str) else ""
        s2 = b2 if isinstance(b2, str) else ""
        r = rep if isinstance(rep, str) else ""
        key = (s1, s2, r)
        vec = self.binder_cache.get(key)
        if vec is not None:
            return vec
        if self.modality == "Small Molecule":
            vec = np.zeros(142, dtype=np.float32) if r == "AA_Sequence" else _featurize_smiles(s1, fp_bits=128)
        elif self.modality == "Antibody":
            v1 = _featurize_protein_seq(s1, k2_bins=48, k3_bins=48)
            v2 = _featurize_protein_seq(s2, k2_bins=24, k3_bins=0)
            vec = np.concatenate([v1, v2])
        elif self.modality == "Peptide":
            is_smi = (r == "Canonical_SMILES") or (r == "" and len(s1) > 0 and any(ch in s1 for ch in "()=#[]@123456789"))
            if is_smi:
                vec = np.concatenate([np.zeros(97, dtype=np.float32), _featurize_smiles(s1, fp_bits=128), np.array([1.0], dtype=np.float32)])
            else:
                vec = np.concatenate([_featurize_protein_seq(s1, k2_bins=32, k3_bins=32), np.zeros(142, dtype=np.float32), np.array([0.0], dtype=np.float32)])
        else:
            raise ValueError(self.modality)
        self.binder_cache[key] = vec
        return vec

    def transform_df(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        b1_arr = df["binder_seq_or_smiles"].tolist()
        b2_arr = df["binder_chain2_seq"].tolist()
        rep_arr = df["binder_representation_format"].tolist()
        tseq_arr = df["target_sequence"].tolist()
        db = len(self.featurize_binder("", "", ""))
        dt = len(self.featurize_target(""))
        X = np.empty((n, db + dt), dtype=np.float32)
        for i in range(n):
            X[i, :db] = self.featurize_binder(b1_arr[i], b2_arr[i], rep_arr[i])
            X[i, db:] = self.featurize_target(tseq_arr[i])
        return X


def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rho = float(stats.spearmanr(y_true, y_pred).statistic)
    rho = rho if np.isfinite(rho) else 0.0
    pear = float(stats.pearsonr(y_true, y_pred).statistic) if np.std(y_pred) > 1e-12 else 0.0
    pear = pear if np.isfinite(pear) else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {"spearman": rho, "pearson": pear, "rmse": rmse, "mae": mae, "r2": r2}


def bootstrap_reg_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOT, seed: int = 12345) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rhos = np.empty(n_boot, dtype=np.float64)
    rmses = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        r = stats.spearmanr(yt, yp).statistic
        rhos[b] = r if np.isfinite(r) else 0.0
        rmses[b] = math.sqrt(float(np.mean((yt - yp) ** 2)))
    return {
        "spearman_ci95": [round(float(np.quantile(rhos, 0.025)), 4), round(float(np.quantile(rhos, 0.975)), 4)],
        "rmse_ci95": [round(float(np.quantile(rmses, 0.025)), 4), round(float(np.quantile(rmses, 0.975)), 4)],
    }


def paired_reg_test(
    y_true: np.ndarray,
    pred_ref: np.ndarray,
    pred_cand: np.ndarray,
    target_codes: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = 54321,
) -> Dict[str, Any]:
    """Paired statistical comparison (cand - ref): 1,000-bootstrap CIs + two-sided paired Wilcoxon tests."""
    m_ref = compute_reg_metrics(y_true, pred_ref)
    m_cand = compute_reg_metrics(y_true, pred_cand)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_rhos = np.empty(n_boot, dtype=np.float64)
    d_rmses = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ya, yb = pred_ref[idx], pred_cand[idx]
        ra = stats.spearmanr(yt, ya).statistic
        rb = stats.spearmanr(yt, yb).statistic
        ra = ra if np.isfinite(ra) else 0.0
        rb = rb if np.isfinite(rb) else 0.0
        d_rhos[b] = rb - ra
        d_rmses[b] = math.sqrt(float(np.mean((yt - yb) ** 2))) - math.sqrt(float(np.mean((yt - ya) ** 2)))

    diff_ae = np.abs(y_true - pred_cand) - np.abs(y_true - pred_ref)
    w_ae_p = 1.0 if np.all(np.abs(diff_ae) < 1e-12) else float(stats.wilcoxon(diff_ae, alternative="two-sided").pvalue)

    df_t = pd.DataFrame({"tc": target_codes, "y": y_true, "pa": pred_ref, "pb": pred_cand})
    ra_list, rb_list = [], []
    for _, g in df_t.groupby("tc"):
        if len(g) >= 5 and g["y"].nunique() >= 3:
            ra_t = stats.spearmanr(g["y"], g["pa"]).statistic
            rb_t = stats.spearmanr(g["y"], g["pb"]).statistic
            if np.isfinite(ra_t) and np.isfinite(rb_t):
                ra_list.append(float(ra_t))
                rb_list.append(float(rb_t))
    w_tgt_p = None
    macro_a = None
    macro_b = None
    if len(ra_list) >= 6:
        macro_a = round(float(np.mean(ra_list)), 4)
        macro_b = round(float(np.mean(rb_list)), 4)
        diffs_t = np.array(rb_list) - np.array(ra_list)
        w_tgt_p = 1.0 if np.all(np.abs(diffs_t) < 1e-12) else float(stats.wilcoxon(diffs_t, alternative="two-sided").pvalue)

    boot_p = float(max(2.0 * min(np.mean(d_rhos <= 0.0), np.mean(d_rhos >= 0.0)), 1.0 / (n_boot + 1)))
    return {
        "delta_spearman": round(m_cand["spearman"] - m_ref["spearman"], 4),
        "delta_spearman_ci95": [round(float(np.quantile(d_rhos, 0.025)), 4), round(float(np.quantile(d_rhos, 0.975)), 4)],
        "delta_rmse": round(m_cand["rmse"] - m_ref["rmse"], 4),
        "delta_rmse_ci95": [round(float(np.quantile(d_rmses, 0.025)), 4), round(float(np.quantile(d_rmses, 0.975)), 4)],
        "wilcoxon_abs_err_p": float(f"{w_ae_p:.4e}"),
        "wilcoxon_per_target_rho_p": float(f"{w_tgt_p:.4e}") if w_tgt_p is not None else None,
        "n_paired_targets_ge5": len(ra_list),
        "macro_target_rho_ref": macro_a,
        "macro_target_rho_cand": macro_b,
        "bootstrap_two_sided_p_rho": float(f"{boot_p:.4e}"),
    }


def run_downstream_ml_utility_suite(ml_pools: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """
    Strictly TGT_-disjoint unseen-target affinity prediction across Small Molecule,
    Peptide, and Antibody (HistGradientBoostingRegressor, 3 seeds [42, 1042, 2042],
    1,000-bootstrap 95% CIs, paired Wilcoxon signed-rank tests).
    """
    ml_tier_specs = [
        (
            "L1_standard_omnibio_blinding",
            ["binder_format", "ligand_or_binder_type", "experimental_method", "measurement_scope",
             "affinity_metric_type", "binder_representation_format", "merged_methods_summary"],
            ["assay_temperature_C", "n_merged_measurements"],
        ),
        (
            "L2a_assay_class_coarsening",
            ["experimental_method_coarse", "measurement_scope", "affinity_metric_coarse",
             "binder_representation_format", "merged_methods_coarse"],
            ["assay_temperature_C", "n_merged_measurements"],
        ),
        (
            "L2b_assay_plus_quantized_physics",
            ["experimental_method_coarse", "affinity_metric_coarse", "temp_bucket"],
            [],
        ),
        (
            "L3_seq_mol_only_no_assay_metadata",
            [],
            [],
        ),
    ]

    mod_results: Dict[str, Any] = {}
    for mod in ("Small Molecule", "Peptide", "Antibody"):
        t0 = time.time()
        df = ml_pools[mod]
        tcs = sorted(df["target_code"].unique().tolist())
        rng_sp = np.random.default_rng(SAMPLE_SEED)
        perm = rng_sp.permutation(tcs)
        n_te_t = max(1, int(round(0.25 * len(perm))))
        te_tcs = set(perm[:n_te_t].tolist())
        te_mask = df["target_code"].isin(te_tcs).values
        tr_mask = ~te_mask

        df_tr = df.loc[tr_mask].reset_index(drop=True)
        df_te = df.loc[te_mask].reset_index(drop=True)
        # Hard zero-leakage TGT_-disjoint assertion
        assert len(set(df_tr["target_code"]) & set(df_te["target_code"])) == 0, "TGT_ overlap detected!"

        featurizer = ModalityFeaturizer(mod)
        X_tr_seq = featurizer.transform_df(df_tr)
        X_te_seq = featurizer.transform_df(df_te)
        y_tr = df_tr["pAffinity"].to_numpy(dtype=np.float64)
        y_te = df_te["pAffinity"].to_numpy(dtype=np.float64)
        tc_te = df_te["target_code"].to_numpy()

        tier_stats: Dict[str, Any] = {}
        ens_preds: Dict[str, np.ndarray] = {}

        for tkey, cats, nums in ml_tier_specs:
            p_tr = [X_tr_seq]
            p_te = [X_te_seq]
            if cats:
                oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                p_tr.append(oe.fit_transform(df_tr[cats].fillna("").astype(str).values).astype(np.float32))
                p_te.append(oe.transform(df_te[cats].fillna("").astype(str).values).astype(np.float32))
            if nums:
                p_tr.append(df_tr[nums].apply(pd.to_numeric, errors="coerce").fillna(-999.0).values.astype(np.float32))
                p_te.append(df_te[nums].apply(pd.to_numeric, errors="coerce").fillna(-999.0).values.astype(np.float32))
            Xtr = np.hstack(p_tr)
            Xte = np.hstack(p_te)

            seed_preds = []
            seed_rhos, seed_rmses, seed_r2s = [], [], []
            for s in ML_SEEDS:
                mdl = HistGradientBoostingRegressor(
                    max_iter=120,
                    max_depth=7,
                    learning_rate=0.07,
                    min_samples_leaf=15,
                    l2_regularization=1.0,
                    random_state=s,
                )
                mdl.fit(Xtr, y_tr)
                pr = mdl.predict(Xte).astype(np.float64)
                seed_preds.append(pr)
                mm = compute_reg_metrics(y_te, pr)
                seed_rhos.append(mm["spearman"])
                seed_rmses.append(mm["rmse"])
                seed_r2s.append(mm["r2"])

            p_ens = np.mean(seed_preds, axis=0)
            ens_preds[tkey] = p_ens
            m_ens = compute_reg_metrics(y_te, p_ens)
            ci = bootstrap_reg_ci(y_te, p_ens, n_boot=N_BOOT, seed=12345)
            tier_stats[tkey] = {
                "n_features_total": int(Xtr.shape[1]),
                "n_metadata_features": int(Xtr.shape[1] - X_tr_seq.shape[1]),
                "spearman_seed_mean": round(float(np.mean(seed_rhos)), 4),
                "spearman_seed_std": round(float(np.std(seed_rhos, ddof=1)), 4),
                "rmse_seed_mean": round(float(np.mean(seed_rmses)), 4),
                "rmse_seed_std": round(float(np.std(seed_rmses, ddof=1)), 4),
                "r2_seed_mean": round(float(np.mean(seed_r2s)), 4),
                "spearman_ens": round(m_ens["spearman"], 4),
                "spearman_ci95": ci["spearman_ci95"],
                "rmse_ens": round(m_ens["rmse"], 4),
                "rmse_ci95": ci["rmse_ci95"],
                "pearson_ens": round(m_ens["pearson"], 4),
                "r2_ens": round(m_ens["r2"], 4),
                "per_seed_spearman": [round(float(x), 4) for x in seed_rhos],
                "per_seed_rmse": [round(float(x), 4) for x in seed_rmses],
            }
            print(
                f"    [ML {mod:14s}] {tkey:35s} | rho={m_ens['spearman']:.4f} {ci['spearman_ci95']} "
                f"| RMSE={m_ens['rmse']:.4f} | R2={m_ens['r2']:.4f}",
                flush=True,
            )

        paired = {
            "L2a_vs_L1": paired_reg_test(y_te, ens_preds["L1_standard_omnibio_blinding"], ens_preds["L2a_assay_class_coarsening"], tc_te),
            "L2b_vs_L1": paired_reg_test(y_te, ens_preds["L1_standard_omnibio_blinding"], ens_preds["L2b_assay_plus_quantized_physics"], tc_te),
            "L3_vs_L1": paired_reg_test(y_te, ens_preds["L1_standard_omnibio_blinding"], ens_preds["L3_seq_mol_only_no_assay_metadata"], tc_te),
            "L2b_vs_L3": paired_reg_test(y_te, ens_preds["L3_seq_mol_only_no_assay_metadata"], ens_preds["L2b_assay_plus_quantized_physics"], tc_te),
        }
        mod_results[mod] = {
            "n_train": int(len(df_tr)),
            "n_train_targets": int(df_tr["target_code"].nunique()),
            "n_unseen_test": int(len(df_te)),
            "n_unseen_test_targets": int(df_te["target_code"].nunique()),
            "tgt_disjoint_verified": True,
            "elapsed_sec": round(time.time() - t0, 2),
            "tiers": tier_stats,
            "paired_wilcoxon_tests": paired,
        }

    # 3-modality macro-average summary
    macro_summary: Dict[str, Any] = {}
    l1_macro_rho = float(np.mean([mod_results[m]["tiers"]["L1_standard_omnibio_blinding"]["spearman_ens"] for m in ("Small Molecule", "Peptide", "Antibody")]))
    l1_macro_rmse = float(np.mean([mod_results[m]["tiers"]["L1_standard_omnibio_blinding"]["rmse_ens"] for m in ("Small Molecule", "Peptide", "Antibody")]))
    for tkey, _, _ in ml_tier_specs:
        rhos = [mod_results[m]["tiers"][tkey]["spearman_ens"] for m in ("Small Molecule", "Peptide", "Antibody")]
        rmses = [mod_results[m]["tiers"][tkey]["rmse_ens"] for m in ("Small Molecule", "Peptide", "Antibody")]
        s_rhos = [mod_results[m]["tiers"][tkey]["spearman_seed_mean"] for m in ("Small Molecule", "Peptide", "Antibody")]
        s_rmses = [mod_results[m]["tiers"][tkey]["rmse_seed_mean"] for m in ("Small Molecule", "Peptide", "Antibody")]
        mr = float(np.mean(rhos))
        me = float(np.mean(rmses))
        macro_summary[tkey] = {
            "macro_spearman_ens": round(mr, 4),
            "macro_spearman_seed_mean": round(float(np.mean(s_rhos)), 4),
            "macro_rmse_ens": round(me, 4),
            "macro_rmse_seed_mean": round(float(np.mean(s_rmses)), 4),
            "delta_macro_spearman_vs_L1": round(mr - l1_macro_rho, 4),
            "delta_macro_rmse_vs_L1": round(me - l1_macro_rmse, 4),
            "spearman_retention_pct_vs_L1": round(100.0 * mr / max(l1_macro_rho, 1e-9), 2),
        }

    return {
        "modalities": mod_results,
        "three_modality_macro_summary": macro_summary,
    }


def verify_no_nans(obj: Any, path: str = "root") -> List[str]:
    """Recursively verify zero NaN / Inf values anywhere in JSON payload."""
    issues: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            issues.extend(verify_no_nans(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            issues.extend(verify_no_nans(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            issues.append(f"{path}={obj}")
    return issues


def main() -> None:
    t0 = time.time()
    print("=== Experiment 3B: Progressive Side-Channel Coarsening Privacy-Utility Pareto Study ===", flush=True)

    # 1. Stream aligned 200K stratified sample (exact Exp 3 match) + quantitative ML pools
    print("[1/5] Loading exact Exp 3 200,000-row stratified sample + quantitative ML pools...", flush=True)
    df_full_200k, df_blind_200k, ml_pools = load_aligned_200k_and_ml_pools()
    df_blind_c = attach_coarsened_columns(df_blind_200k)

    # Verify exact Exp 3 parity on seed=2027, l2=0.0
    print("[2/5] Auditing coarsening mappings, cluster-split ARI=NMI=1.0000, and Exp 3 exact parity...", flush=True)
    exp3_parity = verify_exp3_exact_parity(df_full_200k, df_blind_200k)
    assert exp3_parity["exact_parity_verified"], f"Exp 3 parity failed: {exp3_parity}"
    print(f"  Exp 3 exact parity verified (max_abs_diff = {exp3_parity['max_abs_diff_vs_exp3_json']})", flush=True)

    # Audit coarsening mappings & exact ARI=NMI=1.0000 cluster-split preservation across all tiers
    raw_methods = sorted(df_blind_200k["experimental_method"].fillna("").astype(str).unique().tolist())
    method_map = {m: coarsen_experimental_method(m) for m in raw_methods}
    raw_metrics = sorted(df_blind_200k["affinity_metric_type"].fillna("").astype(str).unique().tolist())
    metric_map = {m: coarsen_metric_type(m) for m in raw_metrics}
    assert set(method_map.values()).issubset(set(CANONICAL_METHOD_CLASSES))
    assert set(metric_map.values()).issubset(set(CANONICAL_METRIC_CLASSES))

    cleared_leaks_200k = sum(int((df_blind_200k[c].fillna("").astype(str) != "").sum()) for c in CLEARED_COLS)
    assert cleared_leaks_200k == 0

    cluster_utility = {
        "target_cluster_ARI": round(float(adjusted_rand_score(df_full_200k["target_code"], df_blind_c["target_code"])), 6),
        "target_cluster_NMI": round(float(normalized_mutual_info_score(df_full_200k["target_code"], df_blind_c["target_code"])), 6),
        "source_group_ARI": round(float(adjusted_rand_score(
            df_full_200k["normalized_ref_id"].fillna("Unresolved_Secondary").replace("", "Unresolved_Secondary"),
            df_blind_c["source_code"],
        )), 6),
        "source_group_NMI": round(float(normalized_mutual_info_score(
            df_full_200k["normalized_ref_id"].fillna("Unresolved_Secondary").replace("", "Unresolved_Secondary"),
            df_blind_c["source_code"],
        )), 6),
        "origin_lab_group_ARI": round(float(adjusted_rand_score(
            df_full_200k["experiment_origin_lab_or_company"].fillna("Unresolved_Secondary").replace("", "Unresolved_Secondary"),
            df_blind_c["origin_lab_code"],
        )), 6),
        "origin_lab_group_NMI": round(float(normalized_mutual_info_score(
            df_full_200k["experiment_origin_lab_or_company"].fillna("Unresolved_Secondary").replace("", "Unresolved_Secondary"),
            df_blind_c["origin_lab_code"],
        )), 6),
        "dataset_campaign_ARI": round(float(adjusted_rand_score(df_full_200k["dataset_id"], df_blind_c["dataset_id"])), 6),
        "dataset_campaign_NMI": round(float(normalized_mutual_info_score(df_full_200k["dataset_id"], df_blind_c["dataset_id"])), 6),
        "split_partition_ARI": round(float(adjusted_rand_score(df_full_200k["split"], df_blind_c["split"])), 6),
    }
    assert all(v == 1.0 for v in cluster_utility.values()), f"Cluster split utility broken: {cluster_utility}"

    coarsening_audit = {
        "cleared_cells_200k_checked": int(SAMPLE_N * len(CLEARED_COLS)),
        "cleared_cells_200k_leaks": int(cleared_leaks_200k),
        "experimental_method_cardinality_before": len(raw_methods),
        "experimental_method_cardinality_after": int(df_blind_c["experimental_method_coarse"].nunique()),
        "experimental_method_coarse_counts": {str(k): int(v) for k, v in df_blind_c["experimental_method_coarse"].value_counts().items()},
        "experimental_method_mapping": method_map,
        "affinity_metric_cardinality_before": len(raw_metrics),
        "affinity_metric_cardinality_after": int(df_blind_c["affinity_metric_coarse"].nunique()),
        "affinity_metric_coarse_counts": {str(k): int(v) for k, v in df_blind_c["affinity_metric_coarse"].value_counts().items()},
        "affinity_metric_mapping": metric_map,
        "merged_methods_summary_cardinality_before": int(df_blind_200k["merged_methods_summary"].nunique(dropna=False)),
        "merged_methods_summary_cardinality_L2a": int(df_blind_c["merged_methods_coarse"].nunique(dropna=False)),
        "merged_methods_summary_removed_in_L2b": True,
        "temperature_bucket_counts_L2b": {str(k): int(v) for k, v in df_blind_c["temp_bucket"].value_counts().items()},
        "cluster_split_utility_preservation_all_tiers": cluster_utility,
    }

    # 3. Part 1: Full 200,000-row Adversarial Re-Identification Pareto Suite (3 seeds, 1,000-bootstrap CIs)
    print("[3/5] Running Part 1: Full 200K Adversarial Re-ID Pareto Suite (3 seeds, 1,000-bootstrap CIs)...", flush=True)
    rm_full = (df_full_200k["origin_lab_code"] != "ORG_000000") & (df_full_200k["experiment_origin_lab_or_company"].fillna("") != "")
    top50_orgs_full = df_full_200k.loc[rm_full, "origin_lab_code"].value_counts().head(50).index.tolist()
    top50_tgts_full = df_full_200k["target_code"].value_counts().head(50).index.tolist()

    part1_tasks = {
        "top50_origin_labs": evaluate_task_tiers(
            df_full_200k,
            df_blind_c,
            "top50_origin_labs",
            df_full_200k["origin_lab_code"].isin(top50_orgs_full).values,
            pd.Categorical(df_full_200k["origin_lab_code"], categories=top50_orgs_full).codes.astype(int),
            seeds=ADV_SEEDS,
            include_modality=True,
            l2_reg=1.0,
            run_raw_subformat_diag=True,
        ),
        "top50_antigen_targets": evaluate_task_tiers(
            df_full_200k,
            df_blind_c,
            "top50_antigen_targets",
            df_full_200k["target_code"].isin(top50_tgts_full).values,
            pd.Categorical(df_full_200k["target_code"], categories=top50_tgts_full).codes.astype(int),
            seeds=ADV_SEEDS,
            include_modality=True,
            l2_reg=1.0,
            run_raw_subformat_diag=True,
        ),
        "patent_vs_literature": evaluate_task_tiers(
            df_full_200k,
            df_blind_c,
            "patent_vs_literature",
            df_full_200k["original_source_type"].isin(["Patent", "Primary_Literature"]).values,
            (df_full_200k["original_source_type"] == "Patent").astype(int).values,
            seeds=ADV_SEEDS,
            include_modality=True,
            l2_reg=1.0,
            run_raw_subformat_diag=True,
        ),
    }

    # 4. Part 2: Quantitative Affinity Cohort + Within-Modality Top-20 Origin-Lab Suite (3 seeds)
    print("[4/5] Running Part 2: Quantitative Cohort (67.7K) & Within-Modality Origin-Lab Suites (3 seeds)...", flush=True)
    qmask = df_full_200k["pAffinity"].notna().values
    df_f_q = df_full_200k.loc[qmask].reset_index(drop=True)
    df_b_q = df_blind_c.loc[qmask].reset_index(drop=True)
    rm_q = (df_f_q["origin_lab_code"] != "ORG_000000") & (df_f_q["experiment_origin_lab_or_company"].fillna("") != "")
    top50_orgs_q = df_f_q.loc[rm_q, "origin_lab_code"].value_counts().head(50).index.tolist()
    top50_tgts_q = df_f_q["target_code"].value_counts().head(50).index.tolist()

    quant_tasks = {
        "cohort_size": int(len(df_f_q)),
        "tasks": {
            "top50_origin_labs": evaluate_task_tiers(
                df_f_q,
                df_b_q,
                "top50_origin_labs",
                df_f_q["origin_lab_code"].isin(top50_orgs_q).values,
                pd.Categorical(df_f_q["origin_lab_code"], categories=top50_orgs_q).codes.astype(int),
                seeds=ADV_SEEDS,
                include_modality=True,
                l2_reg=1.0,
            ),
            "top50_antigen_targets": evaluate_task_tiers(
                df_f_q,
                df_b_q,
                "top50_antigen_targets",
                df_f_q["target_code"].isin(top50_tgts_q).values,
                pd.Categorical(df_f_q["target_code"], categories=top50_tgts_q).codes.astype(int),
                seeds=ADV_SEEDS,
                include_modality=True,
                l2_reg=1.0,
            ),
            "patent_vs_literature": evaluate_task_tiers(
                df_f_q,
                df_b_q,
                "patent_vs_literature",
                df_f_q["original_source_type"].isin(["Patent", "Primary_Literature"]).values,
                (df_f_q["original_source_type"] == "Patent").astype(int).values,
                seeds=ADV_SEEDS,
                include_modality=True,
                l2_reg=1.0,
            ),
        },
    }

    within_mod_labs: Dict[str, Any] = {}
    for mod in ("Small Molecule", "Antibody", "Peptide"):
        mm = (df_full_200k["modality"] == mod) & rm_full
        top20 = df_full_200k.loc[mm, "origin_lab_code"].value_counts().head(20).index.tolist()
        mk = (df_full_200k["modality"] == mod) & df_full_200k["origin_lab_code"].isin(top20)
        within_mod_labs[mod] = evaluate_task_tiers(
            df_full_200k,
            df_blind_c,
            "top50_origin_labs",
            mk.values,
            pd.Categorical(df_full_200k["origin_lab_code"], categories=top20).codes.astype(int),
            seeds=ADV_SEEDS,
            include_modality=False,
            l2_reg=1.0,
        )

    # 5. Part 3: Downstream ML Utility Preservation (TGT_-disjoint unseen targets)
    print("[5/5] Running Part 3: Downstream TGT_-Disjoint ML Utility Preservation (SM / Peptide / Antibody)...", flush=True)
    part3_ml = run_downstream_ml_utility_suite(ml_pools)

    # Compact Pareto Frontier Summary Table
    pareto_rows = []
    tier_map_ml = {
        "L0_unblinded_full": None,
        "L1_standard_omnibio_blinding": "L1_standard_omnibio_blinding",
        "L2a_assay_class_coarsening": "L2a_assay_class_coarsening",
        "L2b_assay_plus_quantized_physics": "L2b_assay_plus_quantized_physics",
        "L2b_assay_plus_quantized_physics_no_modality": "L2b_assay_plus_quantized_physics",
        "L3_wiped_metadata_lower_bound": "L3_seq_mol_only_no_assay_metadata",
    }
    for tkey, ml_key in tier_map_ml.items():
        row: Dict[str, Any] = {
            "tier": tkey,
            "full200k_origin_lab_acc": part1_tasks["top50_origin_labs"]["tiers"][tkey]["accuracy"]["mean_3seed"],
            "full200k_origin_lab_macro_f1": part1_tasks["top50_origin_labs"]["tiers"][tkey]["macro_f1"]["mean_3seed"],
            "full200k_origin_lab_nmi": part1_tasks["top50_origin_labs"]["tiers"][tkey]["nmi"]["mean_3seed"],
            "full200k_origin_lab_max_mi": part1_tasks["top50_origin_labs"]["tiers"][tkey]["feature_mutual_info_nats"]["max_feature_mi_mean"],
            "full200k_target_acc": part1_tasks["top50_antigen_targets"]["tiers"][tkey]["accuracy"]["mean_3seed"],
            "full200k_target_macro_f1": part1_tasks["top50_antigen_targets"]["tiers"][tkey]["macro_f1"]["mean_3seed"],
            "full200k_target_nmi": part1_tasks["top50_antigen_targets"]["tiers"][tkey]["nmi"]["mean_3seed"],
            "full200k_patent_acc": part1_tasks["patent_vs_literature"]["tiers"][tkey]["accuracy"]["mean_3seed"],
            "full200k_patent_nmi": part1_tasks["patent_vs_literature"]["tiers"][tkey]["nmi"]["mean_3seed"],
            "quant67k_origin_lab_acc": quant_tasks["tasks"]["top50_origin_labs"]["tiers"][tkey]["accuracy"]["mean_3seed"],
            "quant67k_origin_lab_macro_f1": quant_tasks["tasks"]["top50_origin_labs"]["tiers"][tkey]["macro_f1"]["mean_3seed"],
            "quant67k_target_acc": quant_tasks["tasks"]["top50_antigen_targets"]["tiers"][tkey]["accuracy"]["mean_3seed"],
            "quant67k_patent_nmi": quant_tasks["tasks"]["patent_vs_literature"]["tiers"][tkey]["nmi"]["mean_3seed"],
            "cluster_split_ARI": 1.0,
            "cluster_split_NMI": 1.0,
        }
        if tkey in within_mod_labs["Peptide"]["tiers"]:
            row["within_mod_peptide_lab_acc"] = within_mod_labs["Peptide"]["tiers"][tkey]["accuracy"]["mean_3seed"]
            row["within_mod_peptide_lab_nmi"] = within_mod_labs["Peptide"]["tiers"][tkey]["nmi"]["mean_3seed"]
            row["within_mod_antibody_lab_acc"] = within_mod_labs["Antibody"]["tiers"][tkey]["accuracy"]["mean_3seed"]
            row["within_mod_antibody_lab_macro_f1"] = within_mod_labs["Antibody"]["tiers"][tkey]["macro_f1"]["mean_3seed"]
            row["within_mod_sm_lab_macro_f1"] = within_mod_labs["Small Molecule"]["tiers"][tkey]["macro_f1"]["mean_3seed"]
        if ml_key is not None:
            ms = part3_ml["three_modality_macro_summary"][ml_key]
            row["downstream_ml_macro_spearman"] = ms["macro_spearman_ens"]
            row["downstream_ml_macro_rmse"] = ms["macro_rmse_ens"]
            row["downstream_ml_spearman_retention_pct_vs_L1"] = ms["spearman_retention_pct_vs_L1"]
        pareto_rows.append(row)

    payload = {
        "generated_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "experiment_config": {
            "sample_size": SAMPLE_N,
            "sample_seed": SAMPLE_SEED,
            "sample_modality_distribution": {str(k): int(v) for k, v in df_full_200k["modality"].value_counts().items()},
            "adversary_seeds": ADV_SEEDS,
            "downstream_ml_seeds": ML_SEEDS,
            "n_bootstrap": N_BOOT,
            "adversary_model": "HistGradientBoostingClassifier(max_iter=120, max_depth=8, lr=0.08, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=1.0)",
            "downstream_ml_model": "HistGradientBoostingRegressor(max_iter=120, max_depth=7, lr=0.07, min_samples_leaf=15, l2_regularization=1.0)",
        },
        "exp3_exact_parity_check": exp3_parity,
        "coarsening_policy_audit": coarsening_audit,
        "part_1_adversarial_reid_full_200k": {
            "sample_size": SAMPLE_N,
            "tasks": part1_tasks,
        },
        "part_2_quantitative_and_within_modality_reid": {
            "quantitative_pAffinity_cohort": quant_tasks,
            "within_modality_top20_origin_labs": within_mod_labs,
        },
        "part_3_downstream_ml_utility_preservation": part3_ml,
        "part_4_pareto_frontier_summary": pareto_rows,
    }

    nan_issues = verify_no_nans(payload)
    assert len(nan_issues) == 0, f"NaN/Inf detected in JSON payload: {nan_issues[:10]}"

    OUT_JSON.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=lambda x: int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else str(x),
        ),
        encoding="utf-8",
    )

    print(f"\n=== EXP 3B COMPLETE in {time.time() - t0:.1f}s | Zero NaNs verified ===", flush=True)
    print(f"Saved: {OUT_JSON} ({OUT_JSON.stat().st_size:,d} B)", flush=True)
    print("\n--- COMPACT PARETO FRONTIER SUMMARY ---", flush=True)
    for r in pareto_rows:
        ml_str = (
            f"ML_rho={r['downstream_ml_macro_spearman']:.4f} ({r['downstream_ml_spearman_retention_pct_vs_L1']:.1f}%)"
            if "downstream_ml_macro_spearman" in r
            else "ML_rho=N/A (unblinded)"
        )
        print(
            f"  {r['tier']:44s} | Lab200K={r['full200k_origin_lab_acc']*100:5.2f}% (F1={r['full200k_origin_lab_macro_f1']:.3f}, NMI={r['full200k_origin_lab_nmi']:.3f}) "
            f"| Tgt200K={r['full200k_target_acc']*100:5.2f}% | PatNMI={r['full200k_patent_nmi']:.3f} | {ml_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
