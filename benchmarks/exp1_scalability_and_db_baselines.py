#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 1: OmniBio Systems Scalability, Database Engine Baselines, and Microbenchmarks.

100% REAL executed benchmarks over live OmniBio V4 data (STRICT READ-ONLY over all
existing repositories; writes ONLY scratch artifacts inside `E:\\omnibio_tmp_bench`
which are deleted immediately after completion, and final JSON to
`OmniBio_PVLDB2027_Paper/results/exp1_scalability_and_db_baselines.json`).

Sub-experiments:
  (1A) Scale-Up & DB Engine Baseline Comparison across
       N in [100_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 14_137_416]:
         - omnibio_b16       (omnibio_sys PartitionDedup B=16 + FreezeBlind, ZSTD)
         - duckdb_default    (DuckDB 2.0.1 SQL ROW_NUMBER()/QUALIFY + GROUP BY + joins)
         - duckdb_mem2gb     (DuckDB 2.0.1 SET memory_limit='2GB' out-of-core spill)
         - polars_streaming  (Polars 2.2.0 LazyFrame engine='streaming')
         - polars_eager      (Polars 2.2.0 Eager DataFrame)
         - pandas_inmem      (Pandas 2.2.3 sort_values + groupby, OOM_GUARD protected)
         - pyarrow_inmem     (PyArrow 19.0.0 naive in-memory table agg, OOM_GUARD protected)
  (1B) Bucket-Count Sensitivity: B in [1, 4, 8, 16, 32, 64] on 2,000,000 rows.
  (1C) Storage Codec & I/O Trade-offs: ZSTD-3, ZSTD-9, Snappy, Uncompressed on 2,000,000 rows.
  (1D) Incremental Frozen-Code Delta Update vs Full Rebuild:
         - 2M frozen base + live V3 delta (+15,761 rows)
         - 2M frozen base + live V4 delta (+32,155 rows)
         - FULL 14.14M live V2->V3 (+15,761 rows over live V2 frozen base)
         - FULL 14.14M live V3->V4 (+32,155 rows over live V3 frozen base)
  (1E) Parallel SmilesCanonicalizerCache (W in [1, 2, 4, 8, 16] on 200,000 real SMILES)
       & Zero-Unpack Gzip Streaming vs Naive Decompress-to-Disk (real 1.60 GB CSV.gz +
       real-row MySQL .dmp tar.gz).

Every measurement runs in an isolated subprocess monitored via psutil at 25ms polling
with an explicit OOM_GUARD (14,000 MB single-process cap or <1,024 MB host available RAM
while process >6,000 MB) so the 31.4 GB host never crashes.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parent
PKG = Path(os.environ.get("OMNIBIO_PKG_DIR", str(ROOT / "BioModal_EvoBridge_Benchmark_Package")))
DATA_DIR = Path(os.environ.get("OMNIBIO_DATA_DIR", str(PKG / "data" / "multimillion_benchmark")))
RESULTS_DIR = PAPER_DIR / "results"
OUT_JSON = RESULTS_DIR / "exp1_scalability_and_db_baselines.json"

UNIFIED_PQ = DATA_DIR / "omnibio_multimillion_unified.parquet"
LIVE_V2_UNIFIED_PQ = PKG / "upgrade_v3_google_patents" / "integration" / "backups" / "omnibio_multimillion_unified_v2_pre_gpat_backup.parquet"
LIVE_V3_UNIFIED_PQ = PKG / "upgrade_v4_google_patents_r2" / "integration" / "backups" / "omnibio_multimillion_unified_v3_pre_r2_backup.parquet"
LIVE_V2_FROZEN_DIR = PKG / "upgrade_v3_google_patents" / "integration" / "backups" / "pair_unique_mappings_pre_gpat"
LIVE_V3_FROZEN_DIR = PKG / "upgrade_v4_google_patents_r2" / "integration" / "backups" / "pair_unique_pre_r2"

LIVE_GZIP_CSV = Path(os.environ.get("OMNIBIO_GZIP_CSV", str(ROOT / "Complete_Antigen_Antibody_Peptide_Datasets" / "Antibody_and_Peptide_Antigen_Complete_Dataset.csv.gz")))

SCRATCH_ROOT = Path(os.environ.get("OMNIBIO_TMP_DIR", str(Path(tempfile.gettempdir()) / "omnibio_tmp_bench")))

if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

V3_DELTA_DATASETS = ("GP_SMALL_MOLECULE_PATENTS", "GP_V3_PEPTIDE_PATENTS", "GP_ANTIBODY_PATENTS_V3")
V4_DELTA_DATASETS = (
    "GP_R2_SM_US_EP_PATENTS",
    "GP_R2_PEPTIDE_PATENTS",
    "GP_R2_ANTIBODY_PATENTS",
    "GP_R2_SM_WO_CJK_PATENTS",
)

SCALES_1A = [100_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000, 14_137_416]
ENGINES_1A = [
    "omnibio_b16",
    "duckdb_default",
    "duckdb_mem2gb",
    "polars_streaming",
    "polars_eager",
    "pandas_inmem",
    "pyarrow_inmem",
]
BUCKETS_1B = [1, 4, 8, 16, 32, 64]
CODECS_1C = ["zstd_3", "zstd_9", "snappy", "uncompressed"]
WORKERS_1E = [1, 2, 4, 8, 16]

# Safe memory guard limits (host has 31.4 GB RAM)
OOM_RSS_LIMIT_MB = 14_000.0
OOM_HOST_AVAIL_FLOOR_MB = 1_024.0
OOM_HOST_PROC_MIN_MB = 6_000.0

R_KCAL = 1.98720425864083e-3
BINDING_THRESHOLD_NM = 10_000.0

CLEARED_COLS = (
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


# ============================================================================
# Subprocess Isolation & 25ms psutil Peak RSS / OOM_GUARD Harness
# ============================================================================

def _proc_tree_rss_mb(proc: psutil.Process) -> float:
    total = 0
    try:
        total += proc.memory_info().rss
        for ch in proc.children(recursive=True):
            try:
                total += ch.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total / (1024.0 * 1024.0)


def _kill_proc_tree(proc: psutil.Process) -> None:
    try:
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []
    for ch in children:
        try:
            ch.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        proc.kill()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def run_isolated_worker(worker_args: List[str], timeout_sec: Optional[float] = None) -> Dict[str, Any]:
    """Run a single benchmark measurement in a fresh isolated subprocess with 25ms RSS polling & OOM_GUARD."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        res_file = Path(tf.name)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--out-file", str(res_file)] + worker_args
    t_proc0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ps_proc = psutil.Process(p.pid)
    peak_rss = 0.0
    oom_triggered = False
    oom_reason = ""
    host_avail_at_oom = 0.0
    timed_out = False

    try:
        while p.poll() is None:
            rss = _proc_tree_rss_mb(ps_proc)
            if rss > peak_rss:
                peak_rss = rss
            avail_mb = psutil.virtual_memory().available / (1024.0 * 1024.0)

            if rss > OOM_RSS_LIMIT_MB:
                oom_triggered = True
                host_avail_at_oom = avail_mb
                oom_reason = f"proc_tree_rss_mb ({rss:.1f} MB) > OOM_RSS_LIMIT_MB ({OOM_RSS_LIMIT_MB:.1f} MB)"
                _kill_proc_tree(ps_proc)
                break
            if avail_mb < OOM_HOST_AVAIL_FLOOR_MB and rss > OOM_HOST_PROC_MIN_MB:
                oom_triggered = True
                host_avail_at_oom = avail_mb
                oom_reason = (
                    f"host_avail_mb ({avail_mb:.1f} MB) < {OOM_HOST_AVAIL_FLOOR_MB:.1f} MB "
                    f"while proc_tree_rss_mb={rss:.1f} MB"
                )
                _kill_proc_tree(ps_proc)
                break
            if timeout_sec is not None and (time.perf_counter() - t_proc0) > timeout_sec:
                timed_out = True
                _kill_proc_tree(ps_proc)
                break
            time.sleep(0.025)

        stdout, stderr = p.communicate(timeout=30)
        proc_wall = time.perf_counter() - t_proc0

        if oom_triggered:
            return {
                "status": "OOM_GUARD",
                "peak_rss_mb": round(peak_rss, 2),
                "elapsed_before_guard_sec": round(proc_wall, 3),
                "host_avail_mb_at_trigger": round(host_avail_at_oom, 1),
                "oom_guard_reason": oom_reason,
                "oom_guard_threshold_mb": OOM_RSS_LIMIT_MB,
            }
        if timed_out:
            return {
                "status": "TIMEOUT",
                "peak_rss_mb": round(peak_rss, 2),
                "elapsed_before_timeout_sec": round(proc_wall, 3),
            }
        if p.returncode != 0:
            # Check for Python MemoryError / Arrow capacity error / DuckDB OOM
            err_tail = (stderr or "")[-1200:]
            if any(tok in err_tail for tok in ("MemoryError", "OutOfMemoryException", "Out of Memory", "bad_alloc")):
                return {
                    "status": "OOM_ERROR",
                    "peak_rss_mb": round(peak_rss, 2),
                    "elapsed_before_error_sec": round(proc_wall, 3),
                    "error": err_tail,
                }
            return {
                "status": "ERROR",
                "returncode": p.returncode,
                "peak_rss_mb": round(peak_rss, 2),
                "elapsed_sec": round(proc_wall, 3),
                "stderr": err_tail,
                "stdout": (stdout or "")[-500:],
            }
        payload = json.loads(res_file.read_text(encoding="utf-8"))
        payload["status"] = "OK"
        payload["peak_rss_mb"] = round(max(peak_rss, float(payload.get("self_peak_rss_mb", 0.0))), 2)
        payload["subprocess_wall_sec"] = round(proc_wall, 4)
        return payload
    finally:
        res_file.unlink(missing_ok=True)


# ============================================================================
# Stratified Real Slice Materializer (Pair-Hash Preserving!)
# ============================================================================

def build_stratified_slices(slices_dir: Path, scales: List[int]) -> Dict[int, Dict[str, Any]]:
    """
    Create nested, pair-hash-stratified real Parquet slices from live
    `omnibio_multimillion_unified.parquet` so all 6 modalities AND real cross-dataset
    duplicate groups (~17.6% dup rate) are preserved identically at every scale.
    """
    import duckdb
    import pyarrow.parquet as pq

    slices_dir.mkdir(parents=True, exist_ok=True)
    total_rows = pq.ParquetFile(str(UNIFIED_PQ)).metadata.num_rows
    slice_meta: Dict[int, Dict[str, Any]] = {}
    con = duckdb.connect()
    u_pos = UNIFIED_PQ.as_posix()

    for n in scales:
        if n >= total_rows:
            slice_meta[n] = {
                "path": str(UNIFIED_PQ),
                "rows": total_rows,
                "is_live_full": True,
                "size_mb": round(UNIFIED_PQ.stat().st_size / 1e6, 2),
            }
            continue

        dst = slices_dir / f"stratified_{n}.parquet"
        if not dst.exists() or pq.ParquetFile(str(dst)).metadata.num_rows != n:
            t0 = time.perf_counter()
            frac = n / float(total_rows)
            thresh = min(1_000_000, int(frac * 1_000_000 * 1.03) + 500)
            con.execute(f"""
                COPY (
                    SELECT * EXCLUDE (_ph) FROM (
                        SELECT *,
                            (hash(concat_ws(chr(31),
                                CASE WHEN coalesce(target_sequence,'') != '' THEN target_sequence ELSE 'TID:' || coalesce(target_id,'') END,
                                coalesce(binder_representation_format,''),
                                coalesce(binder_seq_or_smiles,''),
                                coalesce(binder_chain2_seq,''),
                                coalesce(ligand_ccd,'')
                            )) % 1000000) AS _ph
                        FROM read_parquet('{u_pos}')
                    )
                    WHERE _ph < {thresh}
                    ORDER BY _ph ASC
                    LIMIT {n}
                ) TO '{dst.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
            """)
            dt = time.perf_counter() - t0
            print(f"  [Slice] Built {n:,}-row pair-hash-stratified slice in {dt:.2f}s ({dst.stat().st_size/1e6:.1f} MB)", flush=True)

        actual_rows = pq.ParquetFile(str(dst)).metadata.num_rows
        assert actual_rows == n, f"Slice row mismatch: expected {n}, got {actual_rows}"
        mods = con.execute(f"SELECT modality, CAST(COUNT(*) AS BIGINT) FROM read_parquet('{dst.as_posix()}') GROUP BY 1 ORDER BY 2 DESC").fetchall()
        slice_meta[n] = {
            "path": str(dst),
            "rows": actual_rows,
            "is_live_full": False,
            "size_mb": round(dst.stat().st_size / 1e6, 2),
            "modalities": {str(m): int(c) for m, c in mods},
        }
    con.close()
    return slice_meta


# ============================================================================
# (1A) Engine Worker Implementations (Identical Semantic Workload!)
# ============================================================================

def _worker_1a_omnibio(src_pq: Path, work_dir: Path) -> Dict[str, Any]:
    from omnibio_sys import FreezeBlindOperator, get_rss_mb

    out_dir = work_dir / "out"
    t0 = time.perf_counter()
    op5 = FreezeBlindOperator(num_buckets=16, batch_size=250_000, compression="zstd")
    outputs, drift, m = op5.full_rebuild(
        unified_parquet=src_pq,
        out_dir=out_dir,
        work_dir=work_dir / "stage_work",
    )
    wall = time.perf_counter() - t0
    dedup_m = m.extra.get("dedup_metrics", {})
    dedup_sec = float(dedup_m.get("elapsed_sec", 0.0))
    out_blind_mb = outputs["pair_unique_blinded"].stat().st_size / 1e6
    out_full_mb = outputs["pair_unique_full"].stat().st_size / 1e6
    return {
        "engine": "omnibio_b16",
        "rows_in": int(m.rows_in),
        "unique_pairs_out": int(m.rows_out),
        "wall_sec": round(wall, 4),
        "throughput_rows_per_sec": round(m.rows_in / wall, 2),
        "dedup_sec": round(dedup_sec, 4),
        "pass1_partition_sec": round(float(dedup_m.get("extra", {}).get("pass1_partition_sec", 0.0)), 4),
        "pass2_dedup_sec": round(float(dedup_m.get("extra", {}).get("pass2_dedup_sec", 0.0)), 4),
        "freeze_blind_sec": round(max(0.0, wall - dedup_sec), 4),
        "unique_targets": int(m.extra.get("unique_targets", 0)),
        "unique_sources": int(m.extra.get("unique_sources", 0)),
        "unique_origins": int(m.extra.get("unique_origins", 0)),
        "out_blinded_mb": round(out_blind_mb, 2),
        "out_full_mb": round(out_full_mb, 2),
        "self_peak_rss_mb": round(max(float(m.peak_rss_mb), get_rss_mb()), 2),
    }


def _duckdb_pipeline_sql(src_pos: str, dst_pos: str) -> str:
    """Exact 7-tuple PrecedenceLattice + geometric mean + frozen-code joins + 9-col blinding in DuckDB SQL."""
    return f"""
    COPY (
        WITH base AS (
            SELECT
                *,
                CASE WHEN coalesce(target_sequence, '') != '' THEN target_sequence ELSE 'TID:' || coalesce(target_id, '') END AS _target_key,
                concat_ws(chr(31),
                    CASE WHEN coalesce(target_sequence, '') != '' THEN target_sequence ELSE 'TID:' || coalesce(target_id, '') END,
                    coalesce(binder_representation_format, ''),
                    coalesce(binder_seq_or_smiles, ''),
                    coalesce(binder_chain2_seq, ''),
                    coalesce(ligand_ccd, '')
                ) AS _pair_key,
                CASE WHEN coalesce(original_source_type, '') = 'Unresolved_Secondary' THEN 0 ELSE 1 END AS _prov_rank,
                CASE modality
                    WHEN 'Antibody' THEN 6
                    WHEN 'Peptide' THEN 5
                    WHEN 'Protein_Binder' THEN 4
                    WHEN 'Nucleic Acid Aptamer' THEN 3
                    WHEN 'Small Molecule' THEN 2
                    WHEN 'Protein_Folding_Stability' THEN 1
                    ELSE 0
                END AS _mod_rank,
                CASE WHEN (affinity_value_nM IS NOT NULL AND isfinite(affinity_value_nM) AND affinity_value_nM > 0.0)
                       OR (delta_g_kcal_mol IS NOT NULL AND isfinite(delta_g_kcal_mol))
                     THEN 1 ELSE 0 END AS _quant_valid,
                CASE affinity_metric_type
                    WHEN 'Kd' THEN 10
                    WHEN 'Ki' THEN 9
                    WHEN 'deltaG' THEN 8
                    WHEN 'deltaG_unfolding' THEN 8
                    WHEN 'Kd/Ki' THEN 7
                    WHEN 'IC50' THEN 6
                    WHEN 'EC50' THEN 5
                    WHEN 'IC50/EC50' THEN 4
                    WHEN 'pChEMBL' THEN 3
                    WHEN 'Kd_or_Ki_or_IC50' THEN 3
                    WHEN 'Dose_Response_Censored' THEN 2
                    WHEN 'Kd_NonBinder_Censored' THEN 2
                    WHEN 'NGS_Enrichment' THEN 1
                    WHEN 'DEL_Enrichment' THEN 1
                    WHEN 'PBM_Normalized_Intensity' THEN 1
                    WHEN 'DESeq2_log2FoldChange' THEN 1
                    WHEN 'Binding_Binary' THEN 1
                    WHEN 'AlphaSeq_Below_LOD' THEN 1
                    WHEN 'CoCrystal_Complex_Binder' THEN 1
                    WHEN 'BLI_Screen_NonBinder' THEN 1
                    WHEN 'FACS_Binding_Score' THEN 1
                    WHEN 'SPR_Response_RU' THEN 1
                    WHEN 'SELEX_Enrichment_Pct' THEN 1
                    ELSE 2
                END AS _met_rank,
                CASE
                    WHEN experimental_method IN ('SPR','ITC','BLI','KinExA','MST','AUC','Tite-Seq','SORTCERY','IASP','IAFL','IARA','IAGE','SPR; ITC','BLI; SPR','GCI / KinExA / SwitchSENSE')
                      OR contains(coalesce(experimental_method,''),'SPR') OR contains(coalesce(experimental_method,''),'ITC')
                      OR contains(coalesce(experimental_method,''),'BLI') OR contains(coalesce(experimental_method,''),'KinExA')
                      OR contains(coalesce(experimental_method,''),'Tite-Seq') OR contains(coalesce(experimental_method,''),'SORTCERY')
                      OR contains(coalesce(experimental_method,''),'AUC') THEN 4
                    WHEN experimental_method IN ('FPA','RBA','AlphaSeq','AlphaSeq_Yeast_Display','TR-FRET','FRET','ELISA','ELISA_or_Neutralization_Assay','Enzymatic','Fluorescence_Titration','Fluorescence_Binding','MAGMA-Seq','NanoBRET','HTRF_Biochemical_Assay','AlphaScreen','MS_Binding','Radioligand_Binding','Radioligand Binding')
                      OR contains(coalesce(experimental_method,''),'FPA') OR contains(coalesce(experimental_method,''),'RBA')
                      OR contains(coalesce(experimental_method,''),'AlphaSeq') OR contains(coalesce(experimental_method,''),'FRET')
                      OR contains(coalesce(experimental_method,''),'ELISA') OR contains(coalesce(experimental_method,''),'Enzymatic') THEN 3
                    WHEN contains(coalesce(experimental_method,''),'Cell_Assay') OR contains(coalesce(experimental_method,''),'Biochemical')
                      OR contains(coalesce(experimental_method,''),'DEL') OR contains(coalesce(experimental_method,''),'Binding_Assay')
                      OR contains(coalesce(experimental_method,''),'Functional_Assay') THEN 2
                    ELSE 1
                END AS _meth_rank,
                CASE WHEN coalesce(normalized_ref_id, '') = '' THEN 'Unresolved_Secondary' ELSE normalized_ref_id END AS _nref_key,
                CASE WHEN coalesce(experiment_origin_lab_or_company, '') = '' THEN 'Unresolved_Secondary' ELSE experiment_origin_lab_or_company END AS _org_key
            FROM read_parquet('{src_pos}')
        ),
        winners AS (
            SELECT * FROM base
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY _pair_key
                ORDER BY _prov_rank DESC, _mod_rank DESC, _quant_valid DESC, _met_rank DESC, _meth_rank DESC, record_id ASC
            ) = 1
        ),
        pair_agg AS (
            SELECT
                b._pair_key,
                CAST(COUNT(*) AS INTEGER) AS n_merged_measurements,
                string_agg(DISTINCT b.experimental_method, '; ') AS merged_methods_summary,
                EXP(AVG(
                    CASE
                        WHEN b._prov_rank = w._prov_rank AND b._mod_rank = w._mod_rank
                         AND b._quant_valid = w._quant_valid AND b._met_rank = w._met_rank
                         AND b.affinity_value_nM IS NOT NULL AND isfinite(b.affinity_value_nM) AND b.affinity_value_nM > 0.0
                        THEN LN(b.affinity_value_nM)
                        ELSE NULL
                    END
                )) AS _gmean_nm
            FROM base b
            INNER JOIN winners w ON b._pair_key = w._pair_key
            GROUP BY b._pair_key
        ),
        deduped AS (
            SELECT
                w.*,
                a.n_merged_measurements,
                a.merged_methods_summary,
                CASE WHEN w.measurement_scope != 'Folding_Stability' AND a._gmean_nm IS NOT NULL AND isfinite(a._gmean_nm)
                     THEN a._gmean_nm ELSE w.affinity_value_nM END AS _final_nm
            FROM winners w
            INNER JOIN pair_agg a ON w._pair_key = a._pair_key
        ),
        tgt_map AS (
            SELECT _target_key, printf('TGT_%06d', ROW_NUMBER() OVER (ORDER BY cnt DESC, _target_key ASC)) AS target_code
            FROM (SELECT _target_key, SUM(n_merged_measurements) AS cnt FROM deduped GROUP BY _target_key)
        ),
        src_map AS (
            SELECT _nref_key,
                   CASE WHEN _nref_key IN ('', 'Unresolved_Secondary') THEN 'SRC_000000'
                        ELSE printf('SRC_%06d', ROW_NUMBER() OVER (PARTITION BY (_nref_key NOT IN ('', 'Unresolved_Secondary')) ORDER BY cnt DESC, _nref_key ASC))
                   END AS source_code
            FROM (SELECT _nref_key, COUNT(*) AS cnt FROM deduped GROUP BY _nref_key)
        ),
        org_map AS (
            SELECT _org_key,
                   CASE WHEN _org_key IN ('', 'Unresolved_Secondary') THEN 'ORG_000000'
                        ELSE printf('ORG_%06d', ROW_NUMBER() OVER (PARTITION BY (_org_key NOT IN ('', 'Unresolved_Secondary')) ORDER BY cnt DESC, _org_key ASC))
                   END AS origin_lab_code
            FROM (SELECT _org_key, COUNT(*) AS cnt FROM deduped GROUP BY _org_key)
        ),
        ds_map AS (
            SELECT dataset_id, printf('DS_%03d', ROW_NUMBER() OVER (ORDER BY dataset_id ASC)) AS dataset_code
            FROM (SELECT DISTINCT dataset_id FROM deduped)
        )
        SELECT
            printf('OB2P_%08d', ROW_NUMBER() OVER () - 1) AS record_id,
            dm.dataset_code AS dataset_id,
            d.modality,
            d.binder_format,
            d.ligand_or_binder_type,
            '' AS platform_or_assay,
            d.experimental_method,
            d.measurement_scope,
            d.affinity_metric_type,
            d._final_nm AS affinity_value_nM,
            CASE WHEN d.measurement_scope != 'Folding_Stability' AND d._final_nm IS NOT NULL AND isfinite(d._final_nm) AND d._final_nm > 0.0
                 THEN 9.0 - LOG10(d._final_nm) ELSE d.pAffinity END AS pAffinity,
            CASE WHEN d.measurement_scope != 'Folding_Stability' AND d._final_nm IS NOT NULL AND isfinite(d._final_nm) AND d._final_nm > 0.0
                 THEN {R_KCAL} * (CASE WHEN d.assay_temperature_C IS NOT NULL AND isfinite(d.assay_temperature_C) THEN 273.15 + d.assay_temperature_C ELSE 298.15 END) * LN(d._final_nm * 1e-9)
                 ELSE d.delta_g_kcal_mol END AS delta_g_kcal_mol,
            d.enrichment_score,
            d.assay_temperature_C,
            '' AS assay_conditions_or_replicate,
            d.binder_seq_or_smiles,
            d.binder_chain2_seq,
            d.ligand_ccd,
            d.binder_representation_format,
            CASE WHEN regexp_matches(coalesce(d.cdr_or_core_motif,''), '(?i)\\.pdb') THEN '' ELSE d.cdr_or_core_motif END AS cdr_or_core_motif,
            tm.target_code AS target_id,
            tm.target_code AS target_name,
            d.target_sequence,
            '' AS target_pdb_id,
            '' AS target_uniprot_id,
            d.original_source_type,
            sm.source_code AS original_reference_id,
            sm.source_code AS normalized_ref_id,
            om.origin_lab_code AS experiment_origin_lab_or_company,
            '' AS original_title_or_patent_title,
            '' AS open_access_source_url,
            '' AS source_citation,
            '' AS source_location,
            '' AS aggregator_source,
            CASE WHEN d.measurement_scope != 'Folding_Stability' AND d._final_nm IS NOT NULL AND isfinite(d._final_nm) AND d._final_nm > 0.0 AND d.binding_label != -1
                 THEN CAST(CASE WHEN d._final_nm < {BINDING_THRESHOLD_NM} THEN 1 ELSE 0 END AS INTEGER)
                 ELSE d.binding_label END AS binding_label,
            CASE WHEN d.measurement_scope != 'Folding_Stability' AND d._final_nm IS NOT NULL AND isfinite(d._final_nm) AND d._final_nm > 0.0 AND d.binding_label != -1
                 THEN (d._final_nm >= {BINDING_THRESHOLD_NM})
                 ELSE d.is_nonspecific END AS is_nonspecific,
            d.split,
            d.seq_or_smiles,
            sm.source_code AS doi_or_pmid,
            tm.target_code,
            sm.source_code,
            om.origin_lab_code,
            d.n_merged_measurements,
            d.merged_methods_summary
        FROM deduped d
        LEFT JOIN tgt_map tm ON d._target_key = tm._target_key
        LEFT JOIN src_map sm ON d._nref_key = sm._nref_key
        LEFT JOIN org_map om ON d._org_key = om._org_key
        LEFT JOIN ds_map dm ON d.dataset_id = dm.dataset_id
    ) TO '{dst_pos}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """


def _worker_1a_duckdb(src_pq: Path, work_dir: Path, mem_limit: Optional[str]) -> Dict[str, Any]:
    import duckdb
    import pyarrow.parquet as pq

    rows_in = pq.ParquetFile(str(src_pq)).metadata.num_rows
    dst_pq = work_dir / "duckdb_blinded.parquet"
    spill_dir = work_dir / "duckdb_spill"
    spill_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    con = duckdb.connect()
    if mem_limit is not None:
        con.execute(f"SET memory_limit='{mem_limit}';")
        con.execute(f"SET temp_directory='{spill_dir.as_posix()}';")
        con.execute("SET max_temp_directory_size='80GB';")
        con.execute("SET preserve_insertion_order=false;")
    con.execute(_duckdb_pipeline_sql(src_pq.as_posix(), dst_pq.as_posix()))
    con.close()
    wall = time.perf_counter() - t0

    rows_out = pq.ParquetFile(str(dst_pq)).metadata.num_rows
    self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {
        "engine": "duckdb_mem2gb" if mem_limit else "duckdb_default",
        "memory_limit": mem_limit or "default",
        "rows_in": int(rows_in),
        "unique_pairs_out": int(rows_out),
        "wall_sec": round(wall, 4),
        "throughput_rows_per_sec": round(rows_in / wall, 2),
        "out_blinded_mb": round(dst_pq.stat().st_size / 1e6, 2),
        "self_peak_rss_mb": round(self_rss, 2),
    }


def _polars_build_exprs():
    import polars as pl
    from omnibio_sys.data_model import HIGH_TIER_METHODS, METRIC_PRIORITY, MID_TIER_METHODS, MODALITY_PRIORITY

    tseq = pl.col("target_sequence").fill_null("")
    tid = pl.col("target_id").fill_null("")
    tkey = pl.when(tseq != "").then(tseq).otherwise(pl.lit("TID:") + tid).alias("_target_key")
    pkey = pl.concat_str(
        [
            pl.when(tseq != "").then(tseq).otherwise(pl.lit("TID:") + tid),
            pl.col("binder_representation_format").fill_null(""),
            pl.col("binder_seq_or_smiles").fill_null(""),
            pl.col("binder_chain2_seq").fill_null(""),
            pl.col("ligand_ccd").fill_null(""),
        ],
        separator="\x1f",
    ).alias("_pair_key")

    prov_rank = pl.when(pl.col("original_source_type").fill_null("") == "Unresolved_Secondary").then(0).otherwise(1).cast(pl.Int8).alias("_prov_rank")
    mod_rank = pl.col("modality").fill_null("").replace_strict(MODALITY_PRIORITY, default=0, return_dtype=pl.Int8).alias("_mod_rank")
    quant_valid = (
        pl.when(
            (pl.col("affinity_value_nM").is_not_null() & pl.col("affinity_value_nM").is_finite() & (pl.col("affinity_value_nM") > 0.0))
            | (pl.col("delta_g_kcal_mol").is_not_null() & pl.col("delta_g_kcal_mol").is_finite())
        ).then(1).otherwise(0).cast(pl.Int8).alias("_quant_valid")
    )
    met_rank = pl.col("affinity_metric_type").fill_null("").replace_strict(METRIC_PRIORITY, default=2, return_dtype=pl.Int8).alias("_met_rank")

    em = pl.col("experimental_method").fill_null("")
    meth_rank = (
        pl.when(
            em.is_in(list(HIGH_TIER_METHODS))
            | em.str.contains("SPR|ITC|BLI|KinExA|Tite-Seq|SORTCERY|AUC")
        ).then(4)
        .when(
            em.is_in(list(MID_TIER_METHODS))
            | em.str.contains("FPA|RBA|AlphaSeq|FRET|ELISA|Enzymatic")
        ).then(3)
        .when(em.str.contains("Cell_Assay|Biochemical|DEL|Binding_Assay|Functional_Assay")).then(2)
        .otherwise(1)
        .cast(pl.Int8)
        .alias("_meth_rank")
    )
    nref_key = pl.when(pl.col("normalized_ref_id").fill_null("") == "").then(pl.lit("Unresolved_Secondary")).otherwise(pl.col("normalized_ref_id").fill_null("")).alias("_nref_key")
    org_key = pl.when(pl.col("experiment_origin_lab_or_company").fill_null("") == "").then(pl.lit("Unresolved_Secondary")).otherwise(pl.col("experiment_origin_lab_or_company").fill_null("")).alias("_org_key")
    log_nm = pl.when(
        pl.col("affinity_value_nM").is_not_null() & pl.col("affinity_value_nM").is_finite() & (pl.col("affinity_value_nM") > 0.0)
    ).then(pl.col("affinity_value_nM").log()).otherwise(None).alias("_log_nm")

    return [tkey, pkey, prov_rank, mod_rank, quant_valid, met_rank, meth_rank, nref_key, org_key, log_nm]


def _worker_1a_polars(src_pq: Path, work_dir: Path, streaming: bool) -> Dict[str, Any]:
    import polars as pl
    import pyarrow.parquet as pq

    rows_in = pq.ParquetFile(str(src_pq)).metadata.num_rows
    dst_pq = work_dir / f"polars_{'streaming' if streaming else 'eager'}_blinded.parquet"

    t0 = time.perf_counter()
    exprs = _polars_build_exprs()

    if streaming:
        base = pl.scan_parquet(str(src_pq)).with_columns(exprs)
        sorted_lf = base.sort(
            ["_pair_key", "_prov_rank", "_mod_rank", "_quant_valid", "_met_rank", "_meth_rank", "record_id"],
            descending=[False, True, True, True, True, True, False],
        )
        winners = sorted_lf.unique(subset=["_pair_key"], keep="first")
        # Compute group count, distinct methods, and same-top-tier geometric mean
        tier_ref = winners.select(["_pair_key", "_prov_rank", "_mod_rank", "_quant_valid", "_met_rank"]).rename({
            "_prov_rank": "_w_prov", "_mod_rank": "_w_mod", "_quant_valid": "_w_qv", "_met_rank": "_w_met"
        })
        pair_agg = (
            base.select(["_pair_key", "_prov_rank", "_mod_rank", "_quant_valid", "_met_rank", "experimental_method", "_log_nm"])
            .join(tier_ref, on="_pair_key", how="inner")
            .with_columns(
                pl.when(
                    (pl.col("_prov_rank") == pl.col("_w_prov"))
                    & (pl.col("_mod_rank") == pl.col("_w_mod"))
                    & (pl.col("_quant_valid") == pl.col("_w_qv"))
                    & (pl.col("_met_rank") == pl.col("_w_met"))
                ).then(pl.col("_log_nm")).otherwise(None).alias("_peer_log_nm")
            )
            .group_by("_pair_key")
            .agg([
                pl.len().cast(pl.Int32).alias("n_merged_measurements"),
                pl.col("experimental_method").fill_null("").unique().str.join("; ").alias("merged_methods_summary"),
                pl.col("_peer_log_nm").mean().exp().alias("_gmean_nm"),
            ])
        )
        dedup = winners.join(pair_agg, on="_pair_key", how="inner").collect(engine="streaming")
    else:
        base = pl.read_parquet(str(src_pq)).with_columns(exprs)
        sorted_df = base.sort(
            ["_pair_key", "_prov_rank", "_mod_rank", "_quant_valid", "_met_rank", "_meth_rank", "record_id"],
            descending=[False, True, True, True, True, True, False],
        )
        winners = sorted_df.unique(subset=["_pair_key"], keep="first")
        tier_ref = winners.select(["_pair_key", "_prov_rank", "_mod_rank", "_quant_valid", "_met_rank"]).rename({
            "_prov_rank": "_w_prov", "_mod_rank": "_w_mod", "_quant_valid": "_w_qv", "_met_rank": "_w_met"
        })
        pair_agg = (
            base.select(["_pair_key", "_prov_rank", "_mod_rank", "_quant_valid", "_met_rank", "experimental_method", "_log_nm"])
            .join(tier_ref, on="_pair_key", how="inner")
            .with_columns(
                pl.when(
                    (pl.col("_prov_rank") == pl.col("_w_prov"))
                    & (pl.col("_mod_rank") == pl.col("_w_mod"))
                    & (pl.col("_quant_valid") == pl.col("_w_qv"))
                    & (pl.col("_met_rank") == pl.col("_w_met"))
                ).then(pl.col("_log_nm")).otherwise(None).alias("_peer_log_nm")
            )
            .group_by("_pair_key")
            .agg([
                pl.len().cast(pl.Int32).alias("n_merged_measurements"),
                pl.col("experimental_method").fill_null("").unique().str.join("; ").alias("merged_methods_summary"),
                pl.col("_peer_log_nm").mean().exp().alias("_gmean_nm"),
            ])
        )
        dedup = winners.join(pair_agg, on="_pair_key", how="inner")
        del base, sorted_df, winners, tier_ref, pair_agg

    # Recompute thermodynamics + assign frozen bijective codes + 9-col blinding
    is_nonfold_gm = (pl.col("measurement_scope") != "Folding_Stability") & pl.col("_gmean_nm").is_not_null() & pl.col("_gmean_nm").is_finite() & (pl.col("_gmean_nm") > 0.0)
    final_nm = pl.when(is_nonfold_gm).then(pl.col("_gmean_nm")).otherwise(pl.col("affinity_value_nM"))
    t_k = pl.when(pl.col("assay_temperature_C").is_not_null() & pl.col("assay_temperature_C").is_finite()).then(273.15 + pl.col("assay_temperature_C")).otherwise(298.15)

    tgt_map = (
        dedup.group_by("_target_key").agg(pl.col("n_merged_measurements").sum().alias("cnt"))
        .sort(["cnt", "_target_key"], descending=[True, False])
        .with_row_index("_idx", offset=1)
        .with_columns((pl.lit("TGT_") + pl.col("_idx").cast(pl.Utf8).str.zfill(6)).alias("target_code"))
        .select(["_target_key", "target_code"])
    )
    src_res = (
        dedup.filter(~pl.col("_nref_key").is_in(["", "Unresolved_Secondary"]))
        .group_by("_nref_key").agg(pl.len().alias("cnt"))
        .sort(["cnt", "_nref_key"], descending=[True, False])
        .with_row_index("_idx", offset=1)
        .with_columns((pl.lit("SRC_") + pl.col("_idx").cast(pl.Utf8).str.zfill(6)).alias("source_code"))
        .select(["_nref_key", "source_code"])
    )
    org_res = (
        dedup.filter(~pl.col("_org_key").is_in(["", "Unresolved_Secondary"]))
        .group_by("_org_key").agg(pl.len().alias("cnt"))
        .sort(["cnt", "_org_key"], descending=[True, False])
        .with_row_index("_idx", offset=1)
        .with_columns((pl.lit("ORG_") + pl.col("_idx").cast(pl.Utf8).str.zfill(6)).alias("origin_lab_code"))
        .select(["_org_key", "origin_lab_code"])
    )
    ds_map = (
        dedup.select("dataset_id").unique().sort("dataset_id")
        .with_row_index("_idx", offset=1)
        .with_columns((pl.lit("DS_") + pl.col("_idx").cast(pl.Utf8).str.zfill(3)).alias("_dataset_code"))
    )

    out_df = (
        dedup
        .join(tgt_map, on="_target_key", how="left")
        .join(src_res, on="_nref_key", how="left")
        .join(org_res, on="_org_key", how="left")
        .join(ds_map, on="dataset_id", how="left")
        .with_row_index("_row_i", offset=0)
        .with_columns([
            (pl.lit("OB2P_") + pl.col("_row_i").cast(pl.Utf8).str.zfill(8)).alias("record_id"),
            pl.col("_dataset_code").fill_null("DS_000").alias("dataset_id"),
            pl.col("source_code").fill_null("SRC_000000").alias("source_code"),
            pl.col("origin_lab_code").fill_null("ORG_000000").alias("origin_lab_code"),
            final_nm.alias("affinity_value_nM"),
            pl.when(is_nonfold_gm).then(9.0 - pl.col("_gmean_nm").log10()).otherwise(pl.col("pAffinity")).alias("pAffinity"),
            pl.when(is_nonfold_gm).then(pl.lit(R_KCAL) * t_k * (pl.col("_gmean_nm") * 1e-9).log()).otherwise(pl.col("delta_g_kcal_mol")).alias("delta_g_kcal_mol"),
            pl.col("target_code").alias("target_id"),
            pl.col("target_code").alias("target_name"),
            pl.col("source_code").fill_null("SRC_000000").alias("original_reference_id"),
            pl.col("source_code").fill_null("SRC_000000").alias("normalized_ref_id"),
            pl.col("source_code").fill_null("SRC_000000").alias("doi_or_pmid"),
            pl.col("origin_lab_code").fill_null("ORG_000000").alias("experiment_origin_lab_or_company"),
            pl.when(pl.col("cdr_or_core_motif").fill_null("").str.contains(r"(?i)\.pdb")).then(pl.lit("")).otherwise(pl.col("cdr_or_core_motif")).alias("cdr_or_core_motif"),
            *[pl.lit("").alias(c) for c in CLEARED_COLS],
        ])
        .drop([
            "_target_key", "_pair_key", "_prov_rank", "_mod_rank", "_quant_valid",
            "_met_rank", "_meth_rank", "_nref_key", "_org_key", "_log_nm",
            "_gmean_nm", "_dataset_code", "_row_i",
        ])
    )
    out_df.write_parquet(str(dst_pq), compression="zstd")
    rows_out = out_df.height
    wall = time.perf_counter() - t0
    self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {
        "engine": "polars_streaming" if streaming else "polars_eager",
        "rows_in": int(rows_in),
        "unique_pairs_out": int(rows_out),
        "wall_sec": round(wall, 4),
        "throughput_rows_per_sec": round(rows_in / wall, 2),
        "out_blinded_mb": round(dst_pq.stat().st_size / 1e6, 2),
        "self_peak_rss_mb": round(self_rss, 2),
    }


def _worker_1a_pandas(src_pq: Path, work_dir: Path) -> Dict[str, Any]:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from omnibio_sys.data_model import (
        DEFAULT_BLINDING_POLICY,
        PAIR_UNIQUE_ARROW_SCHEMA,
        PAIR_UNIQUE_COLUMNS,
        PrecedenceLattice,
    )

    dst_pq = work_dir / "pandas_blinded.parquet"
    t0 = time.perf_counter()
    df = pd.read_parquet(src_pq)
    rows_in = len(df)

    tseq = df["target_sequence"].fillna("").astype(str)
    tid = df["target_id"].fillna("").astype(str)
    tkey = np.where(tseq.to_numpy() != "", tseq.to_numpy(), "TID:" + tid.to_numpy())
    df["_target_key"] = tkey
    df["_pair_key"] = (
        pd.Series(tkey, index=df.index)
        + "\x1f" + df["binder_representation_format"].fillna("").astype(str)
        + "\x1f" + df["binder_seq_or_smiles"].fillna("").astype(str)
        + "\x1f" + df["binder_chain2_seq"].fillna("").astype(str)
        + "\x1f" + df["ligand_ccd"].fillna("").astype(str)
    )

    lat = PrecedenceLattice()
    work = lat.attach_and_sort(df, group_col="_pair_key")
    del df

    # Group aggregation + winner selection in Pandas
    winners = work.drop_duplicates(subset=["_pair_key"], keep="first").copy()
    grp_sizes = work.groupby("_pair_key", sort=False).size()
    winners["n_merged_measurements"] = winners["_pair_key"].map(grp_sizes).astype(np.int32)

    # Distinct experimental_method summary
    meth_s = work.groupby("_pair_key", sort=False)["experimental_method"].agg(
        lambda s: "; ".join(dict.fromkeys(x for x in s.fillna("").astype(str) if x))
    )
    winners["merged_methods_summary"] = winners["_pair_key"].map(meth_s).fillna("").astype(str)

    # Same-top-tier geometric mean
    tier_cols = ["_prov_rank", "_mod_rank", "_quant_valid", "_met_rank"]
    w_tiers = winners[["_pair_key"] + tier_cols].rename(columns={c: f"_w{c}" for c in tier_cols})
    nm_arr = work["affinity_value_nM"].to_numpy(dtype=np.float64)
    valid_nm = np.isfinite(nm_arr) & (nm_arr > 0.0)
    sub_v = work.loc[valid_nm, ["_pair_key"] + tier_cols + ["affinity_value_nM"]].merge(w_tiers, on="_pair_key", how="inner")
    same_tier = (
        (sub_v["_prov_rank"] == sub_v["_w_prov_rank"])
        & (sub_v["_mod_rank"] == sub_v["_w_mod_rank"])
        & (sub_v["_quant_valid"] == sub_v["_w_quant_valid"])
        & (sub_v["_met_rank"] == sub_v["_w_met_rank"])
    )
    sub_v = sub_v.loc[same_tier]
    if not sub_v.empty:
        sub_v["_log_nm"] = np.log(sub_v["affinity_value_nM"].to_numpy(dtype=np.float64))
        gmean_map = np.exp(sub_v.groupby("_pair_key", sort=False)["_log_nm"].mean())
        gm_vals = winners["_pair_key"].map(gmean_map).to_numpy(dtype=np.float64)
        nonfold = (winners["measurement_scope"].to_numpy() != "Folding_Stability") & np.isfinite(gm_vals) & (gm_vals > 0.0)
        winners.loc[nonfold, "affinity_value_nM"] = gm_vals[nonfold]
        winners.loc[nonfold, "pAffinity"] = 9.0 - np.log10(gm_vals[nonfold])
        t_c = winners.loc[nonfold, "assay_temperature_C"].to_numpy(dtype=np.float64)
        t_k = np.where(np.isfinite(t_c), 273.15 + t_c, 298.15)
        winners.loc[nonfold, "delta_g_kcal_mol"] = R_KCAL * t_k * np.log(gm_vals[nonfold] * 1e-9)
    del work, sub_v, w_tiers

    # Assign TGT_, SRC_, ORG_, DS_ codes
    tgt_order = winners.groupby("_target_key", sort=False)["n_merged_measurements"].sum().sort_values(ascending=False)
    tkey_to_code = {k: f"TGT_{i+1:06d}" for i, k in enumerate(tgt_order.index)}
    nref_s = winners["normalized_ref_id"].fillna("").astype(str).replace("", "Unresolved_Secondary")
    src_counts = nref_s[nref_s != "Unresolved_Secondary"].value_counts()
    src_to_code = {k: f"SRC_{i+1:06d}" for i, k in enumerate(src_counts.index)}
    src_to_code["Unresolved_Secondary"] = "SRC_000000"
    org_s = winners["experiment_origin_lab_or_company"].fillna("").astype(str).replace("", "Unresolved_Secondary")
    org_counts = org_s[org_s != "Unresolved_Secondary"].value_counts()
    org_to_code = {k: f"ORG_{i+1:06d}" for i, k in enumerate(org_counts.index)}
    org_to_code["Unresolved_Secondary"] = "ORG_000000"
    ds_keys = sorted(winners["dataset_id"].fillna("").astype(str).unique())
    ds_to_code = {k: f"DS_{i+1:03d}" for i, k in enumerate(ds_keys)}

    winners["target_code"] = winners["_target_key"].map(tkey_to_code)
    winners["source_code"] = nref_s.map(src_to_code).fillna("SRC_000000")
    winners["origin_lab_code"] = org_s.map(org_to_code).fillna("ORG_000000")
    winners = winners[PAIR_UNIQUE_COLUMNS].reset_index(drop=True)
    blind_df = DEFAULT_BLINDING_POLICY.apply(winners, ds_to_code=ds_to_code, start_idx=0)[PAIR_UNIQUE_COLUMNS]
    pq.write_table(pa.Table.from_pandas(blind_df, schema=PAIR_UNIQUE_ARROW_SCHEMA, preserve_index=False), str(dst_pq), compression="zstd")
    rows_out = len(blind_df)
    wall = time.perf_counter() - t0
    self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {
        "engine": "pandas_inmem",
        "rows_in": int(rows_in),
        "unique_pairs_out": int(rows_out),
        "wall_sec": round(wall, 4),
        "throughput_rows_per_sec": round(rows_in / wall, 2),
        "out_blinded_mb": round(dst_pq.stat().st_size / 1e6, 2),
        "self_peak_rss_mb": round(self_rss, 2),
    }


def _worker_1a_pyarrow(src_pq: Path, work_dir: Path) -> Dict[str, Any]:
    """Native PyArrow 19 single-pass in-memory Table sort + group_by + join + blinding."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from omnibio_sys.data_model import HIGH_TIER_METHODS, MID_TIER_METHODS

    dst_pq = work_dir / "pyarrow_blinded.parquet"
    t0 = time.perf_counter()
    tbl = pq.read_table(str(src_pq))
    rows_in = tbl.num_rows

    tseq = pc.coalesce(tbl["target_sequence"], "")
    tid = pc.coalesce(tbl["target_id"], "")
    tkey = pc.if_else(pc.greater(pc.utf8_length(tseq), 0), tseq, pc.binary_join_element_wise("TID:", tid, ""))
    pkey = pc.binary_join_element_wise(
        tkey,
        pc.coalesce(tbl["binder_representation_format"], ""),
        pc.coalesce(tbl["binder_seq_or_smiles"], ""),
        pc.coalesce(tbl["binder_chain2_seq"], ""),
        pc.coalesce(tbl["ligand_ccd"], ""),
        "\x1f",
    )

    prov_rank = pc.if_else(pc.equal(pc.coalesce(tbl["original_source_type"], ""), "Unresolved_Secondary"), pa.scalar(0, pa.int8()), pa.scalar(1, pa.int8()))
    mod = pc.coalesce(tbl["modality"], "")
    mod_rank = pc.case_when(
        pc.make_struct(
            pc.equal(mod, "Antibody"),
            pc.equal(mod, "Peptide"),
            pc.equal(mod, "Protein_Binder"),
            pc.equal(mod, "Nucleic Acid Aptamer"),
            pc.equal(mod, "Small Molecule"),
            pc.equal(mod, "Protein_Folding_Stability"),
        ),
        pa.scalar(6, pa.int8()), pa.scalar(5, pa.int8()), pa.scalar(4, pa.int8()),
        pa.scalar(3, pa.int8()), pa.scalar(2, pa.int8()), pa.scalar(1, pa.int8()), pa.scalar(0, pa.int8()),
    )

    nm = tbl["affinity_value_nM"]
    dg = tbl["delta_g_kcal_mol"]
    nm_ok = pc.and_kleene(pc.is_finite(nm), pc.greater(nm, 0.0))
    quant_valid = pc.if_else(pc.or_kleene(nm_ok, pc.is_finite(dg)), pa.scalar(1, pa.int8()), pa.scalar(0, pa.int8()))

    mt = pc.coalesce(tbl["affinity_metric_type"], "")
    met_rank = pc.case_when(
        pc.make_struct(
            pc.equal(mt, "Kd"),
            pc.equal(mt, "Ki"),
            pc.is_in(mt, value_set=pa.array(["deltaG", "deltaG_unfolding"])),
            pc.equal(mt, "Kd/Ki"),
            pc.equal(mt, "IC50"),
            pc.equal(mt, "EC50"),
            pc.equal(mt, "IC50/EC50"),
            pc.is_in(mt, value_set=pa.array(["pChEMBL", "Kd_or_Ki_or_IC50"])),
            pc.is_in(mt, value_set=pa.array([
                "NGS_Enrichment", "DEL_Enrichment", "PBM_Normalized_Intensity",
                "DESeq2_log2FoldChange", "Binding_Binary", "AlphaSeq_Below_LOD",
                "CoCrystal_Complex_Binder", "BLI_Screen_NonBinder", "FACS_Binding_Score",
                "SPR_Response_RU", "SELEX_Enrichment_Pct",
            ])),
        ),
        pa.scalar(10, pa.int8()), pa.scalar(9, pa.int8()), pa.scalar(8, pa.int8()),
        pa.scalar(7, pa.int8()), pa.scalar(6, pa.int8()), pa.scalar(5, pa.int8()),
        pa.scalar(4, pa.int8()), pa.scalar(3, pa.int8()), pa.scalar(1, pa.int8()), pa.scalar(2, pa.int8()),
    )

    em = pc.coalesce(tbl["experimental_method"], "")
    meth_rank = pc.case_when(
        pc.make_struct(
            pc.or_kleene(pc.is_in(em, value_set=pa.array(list(HIGH_TIER_METHODS))), pc.match_substring_regex(em, "SPR|ITC|BLI|KinExA|Tite-Seq|SORTCERY|AUC")),
            pc.or_kleene(pc.is_in(em, value_set=pa.array(list(MID_TIER_METHODS))), pc.match_substring_regex(em, "FPA|RBA|AlphaSeq|FRET|ELISA|Enzymatic")),
            pc.match_substring_regex(em, "Cell_Assay|Biochemical|DEL|Binding_Assay|Functional_Assay"),
        ),
        pa.scalar(4, pa.int8()), pa.scalar(3, pa.int8()), pa.scalar(2, pa.int8()), pa.scalar(1, pa.int8()),
    )

    log_nm = pc.if_else(nm_ok, pc.ln(pc.if_else(nm_ok, nm, pa.scalar(1.0, pa.float64()))), pa.scalar(None, pa.float64()))
    nref_k = pc.if_else(pc.equal(pc.coalesce(tbl["normalized_ref_id"], ""), ""), "Unresolved_Secondary", pc.coalesce(tbl["normalized_ref_id"], ""))
    org_k = pc.if_else(pc.equal(pc.coalesce(tbl["experiment_origin_lab_or_company"], ""), ""), "Unresolved_Secondary", pc.coalesce(tbl["experiment_origin_lab_or_company"], ""))

    tbl = (
        tbl.append_column("_target_key", tkey)
        .append_column("_pair_key", pkey)
        .append_column("_prov_rank", prov_rank)
        .append_column("_mod_rank", mod_rank)
        .append_column("_quant_valid", quant_valid)
        .append_column("_met_rank", met_rank)
        .append_column("_meth_rank", meth_rank)
        .append_column("_log_nm", log_nm)
        .append_column("_nref_key", nref_k)
        .append_column("_org_key", org_k)
    )

    sort_idx = pc.sort_indices(
        tbl,
        sort_keys=[
            ("_pair_key", "ascending"),
            ("_prov_rank", "descending"),
            ("_mod_rank", "descending"),
            ("_quant_valid", "descending"),
            ("_met_rank", "descending"),
            ("_meth_rank", "descending"),
            ("record_id", "ascending"),
        ],
    )
    tbl = tbl.take(sort_idx)
    del sort_idx

    pk_col = tbl["_pair_key"].combine_chunks()
    if rows_in > 1:
        diff = pc.not_equal(pk_col.slice(1), pk_col.slice(0, rows_in - 1))
        first_mask = pa.concat_arrays([pa.array([True]), diff])
    else:
        first_mask = pa.array([True] * rows_in)
    winners = tbl.filter(first_mask)

    agg = tbl.group_by("_pair_key").aggregate([
        ("record_id", "count"),
        ("experimental_method", "count_distinct"),
        ("_log_nm", "mean"),
    ])
    del tbl
    dedup = winners.join(agg, keys="_pair_key", join_type="inner")
    del winners, agg

    n_out = dedup.num_rows
    gmean_nm = pc.exp(dedup["_log_nm_mean"])
    nonfold_gm = pc.and_kleene(
        pc.not_equal(dedup["measurement_scope"], "Folding_Stability"),
        pc.and_kleene(pc.is_finite(gmean_nm), pc.greater(gmean_nm, 0.0)),
    )
    final_nm = pc.if_else(nonfold_gm, gmean_nm, dedup["affinity_value_nM"])
    safe_nm = pc.if_else(nonfold_gm, gmean_nm, pa.scalar(1.0, pa.float64()))
    final_paff = pc.if_else(nonfold_gm, pc.subtract(9.0, pc.log10(safe_nm)), dedup["pAffinity"])
    t_c = dedup["assay_temperature_C"]
    t_k = pc.if_else(pc.is_finite(t_c), pc.add(273.15, t_c), 298.15)
    final_dg = pc.if_else(nonfold_gm, pc.multiply(pc.multiply(R_KCAL, t_k), pc.ln(pc.multiply(safe_nm, 1e-9))), dedup["delta_g_kcal_mol"])

    # Assign opaque codes via Arrow group_by + join
    def _build_code_map(key_col: str, prefix: str, width: int, unresolved: Optional[str] = None) -> pa.Table:
        sub = dedup.select([key_col, "record_id_count"])
        g = sub.group_by(key_col).aggregate([("record_id_count", "sum")])
        if unresolved is not None:
            is_unres = pc.is_in(g[key_col], value_set=pa.array(["", "Unresolved_Secondary"]))
            g_res = g.filter(pc.invert(is_unres))
            g_res = g_res.take(pc.sort_indices(g_res, sort_keys=[("record_id_count_sum", "descending"), (key_col, "ascending")]))
            codes = [f"{prefix}{i+1:0{width}d}" for i in range(g_res.num_rows)]
            res_tbl = pa.table({key_col: g_res[key_col], "_code": pa.array(codes, type=pa.string())})
            unr_tbl = pa.table({key_col: pa.array(["Unresolved_Secondary"], type=pa.string()), "_code": pa.array([unresolved], type=pa.string())})
            return pa.concat_tables([res_tbl, unr_tbl])
        g = g.take(pc.sort_indices(g, sort_keys=[("record_id_count_sum", "descending"), (key_col, "ascending")]))
        codes = [f"{prefix}{i+1:0{width}d}" for i in range(g.num_rows)]
        return pa.table({key_col: g[key_col], "_code": pa.array(codes, type=pa.string())})

    tgt_map = _build_code_map("_target_key", "TGT_", 6).rename_columns(["_target_key", "target_code"])
    src_map = _build_code_map("_nref_key", "SRC_", 6, unresolved="SRC_000000").rename_columns(["_nref_key", "source_code"])
    org_map = _build_code_map("_org_key", "ORG_", 6, unresolved="ORG_000000").rename_columns(["_org_key", "origin_lab_code"])
    ds_uniq = pc.unique(dedup["dataset_id"]).sort()
    ds_map = pa.table({"dataset_id": ds_uniq, "_dataset_code": pa.array([f"DS_{i+1:03d}" for i in range(len(ds_uniq))], type=pa.string())})

    dedup = dedup.join(tgt_map, keys="_target_key", join_type="left outer")
    dedup = dedup.join(src_map, keys="_nref_key", join_type="left outer")
    dedup = dedup.join(org_map, keys="_org_key", join_type="left outer")
    dedup = dedup.join(ds_map, keys="dataset_id", join_type="left outer")

    empty_arr = pa.array([""] * n_out, type=pa.string())
    ob2p_arr = pa.array([f"OB2P_{i:08d}" for i in range(n_out)], type=pa.string())
    motif = pc.coalesce(dedup["cdr_or_core_motif"], "")
    motif_clean = pc.if_else(pc.match_substring_regex(motif, r"(?i)\.pdb"), "", motif)
    n_merged_i32 = pc.cast(dedup["record_id_count"], pa.int32())
    meth_sum = pc.coalesce(dedup["experimental_method"], "")

    out_cols = {
        "record_id": ob2p_arr,
        "dataset_id": dedup["_dataset_code"],
        "modality": dedup["modality"],
        "binder_format": dedup["binder_format"],
        "ligand_or_binder_type": dedup["ligand_or_binder_type"],
        "platform_or_assay": empty_arr,
        "experimental_method": dedup["experimental_method"],
        "measurement_scope": dedup["measurement_scope"],
        "affinity_metric_type": dedup["affinity_metric_type"],
        "affinity_value_nM": final_nm,
        "pAffinity": final_paff,
        "delta_g_kcal_mol": final_dg,
        "enrichment_score": dedup["enrichment_score"],
        "assay_temperature_C": dedup["assay_temperature_C"],
        "assay_conditions_or_replicate": empty_arr,
        "binder_seq_or_smiles": dedup["binder_seq_or_smiles"],
        "binder_chain2_seq": dedup["binder_chain2_seq"],
        "ligand_ccd": dedup["ligand_ccd"],
        "binder_representation_format": dedup["binder_representation_format"],
        "cdr_or_core_motif": motif_clean,
        "target_id": dedup["target_code"],
        "target_name": dedup["target_code"],
        "target_sequence": dedup["target_sequence"],
        "target_pdb_id": empty_arr,
        "target_uniprot_id": empty_arr,
        "original_source_type": dedup["original_source_type"],
        "original_reference_id": dedup["source_code"],
        "normalized_ref_id": dedup["source_code"],
        "experiment_origin_lab_or_company": dedup["origin_lab_code"],
        "original_title_or_patent_title": empty_arr,
        "open_access_source_url": empty_arr,
        "source_citation": empty_arr,
        "source_location": empty_arr,
        "aggregator_source": empty_arr,
        "binding_label": dedup["binding_label"],
        "is_nonspecific": dedup["is_nonspecific"],
        "split": dedup["split"],
        "seq_or_smiles": dedup["seq_or_smiles"],
        "doi_or_pmid": dedup["source_code"],
        "target_code": dedup["target_code"],
        "source_code": dedup["source_code"],
        "origin_lab_code": dedup["origin_lab_code"],
        "n_merged_measurements": n_merged_i32,
        "merged_methods_summary": meth_sum,
    }
    out_tbl = pa.table(out_cols)
    pq.write_table(out_tbl, str(dst_pq), compression="zstd")
    wall = time.perf_counter() - t0
    self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {
        "engine": "pyarrow_inmem",
        "rows_in": int(rows_in),
        "unique_pairs_out": int(n_out),
        "wall_sec": round(wall, 4),
        "throughput_rows_per_sec": round(rows_in / wall, 2),
        "out_blinded_mb": round(dst_pq.stat().st_size / 1e6, 2),
        "self_peak_rss_mb": round(self_rss, 2),
    }


# ============================================================================
# (1B) Bucket-Count Sensitivity Worker
# ============================================================================

def _worker_1b(src_pq: Path, work_dir: Path, num_buckets: int) -> Dict[str, Any]:
    from omnibio_sys import PartitionDedupOperator, get_rss_mb

    dst_pq = work_dir / f"dedup_b{num_buckets}.parquet"
    t0 = time.perf_counter()
    op4 = PartitionDedupOperator(num_buckets=num_buckets, batch_size=250_000, compression="zstd")
    _tinfo, _dsc, m = op4.run_parquet(src_pq, dst_pq, work_dir=work_dir / "buckets_work")
    wall = time.perf_counter() - t0
    bmax = int(m.extra.get("bucket_max_rows", 0))
    bmin = int(m.extra.get("bucket_min_rows", 0))
    skew = round(bmax / bmin, 5) if bmin > 0 else None
    return {
        "num_buckets": int(num_buckets),
        "rows_in": int(m.rows_in),
        "unique_pairs_out": int(m.rows_out),
        "wall_sec": round(wall, 4),
        "pass1_partition_sec": round(float(m.extra.get("pass1_partition_sec", 0.0)), 4),
        "pass2_dedup_sec": round(float(m.extra.get("pass2_dedup_sec", 0.0)), 4),
        "throughput_rows_per_sec": round(m.rows_in / wall, 2),
        "bucket_min_rows": bmin,
        "bucket_max_rows": bmax,
        "bucket_skew_max_over_min": skew,
        "self_peak_rss_mb": round(max(float(m.peak_rss_mb), get_rss_mb()), 2),
    }


# ============================================================================
# (1C) Storage Codec & I/O Trade-offs Worker
# ============================================================================

def _worker_1c_write(src_pq: Path, dst_pq: Path, codec_name: str) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(src_pq))
    rows_in = tbl.num_rows
    raw_in_mem_mb = tbl.nbytes / 1e6

    codec_args: Dict[str, Any] = {
        "zstd_3": {"compression": "zstd", "compression_level": 3},
        "zstd_9": {"compression": "zstd", "compression_level": 9},
        "snappy": {"compression": "snappy"},
        "uncompressed": {"compression": "none"},
    }[codec_name]

    t0 = time.perf_counter()
    pq.write_table(tbl, str(dst_pq), row_group_size=250_000, **codec_args)
    write_sec = time.perf_counter() - t0
    file_size_bytes = dst_pq.stat().st_size
    self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {
        "codec": codec_name,
        "rows": int(rows_in),
        "arrow_nbytes_mb": round(raw_in_mem_mb, 2),
        "file_size_bytes": int(file_size_bytes),
        "file_size_mb": round(file_size_bytes / 1e6, 2),
        "write_sec": round(write_sec, 4),
        "write_rows_per_sec": round(rows_in / write_sec, 2),
        "write_raw_mb_per_sec": round(raw_in_mem_mb / write_sec, 2),
        "self_peak_rss_mb": round(self_rss, 2),
    }


def _worker_1c_scan(codec_pq: Path, codec_name: str) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    proj_cols = ["modality", "affinity_metric_type", "affinity_value_nM", "pAffinity"]
    full_times: List[float] = []
    proj_times: List[float] = []
    rows = 0
    for _ in range(3):
        t0 = time.perf_counter()
        t = pq.read_table(str(codec_pq))
        full_times.append(time.perf_counter() - t0)
        rows = t.num_rows
        del t
        gc.collect()
    for _ in range(3):
        t0 = time.perf_counter()
        t = pq.read_table(str(codec_pq), columns=proj_cols)
        proj_times.append(time.perf_counter() - t0)
        del t
        gc.collect()

    full_med = float(np.median(full_times))
    proj_med = float(np.median(proj_times))
    file_mb = codec_pq.stat().st_size / 1e6
    self_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {
        "codec": codec_name,
        "rows": int(rows),
        "full_scan_runs_sec": [round(x, 4) for x in full_times],
        "full_scan_median_sec": round(full_med, 4),
        "full_scan_rows_per_sec": round(rows / full_med, 2),
        "full_scan_disk_mb_per_sec": round(file_mb / full_med, 2),
        "proj4_scan_runs_sec": [round(x, 4) for x in proj_times],
        "proj4_scan_median_sec": round(proj_med, 4),
        "proj4_scan_rows_per_sec": round(rows / proj_med, 2),
        "self_peak_rss_mb": round(self_rss, 2),
    }


# ============================================================================
# (1D) Incremental Frozen-Code Delta Update vs Full Rebuild Worker
# ============================================================================

def _worker_1d(
    mode: str,
    base_full_pq: Path,
    delta_pq: Path,
    unified_pq: Path,
    frozen_dir: Path,
    work_dir: Path,
) -> Dict[str, Any]:
    from omnibio_sys import FreezeBlindOperator, FrozenCodeRegistry, get_rss_mb

    out_dir = work_dir / f"out_{mode}"
    t_reg0 = time.perf_counter()
    frozen = FrozenCodeRegistry.from_directory(frozen_dir, load_winner_rids=True, full_pair_parquet=base_full_pq)
    reg_load_sec = time.perf_counter() - t_reg0

    op5 = FreezeBlindOperator(num_buckets=16, batch_size=250_000, compression="zstd")
    t0 = time.perf_counter()
    if mode == "incremental":
        outputs, drift, m = op5.incremental_delta_merge(
            base_pair_full_parquet=base_full_pq,
            delta_unified_parquet=delta_pq,
            out_dir=out_dir,
            frozen_registry=frozen,
            work_dir=work_dir / "inc_work",
            base_unified_parquet=unified_pq,
        )
    else:
        outputs, drift, m = op5.full_rebuild(
            unified_parquet=unified_pq,
            out_dir=out_dir,
            frozen_registry=frozen,
            work_dir=work_dir / "full_work",
        )
    wall = time.perf_counter() - t0
    return {
        "mode": mode,
        "registry_load_sec": round(reg_load_sec, 4),
        "wall_sec": round(wall, 4),
        "total_with_registry_sec": round(wall + reg_load_sec, 4),
        "rows_in": int(m.rows_in),
        "rows_out": int(m.rows_out),
        "throughput_rows_per_sec": round(m.rows_in / wall, 2),
        "self_peak_rss_mb": round(max(float(m.peak_rss_mb), get_rss_mb()), 2),
        "drift_report": drift,
        "extra": {
            k: m.extra[k]
            for k in (
                "unique_targets", "unique_sources", "unique_origins", "unique_datasets",
                "new_targets", "new_sources", "new_origins",
                "base_pairs_in", "delta_rows_in", "untouched_pairs_bypassed",
                "colliding_base_pairs", "reaggregated_delta_pairs_out",
            )
            if k in m.extra
        },
    }


# ============================================================================
# (1E) Parallel SmilesCanonicalizerCache & Zero-Unpack Gzip Streaming Workers
# ============================================================================

def _worker_1e_smiles(smiles_pq: Path, n_workers: int) -> Dict[str, Any]:
    import pyarrow.parquet as pq
    from omnibio_sys import SmilesCanonicalizerCache, get_rss_mb

    tbl = pq.read_table(str(smiles_pq), columns=["binder_seq_or_smiles"])
    raw_smis = tbl["binder_seq_or_smiles"].to_pylist()
    del tbl
    gc.collect()

    n_rows = len(raw_smis)
    t0 = time.perf_counter()
    with SmilesCanonicalizerCache(max_remapped_size=500_000, n_workers=n_workers, parallel_threshold=1000) as cache:
        # Process in realistic 50K streaming batches (matching ingestion pipeline)
        total_changed = 0
        total_invalid = 0
        bs = 50_000
        for i in range(0, n_rows, bs):
            _, chg, inv = cache.canonicalize_batch(raw_smis[i : i + bs])
            total_changed += chg
            total_invalid += inv
        st = cache.stats()
    wall = time.perf_counter() - t0
    unique_parsed = int(st["total_parsed"] + st["total_invalid"])
    cache_hits = int(st["total_cache_hits"])
    return {
        "n_workers": int(n_workers),
        "rows_in": int(n_rows),
        "wall_sec": round(wall, 4),
        "rows_per_sec": round(n_rows / wall, 2),
        "unique_smiles_parsed": unique_parsed,
        "unique_smiles_per_sec": round(unique_parsed / wall, 2),
        "cache_hits": cache_hits,
        "cache_hit_rate_pct": round(100.0 * cache_hits / max(1, n_rows), 2),
        "invalid_smiles": int(total_invalid),
        "remapped_smiles": int(total_changed),
        "self_peak_rss_mb": round(get_rss_mb(), 2),
    }


def _worker_1e_gzip(mode: str, src_path: Path, work_dir: Path) -> Dict[str, Any]:
    import pandas as pd
    from omnibio_sys import StreamIngestOperator, get_rss_mb

    gz_bytes = src_path.stat().st_size
    if mode == "stream_csv":
        t0 = time.perf_counter()
        total_rows = 0
        n_batches = 0
        for df_chunk in StreamIngestOperator.stream_gzip_tsv_batches(src_path, sep=",", chunk_rows=50_000):
            total_rows += len(df_chunk)
            n_batches += 1
        wall = time.perf_counter() - t0
        return {
            "mode": mode,
            "compressed_mb": round(gz_bytes / 1e6, 2),
            "temp_disk_written_mb": 0.0,
            "rows_parsed": int(total_rows),
            "batches": int(n_batches),
            "wall_sec": round(wall, 4),
            "rows_per_sec": round(total_rows / wall, 2),
            "self_peak_rss_mb": round(get_rss_mb(), 2),
        }

    elif mode == "unpack_csv":
        unpacked = work_dir / "unpacked_dataset.csv"
        t0 = time.perf_counter()
        raw_bytes = 0
        with gzip.open(str(src_path), "rb") as fin, open(str(unpacked), "wb") as fout:
            while True:
                buf = fin.read(1 << 20)
                if not buf:
                    break
                fout.write(buf)
                raw_bytes += len(buf)
        t_unpack = time.perf_counter() - t0

        t1 = time.perf_counter()
        total_rows = 0
        n_batches = 0
        # Parse with exact same pure-Python chunked line splitter for apples-to-apples comparison
        with open(str(unpacked), "rt", encoding="utf-8", errors="replace") as fh:
            hdr = fh.readline()
            cols = [c.strip() for c in hdr.rstrip("\r\n").split(",")]
            buf_rows: List[List[str]] = []
            for line in fh:
                raw = line.rstrip("\r\n")
                if not raw:
                    continue
                parts = raw.split(",")
                if len(parts) < len(cols):
                    parts.extend([""] * (len(cols) - len(parts)))
                elif len(parts) > len(cols):
                    parts = parts[: len(cols)]
                buf_rows.append(parts)
                if len(buf_rows) >= 50_000:
                    _df = pd.DataFrame(buf_rows, columns=cols)
                    total_rows += len(_df)
                    n_batches += 1
                    buf_rows = []
            if buf_rows:
                _df = pd.DataFrame(buf_rows, columns=cols)
                total_rows += len(_df)
                n_batches += 1
        t_parse = time.perf_counter() - t1
        wall = time.perf_counter() - t0
        unpacked.unlink(missing_ok=True)
        return {
            "mode": mode,
            "compressed_mb": round(gz_bytes / 1e6, 2),
            "raw_unpacked_mb": round(raw_bytes / 1e6, 2),
            "temp_disk_written_mb": round(raw_bytes / 1e6, 2),
            "compression_ratio": round(raw_bytes / max(1, gz_bytes), 2),
            "unpack_to_disk_sec": round(t_unpack, 4),
            "parse_from_disk_sec": round(t_parse, 4),
            "wall_sec": round(wall, 4),
            "rows_parsed": int(total_rows),
            "batches": int(n_batches),
            "rows_per_sec": round(total_rows / wall, 2),
            "raw_mb_per_sec": round((raw_bytes / 1e6) / wall, 2),
            "self_peak_rss_mb": round(get_rss_mb(), 2),
        }

    elif mode == "stream_mysql":
        t0 = time.perf_counter()
        total_rows = 0
        for _tbl, _row in StreamIngestOperator.stream_gzip_mysql_inserts(src_path, wanted_tables={"bioactivity_records"}):
            total_rows += 1
        wall = time.perf_counter() - t0
        return {
            "mode": mode,
            "compressed_mb": round(gz_bytes / 1e6, 2),
            "temp_disk_written_mb": 0.0,
            "rows_parsed": int(total_rows),
            "wall_sec": round(wall, 4),
            "rows_per_sec": round(total_rows / wall, 2),
            "self_peak_rss_mb": round(get_rss_mb(), 2),
        }

    elif mode == "unpack_mysql":
        from omnibio_sys.operators import _INSERT_INTO_RE, parse_mysql_values_tuples

        extract_dir = work_dir / "mysql_extract"
        extract_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with tarfile.open(str(src_path), "r:gz") as tf:
            tf.extractall(path=str(extract_dir))
        t_unpack = time.perf_counter() - t0

        dmp_files = list(extract_dir.rglob("*.dmp"))
        raw_bytes = sum(f.stat().st_size for f in dmp_files)
        t1 = time.perf_counter()
        total_rows = 0
        for dfp in dmp_files:
            with open(str(dfp), "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.startswith("INSERT INTO"):
                        continue
                    m = _INSERT_INTO_RE.match(line)
                    if not m or m.group(1) != "bioactivity_records":
                        continue
                    for _row in parse_mysql_values_tuples(m.group(2)):
                        total_rows += 1
        t_parse = time.perf_counter() - t1
        wall = time.perf_counter() - t0
        shutil.rmtree(extract_dir, ignore_errors=True)
        return {
            "mode": mode,
            "compressed_mb": round(gz_bytes / 1e6, 2),
            "raw_unpacked_mb": round(raw_bytes / 1e6, 2),
            "temp_disk_written_mb": round(raw_bytes / 1e6, 2),
            "compression_ratio": round(raw_bytes / max(1, gz_bytes), 2),
            "unpack_to_disk_sec": round(t_unpack, 4),
            "parse_from_disk_sec": round(t_parse, 4),
            "wall_sec": round(wall, 4),
            "rows_parsed": int(total_rows),
            "rows_per_sec": round(total_rows / wall, 2),
            "raw_mb_per_sec": round((raw_bytes / 1e6) / wall, 2),
            "self_peak_rss_mb": round(get_rss_mb(), 2),
        }
    else:
        raise ValueError(f"Unknown 1e_gzip mode: {mode}")


# ============================================================================
# Worker Dispatcher
# ============================================================================

def worker_main(args: argparse.Namespace) -> None:
    sub = args.sub
    work_dir = Path(args.work_dir) if args.work_dir else None
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)

    try:
        if sub == "1a":
            src = Path(args.input)
            eng = args.engine
            if eng == "omnibio_b16":
                res = _worker_1a_omnibio(src, work_dir)  # type: ignore
            elif eng == "duckdb_default":
                res = _worker_1a_duckdb(src, work_dir, mem_limit=None)  # type: ignore
            elif eng == "duckdb_mem2gb":
                res = _worker_1a_duckdb(src, work_dir, mem_limit="2GB")  # type: ignore
            elif eng == "polars_streaming":
                res = _worker_1a_polars(src, work_dir, streaming=True)  # type: ignore
            elif eng == "polars_eager":
                res = _worker_1a_polars(src, work_dir, streaming=False)  # type: ignore
            elif eng == "pandas_inmem":
                res = _worker_1a_pandas(src, work_dir)  # type: ignore
            elif eng == "pyarrow_inmem":
                res = _worker_1a_pyarrow(src, work_dir)  # type: ignore
            else:
                raise ValueError(f"Unknown 1a engine: {eng}")
        elif sub == "1b":
            res = _worker_1b(Path(args.input), work_dir, int(args.buckets))  # type: ignore
        elif sub == "1c_write":
            res = _worker_1c_write(Path(args.input), Path(args.dst), args.codec)
        elif sub == "1c_scan":
            res = _worker_1c_scan(Path(args.input), args.codec)
        elif sub == "1d":
            res = _worker_1d(
                mode=args.mode,
                base_full_pq=Path(args.base_full),
                delta_pq=Path(args.delta_pq),
                unified_pq=Path(args.unified_pq),
                frozen_dir=Path(args.frozen_dir),
                work_dir=work_dir,  # type: ignore
            )
        elif sub == "1e_smiles":
            res = _worker_1e_smiles(Path(args.input), int(args.workers))
        elif sub == "1e_gzip":
            res = _worker_1e_gzip(args.mode, Path(args.input), work_dir)  # type: ignore
        else:
            raise ValueError(f"Unknown sub: {sub}")
        Path(args.out_file).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    finally:
        # Clean per-worker scratch work_dir (except 1c_write whose dst is read by 1c_scan!)
        if work_dir is not None and sub not in ("1c_write", "1c_scan"):
            shutil.rmtree(work_dir, ignore_errors=True)


# ============================================================================
# Master Benchmark Orchestration
# ============================================================================

def _save_checkpoint(payload: Dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, OUT_JSON)


def run_exp1a(slice_meta: Dict[int, Dict[str, Any]], scales: List[int], engines: List[str]) -> Dict[str, Any]:
    print("\n================ (1A) Scale-Up & DB Engine Baseline Comparison ================", flush=True)
    results_by_scale: Dict[str, Dict[str, Any]] = {}
    oom_tripped_engines: Dict[str, int] = {}

    for n in scales:
        src_pq = slice_meta[n]["path"]
        scale_key = str(n)
        scale_entry: Dict[str, Any] = {"rows_in": n, "engines": {}, "parity_check": {}}
        print(f"\n--- Scale N = {n:,} rows ---", flush=True)

        unique_counts: Dict[str, int] = {}
        for eng in engines:
            if eng in oom_tripped_engines and n > oom_tripped_engines[eng]:
                scale_entry["engines"][eng] = {
                    "status": "SKIPPED_AFTER_OOM_GUARD",
                    "prior_oom_scale": oom_tripped_engines[eng],
                }
                print(f"  [{eng:17s}] SKIPPED_AFTER_OOM_GUARD (tripped at N={oom_tripped_engines[eng]:,})", flush=True)
                continue

            wdir = SCRATCH_ROOT / f"run_1a_{n}_{eng}"
            if wdir.exists():
                shutil.rmtree(wdir, ignore_errors=True)
            res = run_isolated_worker([
                "--sub", "1a",
                "--engine", eng,
                "--input", str(src_pq),
                "--work-dir", str(wdir),
            ])
            shutil.rmtree(wdir, ignore_errors=True)
            scale_entry["engines"][eng] = res

            if res["status"] == "OK":
                unique_counts[eng] = int(res["unique_pairs_out"])
                print(
                    f"  [{eng:17s}] OK | wall={res['wall_sec']:7.2f}s | {res['throughput_rows_per_sec']:10,.0f} rows/s | "
                    f"RSS={res['peak_rss_mb']:7.1f} MB | pairs={res['unique_pairs_out']:,}",
                    flush=True,
                )
            elif res["status"] in ("OOM_GUARD", "OOM_ERROR"):
                oom_tripped_engines[eng] = n
                print(
                    f"  [{eng:17s}] {res['status']} | peak_rss={res['peak_rss_mb']:.1f} MB | "
                    f"reason={res.get('oom_guard_reason', res.get('error', ''))[:120]}",
                    flush=True,
                )
            else:
                print(f"  [{eng:17s}] {res['status']} | {res.get('stderr', '')[:200]}", flush=True)

        uniq_vals = set(unique_counts.values())
        parity_ok = len(uniq_vals) <= 1 and len(unique_counts) >= 1
        scale_entry["parity_check"] = {
            "parity_verified": parity_ok,
            "completing_engines": list(unique_counts.keys()),
            "unique_pairs_by_engine": unique_counts,
            "canonical_unique_pairs": next(iter(uniq_vals)) if len(uniq_vals) == 1 else None,
        }
        if not parity_ok:
            print(f"  [WARNING] Parity mismatch at N={n:,}: {unique_counts}", flush=True)
        else:
            print(f"  [OK] Exact unique-pair parity verified at N={n:,}: {next(iter(uniq_vals)):,} pairs across {len(unique_counts)} engines!", flush=True)
        results_by_scale[scale_key] = scale_entry

    return {
        "scales": scales,
        "engines": engines,
        "oom_guard_config": {
            "proc_rss_limit_mb": OOM_RSS_LIMIT_MB,
            "host_avail_floor_mb": OOM_HOST_AVAIL_FLOOR_MB,
            "host_proc_min_mb": OOM_HOST_PROC_MIN_MB,
        },
        "by_scale": results_by_scale,
    }


def run_exp1b(slice_2m_pq: Path) -> Dict[str, Any]:
    print("\n================ (1B) Bucket-Count Sensitivity (B in {1,4,8,16,32,64} on 2M rows) ================", flush=True)
    rows: List[Dict[str, Any]] = []
    pair_counts = set()
    for b in BUCKETS_1B:
        wdir = SCRATCH_ROOT / f"run_1b_b{b}"
        if wdir.exists():
            shutil.rmtree(wdir, ignore_errors=True)
        res = run_isolated_worker([
            "--sub", "1b",
            "--buckets", str(b),
            "--input", str(slice_2m_pq),
            "--work-dir", str(wdir),
        ])
        shutil.rmtree(wdir, ignore_errors=True)
        rows.append(res)
        if res["status"] == "OK":
            pair_counts.add(int(res["unique_pairs_out"]))
            print(
                f"  [B={b:2d}] wall={res['wall_sec']:6.2f}s (P1={res['pass1_partition_sec']:5.2f}s, P2={res['pass2_dedup_sec']:5.2f}s) | "
                f"RSS={res['peak_rss_mb']:7.1f} MB | skew={res['bucket_skew_max_over_min']} | pairs={res['unique_pairs_out']:,}",
                flush=True,
            )
        else:
            print(f"  [B={b:2d}] FAILED: {res}", flush=True)
    return {
        "input_rows": 2_000_000,
        "buckets_tested": BUCKETS_1B,
        "all_buckets_pair_parity": len(pair_counts) == 1,
        "canonical_unique_pairs": next(iter(pair_counts)) if len(pair_counts) == 1 else None,
        "results": rows,
    }


def run_exp1c(slice_2m_pq: Path) -> Dict[str, Any]:
    print("\n================ (1C) Storage Codec & I/O Trade-offs (2M rows) ================", flush=True)
    codec_dir = SCRATCH_ROOT / "run_1c_codecs"
    if codec_dir.exists():
        shutil.rmtree(codec_dir, ignore_errors=True)
    codec_dir.mkdir(parents=True, exist_ok=True)
    entries: Dict[str, Dict[str, Any]] = {}
    try:
        for codec in CODECS_1C:
            dst = codec_dir / f"slice_2m_{codec}.parquet"
            w_res = run_isolated_worker([
                "--sub", "1c_write",
                "--codec", codec,
                "--input", str(slice_2m_pq),
                "--dst", str(dst),
            ])
            s_res = run_isolated_worker([
                "--sub", "1c_scan",
                "--codec", codec,
                "--input", str(dst),
            ])
            entries[codec] = {"write": w_res, "scan": s_res}
            print(
                f"  [{codec:12s}] size={w_res['file_size_mb']:6.2f} MB | write={w_res['write_sec']:5.2f}s ({w_res['write_rows_per_sec']:,.0f} r/s) | "
                f"full_scan={s_res['full_scan_median_sec']:5.3f}s | proj4_scan={s_res['proj4_scan_median_sec']:5.3f}s",
                flush=True,
            )
        uncomp_bytes = entries["uncompressed"]["write"]["file_size_bytes"]
        for codec in CODECS_1C:
            sz = entries[codec]["write"]["file_size_bytes"]
            entries[codec]["compression_ratio_vs_uncompressed"] = round(uncomp_bytes / max(1, sz), 3)
            entries[codec]["space_savings_pct"] = round(100.0 * (1.0 - sz / max(1, uncomp_bytes)), 2)
    finally:
        shutil.rmtree(codec_dir, ignore_errors=True)

    return {
        "input_rows": 2_000_000,
        "codecs": CODECS_1C,
        "results": entries,
    }


def run_exp1d(slice_2m_pq: Path) -> Dict[str, Any]:
    print("\n================ (1D) Incremental Frozen-Code Delta Update vs Full Rebuild ================", flush=True)
    import duckdb
    import pyarrow.parquet as pq
    from omnibio_sys import FreezeBlindOperator

    d_root = SCRATCH_ROOT / "run_1d_inc"
    if d_root.exists():
        shutil.rmtree(d_root, ignore_errors=True)
    d_root.mkdir(parents=True, exist_ok=True)

    scenarios_out: Dict[str, Any] = {}
    try:
        con = duckdb.connect()
        u_pos = UNIFIED_PQ.as_posix()

        # Extract exact real V3 (+15,761) and V4 (+32,155) delta Parquet files
        v3_delta_pq = d_root / "delta_v3_15761.parquet"
        v4_delta_pq = d_root / "delta_v4_32155.parquet"
        v3_in = ", ".join(f"'{x}'" for x in V3_DELTA_DATASETS)
        v4_in = ", ".join(f"'{x}'" for x in V4_DELTA_DATASETS)
        con.execute(f"COPY (SELECT * FROM read_parquet('{u_pos}') WHERE dataset_id IN ({v3_in})) TO '{v3_delta_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        con.execute(f"COPY (SELECT * FROM read_parquet('{u_pos}') WHERE dataset_id IN ({v4_in})) TO '{v4_delta_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        n_v3 = pq.ParquetFile(str(v3_delta_pq)).metadata.num_rows
        n_v4 = pq.ParquetFile(str(v4_delta_pq)).metadata.num_rows
        print(f"  Extracted real V3 delta ({n_v3:,} rows) and V4 delta ({n_v4:,} rows)", flush=True)

        # Build 2M non-GP frozen base once (filtering out GP_* so deltas are clean upgrades!)
        base_2m_uni_pq = d_root / "base_2m_nongp_unified.parquet"
        con.execute(f"""
            COPY (
                SELECT * EXCLUDE (_ph) FROM (
                    SELECT *,
                        (hash(concat_ws(chr(31),
                            CASE WHEN coalesce(target_sequence,'') != '' THEN target_sequence ELSE 'TID:' || coalesce(target_id,'') END,
                            coalesce(binder_representation_format,''),
                            coalesce(binder_seq_or_smiles,''),
                            coalesce(binder_chain2_seq,''),
                            coalesce(ligand_ccd,'')
                        )) % 1000000) AS _ph
                    FROM read_parquet('{u_pos}')
                    WHERE dataset_id NOT IN ({v3_in}, {v4_in})
                )
                WHERE _ph < 147000
                ORDER BY _ph ASC
                LIMIT 2000000
            ) TO '{base_2m_uni_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        uni_2m_plus_v3 = d_root / "uni_2m_plus_v3.parquet"
        uni_2m_plus_v4 = d_root / "uni_2m_plus_v4.parquet"
        con.execute(f"COPY (SELECT * FROM read_parquet('{base_2m_uni_pq.as_posix()}') UNION ALL SELECT * FROM read_parquet('{v3_delta_pq.as_posix()}')) TO '{uni_2m_plus_v3.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        con.execute(f"COPY (SELECT * FROM read_parquet('{base_2m_uni_pq.as_posix()}') UNION ALL SELECT * FROM read_parquet('{v4_delta_pq.as_posix()}')) TO '{uni_2m_plus_v4.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        con.close()

        base_2m_frozen_dir = d_root / "base_2m_frozen_dir"
        print("  Building 2,000,000-row frozen baseline snapshot ...", flush=True)
        op5_init = FreezeBlindOperator(num_buckets=16, batch_size=250_000, compression="zstd")
        op5_init.full_rebuild(base_2m_uni_pq, base_2m_frozen_dir, work_dir=d_root / "init_2m_work")
        shutil.rmtree(d_root / "init_2m_work", ignore_errors=True)

        scenario_specs = [
            (
                "2M_base_plus_V3_delta_15761",
                base_2m_frozen_dir / "omnibio_v2_pair_unique_full.parquet",
                v3_delta_pq,
                uni_2m_plus_v3,
                base_2m_frozen_dir,
            ),
            (
                "2M_base_plus_V4_delta_32155",
                base_2m_frozen_dir / "omnibio_v2_pair_unique_full.parquet",
                v4_delta_pq,
                uni_2m_plus_v4,
                base_2m_frozen_dir,
            ),
            (
                "14M_live_V2_to_V3_delta_15761",
                LIVE_V2_FROZEN_DIR / "omnibio_v2_pair_unique_full.parquet",
                v3_delta_pq,
                LIVE_V3_UNIFIED_PQ,
                LIVE_V2_FROZEN_DIR,
            ),
            (
                "14M_live_V3_to_V4_delta_32155",
                LIVE_V3_FROZEN_DIR / "omnibio_v2_pair_unique_full.parquet",
                v4_delta_pq,
                UNIFIED_PQ,
                LIVE_V3_FROZEN_DIR,
            ),
        ]

        for sc_name, base_full_pq, delta_pq, uni_pq, frozen_dir in scenario_specs:
            print(f"\n--- (1D) Scenario: {sc_name} ---", flush=True)
            inc_wdir = d_root / f"work_{sc_name}_inc"
            full_wdir = d_root / f"work_{sc_name}_full"
            inc_res = run_isolated_worker([
                "--sub", "1d", "--mode", "incremental",
                "--base-full", str(base_full_pq),
                "--delta-pq", str(delta_pq),
                "--unified-pq", str(uni_pq),
                "--frozen-dir", str(frozen_dir),
                "--work-dir", str(inc_wdir),
            ])
            shutil.rmtree(inc_wdir, ignore_errors=True)

            full_res = run_isolated_worker([
                "--sub", "1d", "--mode", "full_rebuild",
                "--base-full", str(base_full_pq),
                "--delta-pq", str(delta_pq),
                "--unified-pq", str(uni_pq),
                "--frozen-dir", str(frozen_dir),
                "--work-dir", str(full_wdir),
            ])
            shutil.rmtree(full_wdir, ignore_errors=True)

            speedup = round(full_res["wall_sec"] / inc_res["wall_sec"], 3) if (inc_res["status"] == "OK" and full_res["status"] == "OK") else None
            exact_parity = (inc_res.get("rows_out") == full_res.get("rows_out")) if (inc_res["status"] == "OK" and full_res["status"] == "OK") else False

            zero_drift_inc = False
            zero_drift_full = False
            if inc_res["status"] == "OK":
                dr = inc_res["drift_report"]
                zero_drift_inc = all(v["missing"] == 0 and v["mutated"] == 0 for v in dr.values())
                ex = inc_res["extra"]
                bypass_pct = round(100.0 * ex["untouched_pairs_bypassed"] / max(1, ex["base_pairs_in"]), 4)
            else:
                bypass_pct = None
            if full_res["status"] == "OK":
                drf = full_res["drift_report"]
                zero_drift_full = all(v["missing"] == 0 and v["mutated"] == 0 for v in drf.values())

            scenarios_out[sc_name] = {
                "incremental": inc_res,
                "full_rebuild": full_res,
                "speedup_factor": speedup,
                "untouched_bypass_pct": bypass_pct,
                "exact_pair_count_parity": exact_parity,
                "zero_drift_verified_incremental": zero_drift_inc,
                "zero_drift_verified_full_rebuild": zero_drift_full,
            }
            print(
                f"  [{sc_name}] inc={inc_res.get('wall_sec')}s (RSS={inc_res.get('peak_rss_mb')}MB) vs "
                f"full={full_res.get('wall_sec')}s (RSS={full_res.get('peak_rss_mb')}MB) | "
                f"speedup={speedup}x | bypass={bypass_pct}% | parity={exact_parity} | 0-drift={zero_drift_inc and zero_drift_full}",
                flush=True,
            )
    finally:
        shutil.rmtree(d_root, ignore_errors=True)

    return {"scenarios": scenarios_out}


def run_exp1e() -> Dict[str, Any]:
    print("\n================ (1E) Parallel SmilesCanonicalizerCache & Zero-Unpack Gzip Streaming ================", flush=True)
    import duckdb
    import pyarrow.parquet as pq

    e_root = SCRATCH_ROOT / "run_1e_micro"
    if e_root.exists():
        shutil.rmtree(e_root, ignore_errors=True)
    e_root.mkdir(parents=True, exist_ok=True)

    smiles_results: List[Dict[str, Any]] = []
    gzip_results: Dict[str, Any] = {}
    try:
        # 1. Extract 200,000 real Canonical_SMILES rows (stratified across SM & Macrocyclic Peptides)
        smiles_pq = e_root / "real_200k_smiles.parquet"
        con = duckdb.connect()
        con.execute(f"""
            COPY (
                SELECT binder_seq_or_smiles FROM (
                    SELECT binder_seq_or_smiles, hash(record_id) % 1000000 AS _h
                    FROM read_parquet('{UNIFIED_PQ.as_posix()}')
                    WHERE binder_representation_format = 'Canonical_SMILES'
                      AND coalesce(binder_seq_or_smiles, '') != ''
                )
                WHERE _h < 27000
                ORDER BY _h ASC
                LIMIT 200000
            ) TO '{smiles_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
        n_smi = pq.ParquetFile(str(smiles_pq)).metadata.num_rows
        print(f"  Extracted {n_smi:,} real Canonical_SMILES rows for parallel worker scaling ...", flush=True)

        w1_sec = None
        for w in WORKERS_1E:
            res = run_isolated_worker([
                "--sub", "1e_smiles",
                "--workers", str(w),
                "--input", str(smiles_pq),
            ])
            if res["status"] == "OK":
                if w == 1:
                    w1_sec = float(res["wall_sec"])
                if w1_sec is not None:
                    sp = w1_sec / float(res["wall_sec"])
                    res["speedup_vs_1w"] = round(sp, 3)
                    res["parallel_efficiency_pct"] = round(100.0 * sp / w, 1)
                print(
                    f"  [SMILES W={w:2d}] wall={res['wall_sec']:6.2f}s | {res['rows_per_sec']:9,.0f} rows/s | "
                    f"uniq={res['unique_smiles_parsed']:,} ({res['unique_smiles_per_sec']:,.0f} uniq/s) | "
                    f"hit={res['cache_hit_rate_pct']:.1f}% | speedup={res.get('speedup_vs_1w')}x | RSS={res['peak_rss_mb']:.1f}MB",
                    flush=True,
                )
            smiles_results.append(res)

        # 2A. Zero-Unpack Gzip CSV Streaming vs Naive Decompress-to-Disk on LIVE 1.60 GB CSV.gz!
        print(f"\n  Running Zero-Unpack Gzip CSV benchmark on live {LIVE_GZIP_CSV.name} ({LIVE_GZIP_CSV.stat().st_size/1e6:.2f} MB gz) ...", flush=True)
        wdir_csv_s = e_root / "gz_csv_stream"
        wdir_csv_u = e_root / "gz_csv_unpack"
        csv_stream = run_isolated_worker(["--sub", "1e_gzip", "--mode", "stream_csv", "--input", str(LIVE_GZIP_CSV), "--work-dir", str(wdir_csv_s)])
        csv_unpack = run_isolated_worker(["--sub", "1e_gzip", "--mode", "unpack_csv", "--input", str(LIVE_GZIP_CSV), "--work-dir", str(wdir_csv_u)])
        shutil.rmtree(wdir_csv_s, ignore_errors=True)
        shutil.rmtree(wdir_csv_u, ignore_errors=True)

        csv_raw_mb = csv_unpack.get("raw_unpacked_mb", 0.0)
        if csv_stream["status"] == "OK" and csv_raw_mb:
            csv_stream["raw_unpacked_mb"] = csv_raw_mb
            csv_stream["raw_mb_per_sec"] = round(csv_raw_mb / csv_stream["wall_sec"], 2)
        csv_speedup = round(csv_unpack["wall_sec"] / csv_stream["wall_sec"], 3) if (csv_stream["status"] == "OK" and csv_unpack["status"] == "OK") else None
        print(
            f"  [CSV.gz 1.60GB] stream={csv_stream.get('wall_sec')}s (0 MB temp disk, {csv_stream.get('raw_mb_per_sec')} MB/s raw, RSS={csv_stream.get('peak_rss_mb')}MB) vs "
            f"unpack={csv_unpack.get('wall_sec')}s ({csv_unpack.get('temp_disk_written_mb')} MB temp disk, unpack={csv_unpack.get('unpack_to_disk_sec')}s + parse={csv_unpack.get('parse_from_disk_sec')}s) | "
            f"speedup={csv_speedup}x",
            flush=True,
        )
        gzip_results["live_csv_gz_1600mb"] = {
            "source_file": LIVE_GZIP_CSV.name,
            "zero_unpack_stream": csv_stream,
            "naive_decompress_to_disk": csv_unpack,
            "wall_speedup_factor": csv_speedup,
            "temp_disk_saved_mb": csv_unpack.get("temp_disk_written_mb"),
            "row_count_parity": csv_stream.get("rows_parsed") == csv_unpack.get("rows_parsed"),
        }

        # 2B. Zero-Unpack Gzipped MySQL .dmp inside .tar.gz (ChEMBL-37 harvester workload, 250K real rows + 50K ignored rows)
        print("\n  Building 250K-row real MySQL .dmp tar.gz (ChEMBL-37 zero-unpack streaming model) ...", flush=True)
        mysql_tgz = e_root / "omnibio_real_250k_mysql.tar.gz"
        sample_rows = con.execute(f"""
            SELECT record_id, modality, experimental_method, affinity_metric_type,
                   coalesce(CAST(affinity_value_nM AS VARCHAR), 'NULL'),
                   binder_seq_or_smiles, target_id, normalized_ref_id
            FROM read_parquet('{UNIFIED_PQ.as_posix()}')
            WHERE binder_representation_format = 'Canonical_SMILES'
            LIMIT 250000
        """).fetchall()
        con.close()

        def _sql_esc(v: Any) -> str:
            s = str(v or "").replace("\\", "\\\\").replace("'", "\\'")
            return f"'{s}'"

        dmp_tmp = e_root / "omnibio_250k.dmp"
        with open(str(dmp_tmp), "wt", encoding="utf-8") as fh:
            fh.write("-- OmniBio Real-Row MySQL Dump Microbenchmark (ChEMBL-37 Harvester Pattern)\n")
            # Interleave 50K ignored-table rows (e.g. auxiliary compound_properties) to test table skipping
            for i in range(0, 50_000, 100):
                tups = ",".join(f"({j},'aux_prop_{j}','dummy_payload_string_0123456789abcdef')" for j in range(i, i + 100))
                fh.write(f"INSERT INTO `ignored_aux_table` VALUES {tups};\n")
            for i in range(0, len(sample_rows), 100):
                batch = sample_rows[i : i + 100]
                tups = ",".join(
                    f"({_sql_esc(r[0])},{_sql_esc(r[1])},{_sql_esc(r[2])},{_sql_esc(r[3])},"
                    f"{'NULL' if r[4]=='NULL' else r[4]},{_sql_esc(r[5])},{_sql_esc(r[6])},{_sql_esc(r[7])})"
                    for r in batch
                )
                fh.write(f"INSERT INTO `bioactivity_records` VALUES {tups};\n")

        with tarfile.open(str(mysql_tgz), "w:gz") as tf:
            tf.add(str(dmp_tmp), arcname="chembl_style/omnibio_250k.dmp")
        dmp_raw_mb = dmp_tmp.stat().st_size / 1e6
        dmp_tmp.unlink(missing_ok=True)
        print(f"  Packaged {mysql_tgz.name}: {mysql_tgz.stat().st_size/1e6:.2f} MB tar.gz (raw .dmp = {dmp_raw_mb:.2f} MB)", flush=True)

        wdir_m_s = e_root / "gz_mysql_stream"
        wdir_m_u = e_root / "gz_mysql_unpack"
        my_stream = run_isolated_worker(["--sub", "1e_gzip", "--mode", "stream_mysql", "--input", str(mysql_tgz), "--work-dir", str(wdir_m_s)])
        my_unpack = run_isolated_worker(["--sub", "1e_gzip", "--mode", "unpack_mysql", "--input", str(mysql_tgz), "--work-dir", str(wdir_m_u)])
        shutil.rmtree(wdir_m_s, ignore_errors=True)
        shutil.rmtree(wdir_m_u, ignore_errors=True)
        if my_stream["status"] == "OK":
            my_stream["raw_unpacked_mb"] = round(dmp_raw_mb, 2)
            my_stream["raw_mb_per_sec"] = round(dmp_raw_mb / my_stream["wall_sec"], 2)
        my_speedup = round(my_unpack["wall_sec"] / my_stream["wall_sec"], 3) if (my_stream["status"] == "OK" and my_unpack["status"] == "OK") else None
        print(
            f"  [MySQL .dmp.tar.gz] stream={my_stream.get('wall_sec')}s (0 MB temp disk, {my_stream.get('rows_per_sec'):,.0f} r/s) vs "
            f"unpack={my_unpack.get('wall_sec')}s ({my_unpack.get('temp_disk_written_mb')} MB temp disk) | speedup={my_speedup}x",
            flush=True,
        )
        gzip_results["mysql_dmp_tar_gz_250k"] = {
            "wanted_table_rows": 250_000,
            "ignored_table_rows": 50_000,
            "zero_unpack_stream": my_stream,
            "naive_decompress_to_disk": my_unpack,
            "wall_speedup_factor": my_speedup,
            "temp_disk_saved_mb": my_unpack.get("temp_disk_written_mb"),
            "row_count_parity": my_stream.get("rows_parsed") == my_unpack.get("rows_parsed"),
        }
    finally:
        shutil.rmtree(e_root, ignore_errors=True)

    return {
        "smiles_canonicalizer_scaling": {
            "input_rows": 200_000,
            "workers_tested": WORKERS_1E,
            "results": smiles_results,
        },
        "zero_unpack_gzip_streaming": gzip_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--sub", type=str)
    parser.add_argument("--engine", type=str)
    parser.add_argument("--input", type=str)
    parser.add_argument("--dst", type=str)
    parser.add_argument("--work-dir", type=str)
    parser.add_argument("--buckets", type=int)
    parser.add_argument("--codec", type=str)
    parser.add_argument("--mode", type=str)
    parser.add_argument("--base-full", type=str)
    parser.add_argument("--delta-pq", type=str)
    parser.add_argument("--unified-pq", type=str)
    parser.add_argument("--frozen-dir", type=str)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--out-file", type=str)
    # Master options
    parser.add_argument("--only", type=str, default="1a,1b,1c,1d,1e")
    parser.add_argument("--scales", type=str, default="")
    parser.add_argument("--keep-slices", action="store_true")
    args = parser.parse_args()

    if args.worker:
        worker_main(args)
        return

    import duckdb
    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import rdkit

    t_start = time.perf_counter()
    selected = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    scales = [int(x) for x in args.scales.split(",") if x.strip()] if args.scales else list(SCALES_1A)

    # Load existing checkpoint if doing partial re-run
    if OUT_JSON.exists() and selected != {"1a", "1b", "1c", "1d", "1e"}:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    else:
        payload = {}

    payload["metadata"] = {
        "experiment": "exp1_scalability_and_db_baselines",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "platform": platform.platform(),
            "cpu_count_logical": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "versions": {
            "python": platform.python_version(),
            "omnibio_sys": "1.0.0",
            "duckdb": duckdb.__version__,
            "polars": pl.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "rdkit": rdkit.__version__,
        },
        "scratch_root": str(SCRATCH_ROOT),
        "rss_polling_interval_ms": 25,
    }

    slices_dir = SCRATCH_ROOT / "slices"
    needed_scales = set(scales if "1a" in selected else [])
    if selected & {"1b", "1c", "1d"}:
        needed_scales.add(2_000_000)

    try:
        slice_meta = build_stratified_slices(slices_dir, sorted(needed_scales)) if needed_scales else {}
        if slice_meta:
            payload["metadata"]["stratified_slices"] = {str(k): v for k, v in slice_meta.items()}
            _save_checkpoint(payload)

        if "1a" in selected:
            payload["exp1a_scale_up_and_db_baselines"] = run_exp1a(slice_meta, scales, ENGINES_1A)
            _save_checkpoint(payload)

        if "1b" in selected:
            payload["exp1b_bucket_sensitivity"] = run_exp1b(Path(slice_meta[2_000_000]["path"]))
            _save_checkpoint(payload)

        if "1c" in selected:
            payload["exp1c_storage_codec_tradeoffs"] = run_exp1c(Path(slice_meta[2_000_000]["path"]))
            _save_checkpoint(payload)

        if "1d" in selected:
            payload["exp1d_incremental_vs_full_rebuild"] = run_exp1d(Path(slice_meta[2_000_000]["path"]))
            _save_checkpoint(payload)

        if "1e" in selected:
            payload["exp1e_smiles_and_gzip_microbenchmarks"] = run_exp1e()
            _save_checkpoint(payload)

        payload["total_benchmark_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
        _save_checkpoint(payload)
        print(f"\nALL SELECTED EXP1 BENCHMARKS COMPLETE! Saved to {OUT_JSON} (elapsed={payload['total_benchmark_elapsed_sec']}s)", flush=True)
    finally:
        if not args.keep_slices and SCRATCH_ROOT.exists():
            shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
            print(f"Cleaned temporary scratch directory: {SCRATCH_ROOT}", flush=True)


if __name__ == "__main__":
    main()
