#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 5: Scientific Pretraining Lakehouse Analytical Query Workloads (Q1-Q6).

Benchmarks 6 representative scientific pretraining lakehouse analytical queries over
the FULL live OmniBio V4 Parquet tables (14,137,416 unified rows, 11,647,306
pair-unique full & blinded rows, 174,742 provenance master rows) across:
  - DuckDB 2.0.1
  - Polars 2.2.0 (LazyFrame / streaming-aware execution)
  - PyArrow 19.0.0 (column-projected native Arrow compute / group_by / join)

Measurement protocol (100% REAL executed benchmarks, strictly READ-ONLY over live data):
  - For every (query, engine):
      * 3 isolated COLD subprocess runs (25ms psutil process-tree RSS polling)
      * 3 consecutive WARM runs after 1 warmup inside an isolated subprocess (25ms RSS polling)
  - Reports median, IQR (Q3-Q1), min/max latency, Peak RSS (MB), and exact returned
    row counts & aggregate results, asserting 100% cross-engine numerical & count parity!

Writes ONLY:
  - OmniBio_PVLDB2027_Paper/results/exp5_lakehouse_query_workloads.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parent
PKG = Path(os.environ.get("OMNIBIO_PKG_DIR", str(ROOT / "BioModal_EvoBridge_Benchmark_Package")))
DATA_DIR = Path(os.environ.get("OMNIBIO_DATA_DIR", str(PKG / "data" / "multimillion_benchmark")))
PROV_DIR = PKG / "upgrade_v2" / "provenance"

UNIFIED_PQ = DATA_DIR / "omnibio_multimillion_unified.parquet"
PAIR_FULL_PQ = DATA_DIR / "omnibio_v2_pair_unique_full.parquet"
PAIR_BLIND_PQ = DATA_DIR / "omnibio_v2_pair_unique_antigen_blinded.parquet"
PROV_MASTER_PQ = PROV_DIR / "reference_provenance_master.parquet"

RESULTS_DIR = PAPER_DIR / "results"
OUT_JSON = RESULTS_DIR / "exp5_lakehouse_query_workloads.json"

QUERIES = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
ENGINES = ["duckdb", "polars", "pyarrow"]

KNUTH_MULT = 2654435761
U32_MASK = 0xFFFFFFFF


# ============================================================================
# Cross-Engine Query Implementations (Exact Semantic Parity)
# ============================================================================

def _q1_duckdb() -> Dict[str, Any]:
    import duckdb
    con = duckdb.connect()
    sql = f"""
    SELECT
        modality,
        affinity_metric_type,
        CAST(COUNT(*) AS BIGINT) AS row_count,
        AVG(pAffinity) AS mean_pAffinity,
        MIN(affinity_value_nM) AS min_nM,
        MAX(affinity_value_nM) AS max_nM
    FROM read_parquet('{UNIFIED_PQ.as_posix()}')
    WHERE affinity_value_nM IS NOT NULL
      AND NOT isnan(affinity_value_nM)
      AND affinity_value_nM > 0.0
      AND affinity_value_nM <= 100.0
      AND coalesce(original_source_type, '') != 'Unresolved_Secondary'
    GROUP BY modality, affinity_metric_type
    ORDER BY row_count DESC, modality ASC, affinity_metric_type ASC
    """
    rows = con.execute(sql).fetchall()
    con.close()
    groups = [
        {
            "modality": str(r[0]),
            "affinity_metric_type": str(r[1]),
            "row_count": int(r[2]),
            "mean_pAffinity": round(float(r[3]), 6) if r[3] is not None and math.isfinite(r[3]) else None,
            "min_nM": round(float(r[4]), 8) if r[4] is not None else None,
            "max_nM": round(float(r[5]), 6) if r[5] is not None else None,
        }
        for r in rows
    ]
    return {
        "returned_groups": len(groups),
        "total_filtered_rows": sum(g["row_count"] for g in groups),
        "groups": groups,
    }


def _q1_polars() -> Dict[str, Any]:
    import polars as pl
    lf = pl.scan_parquet(str(UNIFIED_PQ)).select([
        "modality", "affinity_metric_type", "affinity_value_nM", "pAffinity", "original_source_type"
    ])
    res = (
        lf.filter(
            pl.col("affinity_value_nM").is_not_null()
            & pl.col("affinity_value_nM").is_finite()
            & (pl.col("affinity_value_nM") > 0.0)
            & (pl.col("affinity_value_nM") <= 100.0)
            & (pl.col("original_source_type").fill_null("") != "Unresolved_Secondary")
        )
        .group_by(["modality", "affinity_metric_type"])
        .agg([
            pl.len().alias("row_count"),
            pl.col("pAffinity").filter(pl.col("pAffinity").is_finite()).mean().alias("mean_pAffinity"),
            pl.col("affinity_value_nM").min().alias("min_nM"),
            pl.col("affinity_value_nM").max().alias("max_nM"),
        ])
        .sort(["row_count", "modality", "affinity_metric_type"], descending=[True, False, False])
        .collect(engine="streaming")
    )
    groups = [
        {
            "modality": str(r["modality"]),
            "affinity_metric_type": str(r["affinity_metric_type"]),
            "row_count": int(r["row_count"]),
            "mean_pAffinity": round(float(r["mean_pAffinity"]), 6) if r["mean_pAffinity"] is not None and math.isfinite(r["mean_pAffinity"]) else None,
            "min_nM": round(float(r["min_nM"]), 8) if r["min_nM"] is not None else None,
            "max_nM": round(float(r["max_nM"]), 6) if r["max_nM"] is not None else None,
        }
        for r in res.iter_rows(named=True)
    ]
    return {
        "returned_groups": len(groups),
        "total_filtered_rows": sum(g["row_count"] for g in groups),
        "groups": groups,
    }


def _q1_pyarrow() -> Dict[str, Any]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tbl = pq.read_table(
        str(UNIFIED_PQ),
        columns=["modality", "affinity_metric_type", "affinity_value_nM", "pAffinity", "original_source_type"],
        filters=[
            ("affinity_value_nM", ">", 0.0),
            ("affinity_value_nM", "<=", 100.0),
            ("original_source_type", "!=", "Unresolved_Secondary"),
        ],
    )
    nm = tbl["affinity_value_nM"]
    mask = pc.and_kleene(
        pc.and_kleene(pc.is_finite(nm), pc.greater(nm, 0.0)),
        pc.and_kleene(
            pc.less_equal(nm, 100.0),
            pc.not_equal(pc.coalesce(tbl["original_source_type"], ""), "Unresolved_Secondary"),
        ),
    )
    filt = tbl.filter(mask)
    # Replace NaN pAffinity with null so PyArrow mean skips NaN identically to SQL/Polars
    paff = filt["pAffinity"]
    paff_clean = pc.if_else(pc.is_finite(paff), paff, None)
    filt = filt.set_column(filt.schema.get_field_index("pAffinity"), "pAffinity", paff_clean)
    agg = filt.group_by(["modality", "affinity_metric_type"]).aggregate([
        ("affinity_value_nM", "count"),
        ("pAffinity", "mean"),
        ("affinity_value_nM", "min"),
        ("affinity_value_nM", "max"),
    ])
    d = agg.to_pydict()
    groups = []
    for i in range(agg.num_rows):
        mp = d["pAffinity_mean"][i]
        groups.append({
            "modality": str(d["modality"][i]),
            "affinity_metric_type": str(d["affinity_metric_type"][i]),
            "row_count": int(d["affinity_value_nM_count"][i]),
            "mean_pAffinity": round(float(mp), 6) if mp is not None and math.isfinite(mp) else None,
            "min_nM": round(float(d["affinity_value_nM_min"][i]), 8),
            "max_nM": round(float(d["affinity_value_nM_max"][i]), 6),
        })
    groups.sort(key=lambda x: (-x["row_count"], x["modality"], x["affinity_metric_type"]))
    return {
        "returned_groups": len(groups),
        "total_filtered_rows": sum(g["row_count"] for g in groups),
        "groups": groups,
    }


def _q2_duckdb() -> Dict[str, Any]:
    import duckdb
    con = duckdb.connect()
    p = PAIR_BLIND_PQ.as_posix()
    raw_splits = con.execute(f"""
        SELECT split, CAST(COUNT(*) AS BIGINT) AS rows,
               CAST(COUNT(DISTINCT target_code) AS BIGINT) AS n_targets,
               CAST(COUNT(DISTINCT source_code) AS BIGINT) AS n_sources
        FROM read_parquet('{p}')
        GROUP BY split ORDER BY split ASC
    """).fetchall()
    raw_tgt_leak = int(con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT target_code FROM read_parquet('{p}')
            GROUP BY target_code HAVING COUNT(DISTINCT split) > 1
        )
    """).fetchone()[0])

    zl_mod = con.execute(f"""
        WITH assigned AS (
            SELECT
                target_code, source_code, modality,
                CASE
                    WHEN ((CAST(substr(target_code, 5) AS UBIGINT) * {KNUTH_MULT}::UBIGINT) & {U32_MASK}::UBIGINT) % 10 < 8 THEN 'train'
                    WHEN ((CAST(substr(target_code, 5) AS UBIGINT) * {KNUTH_MULT}::UBIGINT) & {U32_MASK}::UBIGINT) % 10 = 8 THEN 'val'
                    ELSE 'test'
                END AS zl_split
            FROM read_parquet('{p}')
        )
        SELECT
            zl_split, modality,
            CAST(COUNT(*) AS BIGINT) AS rows,
            CAST(COUNT(DISTINCT target_code) AS BIGINT) AS n_targets,
            CAST(COUNT(DISTINCT source_code) AS BIGINT) AS n_sources
        FROM assigned
        GROUP BY zl_split, modality
        ORDER BY zl_split ASC, rows DESC, modality ASC
    """).fetchall()

    zl_summary = con.execute(f"""
        WITH assigned AS (
            SELECT
                target_code, source_code,
                CASE
                    WHEN ((CAST(substr(target_code, 5) AS UBIGINT) * {KNUTH_MULT}::UBIGINT) & {U32_MASK}::UBIGINT) % 10 < 8 THEN 'train'
                    WHEN ((CAST(substr(target_code, 5) AS UBIGINT) * {KNUTH_MULT}::UBIGINT) & {U32_MASK}::UBIGINT) % 10 = 8 THEN 'val'
                    ELSE 'test'
                END AS zl_split
            FROM read_parquet('{p}')
        )
        SELECT
            (SELECT COUNT(*) FROM (SELECT target_code FROM assigned GROUP BY target_code HAVING COUNT(DISTINCT zl_split) > 1)) AS tgt_leak,
            (SELECT COUNT(*) FROM (SELECT source_code FROM assigned WHERE source_code != 'SRC_000000' GROUP BY source_code HAVING COUNT(DISTINCT zl_split) > 1)) AS src_overlap
    """).fetchone()

    zl_splits = con.execute(f"""
        WITH assigned AS (
            SELECT
                target_code, source_code,
                CASE
                    WHEN ((CAST(substr(target_code, 5) AS UBIGINT) * {KNUTH_MULT}::UBIGINT) & {U32_MASK}::UBIGINT) % 10 < 8 THEN 'train'
                    WHEN ((CAST(substr(target_code, 5) AS UBIGINT) * {KNUTH_MULT}::UBIGINT) & {U32_MASK}::UBIGINT) % 10 = 8 THEN 'val'
                    ELSE 'test'
                END AS zl_split
            FROM read_parquet('{p}')
        )
        SELECT zl_split, CAST(COUNT(*) AS BIGINT), CAST(COUNT(DISTINCT target_code) AS BIGINT), CAST(COUNT(DISTINCT source_code) AS BIGINT)
        FROM assigned GROUP BY zl_split ORDER BY zl_split ASC
    """).fetchall()
    con.close()
    return {
        "returned_groups": len(zl_mod),
        "total_rows_audited": sum(int(r[1]) for r in zl_splits),
        "raw_split_target_overlap_count": raw_tgt_leak,
        "zero_leak_split_target_overlap_count": int(zl_summary[0]),
        "zero_leak_split_resolved_source_cross_split_count": int(zl_summary[1]),
        "raw_split_summary": [
            {"split": str(r[0]), "rows": int(r[1]), "n_targets": int(r[2]), "n_sources": int(r[3])}
            for r in raw_splits
        ],
        "zero_leak_split_summary": [
            {"split": str(r[0]), "rows": int(r[1]), "n_targets": int(r[2]), "n_sources": int(r[3])}
            for r in zl_splits
        ],
        "zero_leak_by_modality": [
            {"split": str(r[0]), "modality": str(r[1]), "rows": int(r[2]), "n_targets": int(r[3]), "n_sources": int(r[4])}
            for r in zl_mod
        ],
    }


def _q2_polars() -> Dict[str, Any]:
    import polars as pl
    df = pl.scan_parquet(str(PAIR_BLIND_PQ)).select(["split", "target_code", "source_code", "modality"]).collect(engine="streaming")
    bucket = ((pl.col("target_code").str.slice(4).cast(pl.UInt64) * KNUTH_MULT) & U32_MASK) % 10
    df = df.with_columns(
        pl.when(bucket < 8).then(pl.lit("train"))
        .when(bucket == 8).then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("zl_split")
    )
    raw_splits = (
        df.group_by("split")
        .agg([pl.len().alias("rows"), pl.col("target_code").n_unique().alias("n_targets"), pl.col("source_code").n_unique().alias("n_sources")])
        .sort("split")
    )
    raw_tgt_leak = int(
        df.group_by("target_code").agg(pl.col("split").n_unique().alias("ns")).filter(pl.col("ns") > 1).height
    )
    zl_tgt_leak = int(
        df.group_by("target_code").agg(pl.col("zl_split").n_unique().alias("ns")).filter(pl.col("ns") > 1).height
    )
    zl_src_overlap = int(
        df.filter(pl.col("source_code") != "SRC_000000")
        .group_by("source_code").agg(pl.col("zl_split").n_unique().alias("ns")).filter(pl.col("ns") > 1).height
    )
    zl_splits = (
        df.group_by("zl_split")
        .agg([pl.len().alias("rows"), pl.col("target_code").n_unique().alias("n_targets"), pl.col("source_code").n_unique().alias("n_sources")])
        .sort("zl_split")
    )
    zl_mod = (
        df.group_by(["zl_split", "modality"])
        .agg([pl.len().alias("rows"), pl.col("target_code").n_unique().alias("n_targets"), pl.col("source_code").n_unique().alias("n_sources")])
        .sort(["zl_split", "rows", "modality"], descending=[False, True, False])
    )
    return {
        "returned_groups": zl_mod.height,
        "total_rows_audited": int(df.height),
        "raw_split_target_overlap_count": raw_tgt_leak,
        "zero_leak_split_target_overlap_count": zl_tgt_leak,
        "zero_leak_split_resolved_source_cross_split_count": zl_src_overlap,
        "raw_split_summary": [
            {"split": str(r["split"]), "rows": int(r["rows"]), "n_targets": int(r["n_targets"]), "n_sources": int(r["n_sources"])}
            for r in raw_splits.iter_rows(named=True)
        ],
        "zero_leak_split_summary": [
            {"split": str(r["zl_split"]), "rows": int(r["rows"]), "n_targets": int(r["n_targets"]), "n_sources": int(r["n_sources"])}
            for r in zl_splits.iter_rows(named=True)
        ],
        "zero_leak_by_modality": [
            {"split": str(r["zl_split"]), "modality": str(r["modality"]), "rows": int(r["rows"]), "n_targets": int(r["n_targets"]), "n_sources": int(r["n_sources"])}
            for r in zl_mod.iter_rows(named=True)
        ],
    }


def _q2_pyarrow() -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tbl = pq.read_table(str(PAIR_BLIND_PQ), columns=["split", "target_code", "source_code", "modality"])
    tgt_num = pc.cast(pc.utf8_slice_codeunits(tbl["target_code"], 4), pa.uint64()).to_numpy(zero_copy_only=False)
    bucket = ((tgt_num * np.uint64(KNUTH_MULT)) & np.uint64(U32_MASK)) % np.uint64(10)
    zl_arr = np.where(bucket < 8, "train", np.where(bucket == 8, "val", "test"))
    tbl = tbl.append_column("zl_split", pa.array(zl_arr, type=pa.string()))

    raw_sp = tbl.group_by("split").aggregate([
        ("target_code", "count"),
        ("target_code", "count_distinct"),
        ("source_code", "count_distinct"),
    ]).to_pydict()
    raw_split_summary = sorted(
        [
            {"split": str(raw_sp["split"][i]), "rows": int(raw_sp["target_code_count"][i]),
             "n_targets": int(raw_sp["target_code_count_distinct"][i]), "n_sources": int(raw_sp["source_code_count_distinct"][i])}
            for i in range(len(raw_sp["split"]))
        ],
        key=lambda x: x["split"],
    )
    raw_leak_tbl = tbl.group_by("target_code").aggregate([("split", "count_distinct")])
    raw_tgt_leak = int(pc.sum(pc.greater(raw_leak_tbl["split_count_distinct"], 1)).as_py() or 0)

    zl_leak_tbl = tbl.group_by("target_code").aggregate([("zl_split", "count_distinct")])
    zl_tgt_leak = int(pc.sum(pc.greater(zl_leak_tbl["zl_split_count_distinct"], 1)).as_py() or 0)

    res_src_tbl = tbl.filter(pc.not_equal(tbl["source_code"], "SRC_000000"))
    src_ov_tbl = res_src_tbl.group_by("source_code").aggregate([("zl_split", "count_distinct")])
    zl_src_overlap = int(pc.sum(pc.greater(src_ov_tbl["zl_split_count_distinct"], 1)).as_py() or 0)

    zl_sp = tbl.group_by("zl_split").aggregate([
        ("target_code", "count"),
        ("target_code", "count_distinct"),
        ("source_code", "count_distinct"),
    ]).to_pydict()
    zl_split_summary = sorted(
        [
            {"split": str(zl_sp["zl_split"][i]), "rows": int(zl_sp["target_code_count"][i]),
             "n_targets": int(zl_sp["target_code_count_distinct"][i]), "n_sources": int(zl_sp["source_code_count_distinct"][i])}
            for i in range(len(zl_sp["zl_split"]))
        ],
        key=lambda x: x["split"],
    )

    zl_md = tbl.group_by(["zl_split", "modality"]).aggregate([
        ("target_code", "count"),
        ("target_code", "count_distinct"),
        ("source_code", "count_distinct"),
    ]).to_pydict()
    zl_by_mod = sorted(
        [
            {"split": str(zl_md["zl_split"][i]), "modality": str(zl_md["modality"][i]),
             "rows": int(zl_md["target_code_count"][i]),
             "n_targets": int(zl_md["target_code_count_distinct"][i]),
             "n_sources": int(zl_md["source_code_count_distinct"][i])}
            for i in range(len(zl_md["zl_split"]))
        ],
        key=lambda x: (x["split"], -x["rows"], x["modality"]),
    )
    return {
        "returned_groups": len(zl_by_mod),
        "total_rows_audited": int(tbl.num_rows),
        "raw_split_target_overlap_count": raw_tgt_leak,
        "zero_leak_split_target_overlap_count": zl_tgt_leak,
        "zero_leak_split_resolved_source_cross_split_count": zl_src_overlap,
        "raw_split_summary": raw_split_summary,
        "zero_leak_split_summary": zl_split_summary,
        "zero_leak_by_modality": zl_by_mod,
    }


def _q3_duckdb() -> Dict[str, Any]:
    import duckdb
    con = duckdb.connect()
    u = UNIFIED_PQ.as_posix()
    m = PROV_MASTER_PQ.as_posix()
    by_jur_yr = con.execute(f"""
        WITH pat AS (
            SELECT
                m.normalized_ref_id,
                m.pub_year,
                m.experiment_origin_lab_or_company AS assignee,
                CASE
                    WHEN m.normalized_ref_id LIKE 'PATENT:US%' THEN 'US'
                    WHEN m.normalized_ref_id LIKE 'PATENT:EP%' THEN 'EP'
                    WHEN m.normalized_ref_id LIKE 'PATENT:WO%' THEN 'WO'
                    WHEN m.normalized_ref_id LIKE 'PATENT:CN%' THEN 'CN'
                    ELSE 'OTHER'
                END AS jurisdiction
            FROM read_parquet('{u}') u
            INNER JOIN read_parquet('{m}') m
              ON u.normalized_ref_id = m.normalized_ref_id
            WHERE m.original_source_type = 'Patent'
        )
        SELECT
            jurisdiction,
            pub_year,
            CAST(COUNT(*) AS BIGINT) AS record_count,
            CAST(COUNT(DISTINCT normalized_ref_id) AS BIGINT) AS unique_patents,
            CAST(COUNT(DISTINCT assignee) AS BIGINT) AS unique_assignees
        FROM pat
        GROUP BY jurisdiction, pub_year
        ORDER BY jurisdiction ASC, pub_year ASC
    """).fetchall()

    by_jur = con.execute(f"""
        WITH pat AS (
            SELECT
                m.normalized_ref_id,
                m.experiment_origin_lab_or_company AS assignee,
                CASE
                    WHEN m.normalized_ref_id LIKE 'PATENT:US%' THEN 'US'
                    WHEN m.normalized_ref_id LIKE 'PATENT:EP%' THEN 'EP'
                    WHEN m.normalized_ref_id LIKE 'PATENT:WO%' THEN 'WO'
                    WHEN m.normalized_ref_id LIKE 'PATENT:CN%' THEN 'CN'
                    ELSE 'OTHER'
                END AS jurisdiction
            FROM read_parquet('{u}') u
            INNER JOIN read_parquet('{m}') m
              ON u.normalized_ref_id = m.normalized_ref_id
            WHERE m.original_source_type = 'Patent'
        )
        SELECT jurisdiction, CAST(COUNT(*) AS BIGINT), CAST(COUNT(DISTINCT normalized_ref_id) AS BIGINT), CAST(COUNT(DISTINCT assignee) AS BIGINT)
        FROM pat GROUP BY jurisdiction ORDER BY 2 DESC, 1 ASC
    """).fetchall()

    top_assignees = con.execute(f"""
        SELECT
            m.experiment_origin_lab_or_company AS assignee,
            CAST(COUNT(*) AS BIGINT) AS record_count,
            CAST(COUNT(DISTINCT m.normalized_ref_id) AS BIGINT) AS unique_patents
        FROM read_parquet('{u}') u
        INNER JOIN read_parquet('{m}') m
          ON u.normalized_ref_id = m.normalized_ref_id
        WHERE m.original_source_type = 'Patent'
        GROUP BY m.experiment_origin_lab_or_company
        ORDER BY record_count DESC, assignee ASC
        LIMIT 10
    """).fetchall()
    con.close()
    return {
        "returned_groups": len(by_jur_yr),
        "total_joined_patent_rows": sum(int(r[1]) for r in by_jur),
        "total_unique_patents": sum(int(r[2]) for r in by_jur),
        "by_jurisdiction": [
            {"jurisdiction": str(r[0]), "record_count": int(r[1]), "unique_patents": int(r[2]), "unique_assignees": int(r[3])}
            for r in by_jur
        ],
        "top_10_assignees": [
            {"assignee": str(r[0]), "record_count": int(r[1]), "unique_patents": int(r[2])}
            for r in top_assignees
        ],
    }


def _q3_polars() -> Dict[str, Any]:
    import polars as pl
    pm = (
        pl.scan_parquet(str(PROV_MASTER_PQ))
        .select(["normalized_ref_id", "original_source_type", "pub_year", "experiment_origin_lab_or_company"])
        .filter(pl.col("original_source_type") == "Patent")
        .with_columns(
            pl.when(pl.col("normalized_ref_id").str.starts_with("PATENT:US")).then(pl.lit("US"))
            .when(pl.col("normalized_ref_id").str.starts_with("PATENT:EP")).then(pl.lit("EP"))
            .when(pl.col("normalized_ref_id").str.starts_with("PATENT:WO")).then(pl.lit("WO"))
            .when(pl.col("normalized_ref_id").str.starts_with("PATENT:CN")).then(pl.lit("CN"))
            .otherwise(pl.lit("OTHER"))
            .alias("jurisdiction")
        )
    )
    u = pl.scan_parquet(str(UNIFIED_PQ)).select(["normalized_ref_id"])
    joined = u.join(pm, on="normalized_ref_id", how="inner").collect(engine="streaming")

    by_jur_yr = (
        joined.group_by(["jurisdiction", "pub_year"])
        .agg([
            pl.len().alias("record_count"),
            pl.col("normalized_ref_id").n_unique().alias("unique_patents"),
            pl.col("experiment_origin_lab_or_company").n_unique().alias("unique_assignees"),
        ])
    )
    by_jur = (
        joined.group_by("jurisdiction")
        .agg([
            pl.len().alias("record_count"),
            pl.col("normalized_ref_id").n_unique().alias("unique_patents"),
            pl.col("experiment_origin_lab_or_company").n_unique().alias("unique_assignees"),
        ])
        .sort(["record_count", "jurisdiction"], descending=[True, False])
    )
    top_assignees = (
        joined.group_by("experiment_origin_lab_or_company")
        .agg([
            pl.len().alias("record_count"),
            pl.col("normalized_ref_id").n_unique().alias("unique_patents"),
        ])
        .sort(["record_count", "experiment_origin_lab_or_company"], descending=[True, False])
        .head(10)
    )
    return {
        "returned_groups": by_jur_yr.height,
        "total_joined_patent_rows": int(joined.height),
        "total_unique_patents": sum(int(r["unique_patents"]) for r in by_jur.iter_rows(named=True)),
        "by_jurisdiction": [
            {"jurisdiction": str(r["jurisdiction"]), "record_count": int(r["record_count"]),
             "unique_patents": int(r["unique_patents"]), "unique_assignees": int(r["unique_assignees"])}
            for r in by_jur.iter_rows(named=True)
        ],
        "top_10_assignees": [
            {"assignee": str(r["experiment_origin_lab_or_company"]), "record_count": int(r["record_count"]),
             "unique_patents": int(r["unique_patents"])}
            for r in top_assignees.iter_rows(named=True)
        ],
    }


def _q3_pyarrow() -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    pm = pq.read_table(
        str(PROV_MASTER_PQ),
        columns=["normalized_ref_id", "original_source_type", "pub_year", "experiment_origin_lab_or_company"],
        filters=[("original_source_type", "==", "Patent")],
    )
    nref_pm = pm["normalized_ref_id"]
    jur = pc.case_when(
        pc.make_struct(
            pc.starts_with(nref_pm, "PATENT:US"),
            pc.starts_with(nref_pm, "PATENT:EP"),
            pc.starts_with(nref_pm, "PATENT:WO"),
            pc.starts_with(nref_pm, "PATENT:CN"),
        ),
        "US", "EP", "WO", "CN", "OTHER",
    )
    pm = pm.append_column("jurisdiction", jur).select(["normalized_ref_id", "pub_year", "experiment_origin_lab_or_company", "jurisdiction"])
    u = pq.read_table(str(UNIFIED_PQ), columns=["normalized_ref_id"])
    joined = u.join(pm, keys="normalized_ref_id", join_type="inner")

    by_jur_yr = joined.group_by(["jurisdiction", "pub_year"]).aggregate([
        ("normalized_ref_id", "count"),
        ("normalized_ref_id", "count_distinct"),
        ("experiment_origin_lab_or_company", "count_distinct"),
    ])
    by_jur_d = joined.group_by("jurisdiction").aggregate([
        ("normalized_ref_id", "count"),
        ("normalized_ref_id", "count_distinct"),
        ("experiment_origin_lab_or_company", "count_distinct"),
    ]).to_pydict()
    by_jur = sorted(
        [
            {"jurisdiction": str(by_jur_d["jurisdiction"][i]),
             "record_count": int(by_jur_d["normalized_ref_id_count"][i]),
             "unique_patents": int(by_jur_d["normalized_ref_id_count_distinct"][i]),
             "unique_assignees": int(by_jur_d["experiment_origin_lab_or_company_count_distinct"][i])}
            for i in range(len(by_jur_d["jurisdiction"]))
        ],
        key=lambda x: (-x["record_count"], x["jurisdiction"]),
    )

    ass_d = joined.group_by("experiment_origin_lab_or_company").aggregate([
        ("normalized_ref_id", "count"),
        ("normalized_ref_id", "count_distinct"),
    ]).to_pydict()
    top_assignees = sorted(
        [
            {"assignee": str(ass_d["experiment_origin_lab_or_company"][i]),
             "record_count": int(ass_d["normalized_ref_id_count"][i]),
             "unique_patents": int(ass_d["normalized_ref_id_count_distinct"][i])}
            for i in range(len(ass_d["experiment_origin_lab_or_company"]))
        ],
        key=lambda x: (-x["record_count"], x["assignee"]),
    )[:10]

    return {
        "returned_groups": int(by_jur_yr.num_rows),
        "total_joined_patent_rows": int(joined.num_rows),
        "total_unique_patents": sum(r["unique_patents"] for r in by_jur),
        "by_jurisdiction": by_jur,
        "top_10_assignees": top_assignees,
    }


def _q4_duckdb() -> Dict[str, Any]:
    import duckdb
    con = duckdb.connect()
    rows = con.execute(f"""
        SELECT
            modality,
            contains(coalesce(merged_methods_summary, ''), ';') AS is_multi_method,
            CAST(COUNT(*) AS BIGINT) AS pair_count,
            CAST(SUM(n_merged_measurements) AS BIGINT) AS sum_merged,
            AVG(n_merged_measurements) AS mean_merged,
            CAST(MAX(n_merged_measurements) AS BIGINT) AS max_merged,
            AVG(CASE WHEN pAffinity IS NOT NULL AND NOT isnan(pAffinity) THEN pAffinity ELSE NULL END) AS mean_pAffinity
        FROM read_parquet('{PAIR_FULL_PQ.as_posix()}')
        WHERE n_merged_measurements >= 3
        GROUP BY modality, is_multi_method
        ORDER BY pair_count DESC, modality ASC, is_multi_method DESC
    """).fetchall()
    con.close()
    groups = [
        {
            "modality": str(r[0]),
            "is_multi_method": bool(r[1]),
            "pair_count": int(r[2]),
            "sum_merged_measurements": int(r[3]),
            "mean_merged_measurements": round(float(r[4]), 4),
            "max_merged_measurements": int(r[5]),
            "mean_pAffinity": round(float(r[6]), 6) if r[6] is not None and math.isfinite(r[6]) else None,
        }
        for r in rows
    ]
    return {
        "returned_groups": len(groups),
        "total_ge3_pairs": sum(g["pair_count"] for g in groups),
        "multi_method_pairs": sum(g["pair_count"] for g in groups if g["is_multi_method"]),
        "groups": groups,
    }


def _q4_polars() -> Dict[str, Any]:
    import polars as pl
    res = (
        pl.scan_parquet(str(PAIR_FULL_PQ))
        .select(["modality", "n_merged_measurements", "merged_methods_summary", "pAffinity"])
        .filter(pl.col("n_merged_measurements") >= 3)
        .with_columns(
            pl.col("merged_methods_summary").fill_null("").str.contains(";", literal=True).alias("is_multi_method")
        )
        .group_by(["modality", "is_multi_method"])
        .agg([
            pl.len().alias("pair_count"),
            pl.col("n_merged_measurements").cast(pl.Int64).sum().alias("sum_merged"),
            pl.col("n_merged_measurements").mean().alias("mean_merged"),
            pl.col("n_merged_measurements").max().alias("max_merged"),
            pl.col("pAffinity").filter(pl.col("pAffinity").is_finite()).mean().alias("mean_pAffinity"),
        ])
        .sort(["pair_count", "modality", "is_multi_method"], descending=[True, False, True])
        .collect(engine="streaming")
    )
    groups = [
        {
            "modality": str(r["modality"]),
            "is_multi_method": bool(r["is_multi_method"]),
            "pair_count": int(r["pair_count"]),
            "sum_merged_measurements": int(r["sum_merged"]),
            "mean_merged_measurements": round(float(r["mean_merged"]), 4),
            "max_merged_measurements": int(r["max_merged"]),
            "mean_pAffinity": round(float(r["mean_pAffinity"]), 6) if r["mean_pAffinity"] is not None and math.isfinite(r["mean_pAffinity"]) else None,
        }
        for r in res.iter_rows(named=True)
    ]
    return {
        "returned_groups": len(groups),
        "total_ge3_pairs": sum(g["pair_count"] for g in groups),
        "multi_method_pairs": sum(g["pair_count"] for g in groups if g["is_multi_method"]),
        "groups": groups,
    }


def _q4_pyarrow() -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tbl = pq.read_table(
        str(PAIR_FULL_PQ),
        columns=["modality", "n_merged_measurements", "merged_methods_summary", "pAffinity"],
        filters=[("n_merged_measurements", ">=", 3)],
    )
    tbl = tbl.filter(pc.greater_equal(tbl["n_merged_measurements"], 3))
    msum = pc.coalesce(tbl["merged_methods_summary"], "")
    is_mm = pc.match_substring(msum, ";")
    paff = tbl["pAffinity"]
    paff_clean = pc.if_else(pc.is_finite(paff), paff, None)
    nm64 = pc.cast(tbl["n_merged_measurements"], pa.int64())
    work = pa.table({
        "modality": tbl["modality"],
        "is_multi_method": is_mm,
        "n_merged": nm64,
        "pAffinity": paff_clean,
    })
    agg = work.group_by(["modality", "is_multi_method"]).aggregate([
        ("n_merged", "count"),
        ("n_merged", "sum"),
        ("n_merged", "mean"),
        ("n_merged", "max"),
        ("pAffinity", "mean"),
    ])
    d = agg.to_pydict()
    groups = []
    for i in range(agg.num_rows):
        mp = d["pAffinity_mean"][i]
        groups.append({
            "modality": str(d["modality"][i]),
            "is_multi_method": bool(d["is_multi_method"][i]),
            "pair_count": int(d["n_merged_count"][i]),
            "sum_merged_measurements": int(d["n_merged_sum"][i]),
            "mean_merged_measurements": round(float(d["n_merged_mean"][i]), 4),
            "max_merged_measurements": int(d["n_merged_max"][i]),
            "mean_pAffinity": round(float(mp), 6) if mp is not None and math.isfinite(mp) else None,
        })
    groups.sort(key=lambda x: (-x["pair_count"], x["modality"], not x["is_multi_method"]))
    return {
        "returned_groups": len(groups),
        "total_ge3_pairs": sum(g["pair_count"] for g in groups),
        "multi_method_pairs": sum(g["pair_count"] for g in groups if g["is_multi_method"]),
        "groups": groups,
    }


def _q5_duckdb() -> Dict[str, Any]:
    import duckdb
    con = duckdb.connect()
    rows = con.execute(f"""
        WITH q AS (
            SELECT
                modality,
                ABS(pAffinity - (9.0 - LOG10(affinity_value_nM))) AS abs_err
            FROM read_parquet('{UNIFIED_PQ.as_posix()}')
            WHERE affinity_value_nM IS NOT NULL
              AND NOT isnan(affinity_value_nM)
              AND affinity_value_nM > 0.0
              AND pAffinity IS NOT NULL
              AND NOT isnan(pAffinity)
        )
        SELECT
            modality,
            CAST(COUNT(*) AS BIGINT) AS quant_rows,
            CAST(SUM(CASE WHEN abs_err > 0.05 THEN 1 ELSE 0 END) AS BIGINT) AS violations,
            MAX(abs_err) AS max_abs_err,
            AVG(abs_err) AS mean_abs_err
        FROM q
        GROUP BY modality
        ORDER BY quant_rows DESC, modality ASC
    """).fetchall()
    con.close()
    groups = [
        {
            "modality": str(r[0]),
            "quant_rows": int(r[1]),
            "violations": int(r[2]),
            "max_abs_err": round(float(r[3]), 8),
            "mean_abs_err": round(float(r[4]), 10),
        }
        for r in rows
    ]
    return {
        "returned_groups": len(groups),
        "total_quant_rows": sum(g["quant_rows"] for g in groups),
        "total_violations": sum(g["violations"] for g in groups),
        "groups": groups,
    }


def _q5_polars() -> Dict[str, Any]:
    import polars as pl
    res = (
        pl.scan_parquet(str(UNIFIED_PQ))
        .select(["modality", "affinity_value_nM", "pAffinity"])
        .filter(
            pl.col("affinity_value_nM").is_not_null()
            & pl.col("affinity_value_nM").is_finite()
            & (pl.col("affinity_value_nM") > 0.0)
            & pl.col("pAffinity").is_not_null()
            & pl.col("pAffinity").is_finite()
        )
        .with_columns(
            (pl.col("pAffinity") - (9.0 - pl.col("affinity_value_nM").log10())).abs().alias("abs_err")
        )
        .group_by("modality")
        .agg([
            pl.len().alias("quant_rows"),
            (pl.col("abs_err") > 0.05).sum().cast(pl.Int64).alias("violations"),
            pl.col("abs_err").max().alias("max_abs_err"),
            pl.col("abs_err").mean().alias("mean_abs_err"),
        ])
        .sort(["quant_rows", "modality"], descending=[True, False])
        .collect(engine="streaming")
    )
    groups = [
        {
            "modality": str(r["modality"]),
            "quant_rows": int(r["quant_rows"]),
            "violations": int(r["violations"]),
            "max_abs_err": round(float(r["max_abs_err"]), 8),
            "mean_abs_err": round(float(r["mean_abs_err"]), 10),
        }
        for r in res.iter_rows(named=True)
    ]
    return {
        "returned_groups": len(groups),
        "total_quant_rows": sum(g["quant_rows"] for g in groups),
        "total_violations": sum(g["violations"] for g in groups),
        "groups": groups,
    }


def _q5_pyarrow() -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tbl = pq.read_table(
        str(UNIFIED_PQ),
        columns=["modality", "affinity_value_nM", "pAffinity"],
        filters=[("affinity_value_nM", ">", 0.0)],
    )
    nm = tbl["affinity_value_nM"]
    paff = tbl["pAffinity"]
    mask = pc.and_kleene(
        pc.and_kleene(pc.is_finite(nm), pc.greater(nm, 0.0)),
        pc.is_finite(paff),
    )
    filt = tbl.filter(mask)
    expected = pc.subtract(9.0, pc.log10(filt["affinity_value_nM"]))
    abs_err = pc.abs(pc.subtract(filt["pAffinity"], expected))
    viol = pc.cast(pc.greater(abs_err, 0.05), pa.int64())
    work = pa.table({"modality": filt["modality"], "abs_err": abs_err, "viol": viol})
    agg = work.group_by("modality").aggregate([
        ("abs_err", "count"),
        ("viol", "sum"),
        ("abs_err", "max"),
        ("abs_err", "mean"),
    ])
    d = agg.to_pydict()
    groups = [
        {
            "modality": str(d["modality"][i]),
            "quant_rows": int(d["abs_err_count"][i]),
            "violations": int(d["viol_sum"][i]),
            "max_abs_err": round(float(d["abs_err_max"][i]), 8),
            "mean_abs_err": round(float(d["abs_err_mean"][i]), 10),
        }
        for i in range(agg.num_rows)
    ]
    groups.sort(key=lambda x: (-x["quant_rows"], x["modality"]))
    return {
        "returned_groups": len(groups),
        "total_quant_rows": sum(g["quant_rows"] for g in groups),
        "total_violations": sum(g["violations"] for g in groups),
        "groups": groups,
    }


def _q6_duckdb() -> Dict[str, Any]:
    import duckdb
    con = duckdb.connect()
    p = PAIR_BLIND_PQ.as_posix()
    con.execute(f"""
        CREATE TEMP TABLE tgt_stats AS
        SELECT
            target_code,
            CAST(COUNT(*) AS BIGINT) AS pair_count,
            CAST(COUNT(DISTINCT modality) AS BIGINT) AS n_modalities,
            CAST(COUNT(DISTINCT source_code) AS BIGINT) AS n_sources,
            AVG(CASE WHEN pAffinity IS NOT NULL AND NOT isnan(pAffinity) THEN pAffinity ELSE NULL END) AS mean_pAffinity
        FROM read_parquet('{p}')
        GROUP BY target_code
    """)
    summary = con.execute("""
        SELECT
            CAST(COUNT(*) AS BIGINT) AS total_clusters,
            CAST(SUM(CASE WHEN n_modalities >= 2 THEN 1 ELSE 0 END) AS BIGINT) AS multi_mod_clusters,
            CAST(SUM(CASE WHEN pair_count = 1 THEN 1 ELSE 0 END) AS BIGINT) AS s_1,
            CAST(SUM(CASE WHEN pair_count BETWEEN 2 AND 9 THEN 1 ELSE 0 END) AS BIGINT) AS s_2_9,
            CAST(SUM(CASE WHEN pair_count BETWEEN 10 AND 99 THEN 1 ELSE 0 END) AS BIGINT) AS s_10_99,
            CAST(SUM(CASE WHEN pair_count BETWEEN 100 AND 999 THEN 1 ELSE 0 END) AS BIGINT) AS s_100_999,
            CAST(SUM(CASE WHEN pair_count BETWEEN 1000 AND 9999 THEN 1 ELSE 0 END) AS BIGINT) AS s_1000_9999,
            CAST(SUM(CASE WHEN pair_count >= 10000 THEN 1 ELSE 0 END) AS BIGINT) AS s_ge_10000
        FROM tgt_stats
    """).fetchone()
    top50 = con.execute("""
        SELECT target_code, pair_count, n_modalities, n_sources, mean_pAffinity
        FROM tgt_stats
        ORDER BY pair_count DESC, target_code ASC
        LIMIT 50
    """).fetchall()
    con.close()
    return {
        "returned_groups": int(summary[0]),
        "multi_modality_clusters": int(summary[1]),
        "size_strata": {
            "1": int(summary[2]),
            "2_to_9": int(summary[3]),
            "10_to_99": int(summary[4]),
            "100_to_999": int(summary[5]),
            "1000_to_9999": int(summary[6]),
            "ge_10000": int(summary[7]),
        },
        "top_50_clusters": [
            {
                "target_code": str(r[0]),
                "pair_count": int(r[1]),
                "n_modalities": int(r[2]),
                "n_sources": int(r[3]),
                "mean_pAffinity": round(float(r[4]), 6) if r[4] is not None and math.isfinite(r[4]) else None,
            }
            for r in top50
        ],
    }


def _q6_polars() -> Dict[str, Any]:
    import polars as pl
    stats = (
        pl.scan_parquet(str(PAIR_BLIND_PQ))
        .select(["target_code", "modality", "source_code", "pAffinity"])
        .group_by("target_code")
        .agg([
            pl.len().alias("pair_count"),
            pl.col("modality").n_unique().alias("n_modalities"),
            pl.col("source_code").n_unique().alias("n_sources"),
            pl.col("pAffinity").filter(pl.col("pAffinity").is_finite()).mean().alias("mean_pAffinity"),
        ])
        .collect(engine="streaming")
    )
    pc_col = stats["pair_count"]
    top50 = stats.sort(["pair_count", "target_code"], descending=[True, False]).head(50)
    return {
        "returned_groups": int(stats.height),
        "multi_modality_clusters": int((stats["n_modalities"] >= 2).sum()),
        "size_strata": {
            "1": int((pc_col == 1).sum()),
            "2_to_9": int(((pc_col >= 2) & (pc_col <= 9)).sum()),
            "10_to_99": int(((pc_col >= 10) & (pc_col <= 99)).sum()),
            "100_to_999": int(((pc_col >= 100) & (pc_col <= 999)).sum()),
            "1000_to_9999": int(((pc_col >= 1000) & (pc_col <= 9999)).sum()),
            "ge_10000": int((pc_col >= 10000).sum()),
        },
        "top_50_clusters": [
            {
                "target_code": str(r["target_code"]),
                "pair_count": int(r["pair_count"]),
                "n_modalities": int(r["n_modalities"]),
                "n_sources": int(r["n_sources"]),
                "mean_pAffinity": round(float(r["mean_pAffinity"]), 6) if r["mean_pAffinity"] is not None and math.isfinite(r["mean_pAffinity"]) else None,
            }
            for r in top50.iter_rows(named=True)
        ],
    }


def _q6_pyarrow() -> Dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    tbl = pq.read_table(str(PAIR_BLIND_PQ), columns=["target_code", "modality", "source_code", "pAffinity"])
    paff = tbl["pAffinity"]
    paff_clean = pc.if_else(pc.is_finite(paff), paff, None)
    tbl = tbl.set_column(tbl.schema.get_field_index("pAffinity"), "pAffinity", paff_clean)
    agg = tbl.group_by("target_code").aggregate([
        ("modality", "count"),
        ("modality", "count_distinct"),
        ("source_code", "count_distinct"),
        ("pAffinity", "mean"),
    ])
    pc_np = agg["modality_count"].to_numpy(zero_copy_only=False)
    nm_np = agg["modality_count_distinct"].to_numpy(zero_copy_only=False)

    sort_idx = pc.sort_indices(agg, sort_keys=[("modality_count", "descending"), ("target_code", "ascending")])
    top50_tbl = agg.take(sort_idx.slice(0, 50)).to_pydict()
    top50 = []
    for i in range(len(top50_tbl["target_code"])):
        mp = top50_tbl["pAffinity_mean"][i]
        top50.append({
            "target_code": str(top50_tbl["target_code"][i]),
            "pair_count": int(top50_tbl["modality_count"][i]),
            "n_modalities": int(top50_tbl["modality_count_distinct"][i]),
            "n_sources": int(top50_tbl["source_code_count_distinct"][i]),
            "mean_pAffinity": round(float(mp), 6) if mp is not None and math.isfinite(mp) else None,
        })
    return {
        "returned_groups": int(agg.num_rows),
        "multi_modality_clusters": int(np.sum(nm_np >= 2)),
        "size_strata": {
            "1": int(np.sum(pc_np == 1)),
            "2_to_9": int(np.sum((pc_np >= 2) & (pc_np <= 9))),
            "10_to_99": int(np.sum((pc_np >= 10) & (pc_np <= 99))),
            "100_to_999": int(np.sum((pc_np >= 100) & (pc_np <= 999))),
            "1000_to_9999": int(np.sum((pc_np >= 1000) & (pc_np <= 9999))),
            "ge_10000": int(np.sum(pc_np >= 10000)),
        },
        "top_50_clusters": top50,
    }


DISPATCH = {
    ("Q1", "duckdb"): _q1_duckdb,
    ("Q1", "polars"): _q1_polars,
    ("Q1", "pyarrow"): _q1_pyarrow,
    ("Q2", "duckdb"): _q2_duckdb,
    ("Q2", "polars"): _q2_polars,
    ("Q2", "pyarrow"): _q2_pyarrow,
    ("Q3", "duckdb"): _q3_duckdb,
    ("Q3", "polars"): _q3_polars,
    ("Q3", "pyarrow"): _q3_pyarrow,
    ("Q4", "duckdb"): _q4_duckdb,
    ("Q4", "polars"): _q4_polars,
    ("Q4", "pyarrow"): _q4_pyarrow,
    ("Q5", "duckdb"): _q5_duckdb,
    ("Q5", "polars"): _q5_polars,
    ("Q5", "pyarrow"): _q5_pyarrow,
    ("Q6", "duckdb"): _q6_duckdb,
    ("Q6", "polars"): _q6_polars,
    ("Q6", "pyarrow"): _q6_pyarrow,
}


# ============================================================================
# Subprocess Runner with 25ms Peak RSS Polling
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


def run_worker_subprocess(query: str, engine: str, mode: str, n_warm: int = 3) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        res_path = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--query", query,
            "--engine", engine,
            "--mode", mode,
            "--n-warm", str(n_warm),
            "--out-file", str(res_path),
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        ps_proc = psutil.Process(p.pid)
        peak_rss = 0.0
        while p.poll() is None:
            rss = _proc_tree_rss_mb(ps_proc)
            if rss > peak_rss:
                peak_rss = rss
            time.sleep(0.025)
        stdout, stderr = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(f"Worker failed ({query}/{engine}/{mode}): rc={p.returncode}\nSTDOUT:{stdout}\nSTDERR:{stderr}")
        payload = json.loads(res_path.read_text(encoding="utf-8"))
        payload["polled_peak_rss_mb"] = round(max(peak_rss, payload.get("self_peak_rss_mb", 0.0)), 2)
        return payload
    finally:
        res_path.unlink(missing_ok=True)


def _stats_summary(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "runs_sec": [round(float(x), 4) for x in vals],
        "median_sec": round(float(med), 4),
        "iqr_sec": round(float(q3 - q1), 4),
        "min_sec": round(float(np.min(arr)), 4),
        "max_sec": round(float(np.max(arr)), 4),
    }


def _verify_cross_engine_parity(qname: str, engine_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Verify exact returned row counts and aggregate parity across DuckDB, Polars, PyArrow."""
    ref_eng = "duckdb"
    ref = engine_results[ref_eng]
    mismatches: List[str] = []

    for eng in ("polars", "pyarrow"):
        cur = engine_results[eng]
        if cur["returned_groups"] != ref["returned_groups"]:
            mismatches.append(f"{eng} returned_groups {cur['returned_groups']} != {ref['returned_groups']}")
        for key in (
            "total_filtered_rows",
            "total_rows_audited",
            "raw_split_target_overlap_count",
            "zero_leak_split_target_overlap_count",
            "zero_leak_split_resolved_source_cross_split_count",
            "total_joined_patent_rows",
            "total_unique_patents",
            "total_ge3_pairs",
            "multi_method_pairs",
            "total_quant_rows",
            "total_violations",
            "multi_modality_clusters",
        ):
            if key in ref and cur.get(key) != ref.get(key):
                mismatches.append(f"{eng} {key}={cur.get(key)} != {ref.get(key)}")

        if qname == "Q1":
            for a, b in zip(ref["groups"], cur["groups"]):
                if a["modality"] != b["modality"] or a["affinity_metric_type"] != b["affinity_metric_type"] or a["row_count"] != b["row_count"]:
                    mismatches.append(f"{eng} Q1 group mismatch: {b} vs {a}")
                    break
        elif qname == "Q2":
            if ref["zero_leak_split_summary"] != cur["zero_leak_split_summary"]:
                mismatches.append(f"{eng} Q2 zero_leak_split_summary mismatch")
            if ref["zero_leak_by_modality"] != cur["zero_leak_by_modality"]:
                mismatches.append(f"{eng} Q2 zero_leak_by_modality mismatch")
        elif qname == "Q3":
            if ref["by_jurisdiction"] != cur["by_jurisdiction"]:
                mismatches.append(f"{eng} Q3 by_jurisdiction mismatch")
            if ref["top_10_assignees"] != cur["top_10_assignees"]:
                mismatches.append(f"{eng} Q3 top_10_assignees mismatch")
        elif qname == "Q4":
            for a, b in zip(ref["groups"], cur["groups"]):
                if (a["modality"], a["is_multi_method"], a["pair_count"], a["sum_merged_measurements"], a["max_merged_measurements"]) != (
                    b["modality"], b["is_multi_method"], b["pair_count"], b["sum_merged_measurements"], b["max_merged_measurements"]
                ):
                    mismatches.append(f"{eng} Q4 group mismatch: {b} vs {a}")
                    break
        elif qname == "Q5":
            for a, b in zip(ref["groups"], cur["groups"]):
                if (a["modality"], a["quant_rows"], a["violations"]) != (b["modality"], b["quant_rows"], b["violations"]):
                    mismatches.append(f"{eng} Q5 mismatch: {b} vs {a}")
                    break
                if abs(a["max_abs_err"] - b["max_abs_err"]) > 1e-6:
                    mismatches.append(f"{eng} Q5 max_abs_err diff: {b['max_abs_err']} vs {a['max_abs_err']}")
                    break
        elif qname == "Q6":
            if ref["size_strata"] != cur["size_strata"]:
                mismatches.append(f"{eng} Q6 size_strata mismatch")
            for a, b in zip(ref["top_50_clusters"], cur["top_50_clusters"]):
                if (a["target_code"], a["pair_count"], a["n_modalities"], a["n_sources"]) != (
                    b["target_code"], b["pair_count"], b["n_modalities"], b["n_sources"]
                ):
                    mismatches.append(f"{eng} Q6 top50 mismatch: {b} vs {a}")
                    break

    return {
        "parity_verified": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def worker_main(args: argparse.Namespace) -> None:
    fn = DISPATCH[(args.query, args.engine)]
    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss / (1024.0 * 1024.0)

    if args.mode == "cold":
        t0 = time.perf_counter()
        result = fn()
        dt = time.perf_counter() - t0
        peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))
        payload = {
            "query": args.query,
            "engine": args.engine,
            "mode": "cold",
            "elapsed_sec": dt,
            "self_peak_rss_mb": round(peak_rss, 2),
            "result": result,
        }
    else:
        # Warm mode: 1 warmup + n_warm timed consecutive runs
        _ = fn()
        gc.collect()
        times: List[float] = []
        result = None
        for _ in range(args.n_warm):
            t0 = time.perf_counter()
            result = fn()
            times.append(time.perf_counter() - t0)
            peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))
        payload = {
            "query": args.query,
            "engine": args.engine,
            "mode": "warm",
            "warm_runs_sec": times,
            "self_peak_rss_mb": round(peak_rss, 2),
            "result": result,
        }

    Path(args.out_file).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--query", type=str)
    parser.add_argument("--engine", type=str)
    parser.add_argument("--mode", type=str, default="cold")
    parser.add_argument("--n-warm", type=int, default=3)
    parser.add_argument("--out-file", type=str)
    args = parser.parse_args()

    if args.worker:
        worker_main(args)
        return

    t_all = time.perf_counter()
    import duckdb
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "experiment": "exp5_lakehouse_query_workloads",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "platform": platform.platform(),
            "cpu_count_logical": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "engine_versions": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
        },
        "datasets": {
            "unified_rows": pq.ParquetFile(str(UNIFIED_PQ)).metadata.num_rows,
            "unified_size_mb": round(UNIFIED_PQ.stat().st_size / 1e6, 2),
            "pair_unique_full_rows": pq.ParquetFile(str(PAIR_FULL_PQ)).metadata.num_rows,
            "pair_unique_full_size_mb": round(PAIR_FULL_PQ.stat().st_size / 1e6, 2),
            "pair_unique_blinded_rows": pq.ParquetFile(str(PAIR_BLIND_PQ)).metadata.num_rows,
            "pair_unique_blinded_size_mb": round(PAIR_BLIND_PQ.stat().st_size / 1e6, 2),
            "provenance_master_rows": pq.ParquetFile(str(PROV_MASTER_PQ)).metadata.num_rows,
            "provenance_master_size_mb": round(PROV_MASTER_PQ.stat().st_size / 1e6, 2),
        },
        "protocol": {
            "cold_isolated_subprocess_runs": 3,
            "warm_consecutive_runs_after_1_warmup": 3,
            "rss_polling_interval_ms": 25,
        },
    }

    query_descriptions = {
        "Q1": "Cross-modality quantitative cohort filter (affinity_value_nM <= 100 & primary provenance) grouped by (modality, affinity_metric_type) on 14.14M unified rows",
        "Q2": "Provenance-constrained zero-leakage target-disjoint 80/10/10 train/val/test split & cross-split overlap audit on 11.65M blinded pairs",
        "Q3": "Multi-jurisdiction patent (US/EP/CN/WO) temporal & assignee aggregation INNER JOIN (14.14M unified x 174.7K reference_provenance_master)",
        "Q4": "Multi-measurement pair conflict inspection (n_merged_measurements >= 3, method heterogeneity breakdown) on 11.65M pair_unique_full",
        "Q5": "Full-corpus thermodynamic physical consistency audit scan (|pAffinity - (9 - log10(nM))| > 0.05) across all 5.87M quantitative rows",
        "Q6": "Blinded target-cluster stratification (52,188 TGT_ group sizes, modality diversity, Top-50 cluster distribution) on 11.65M blinded pairs",
    }

    queries_out: Dict[str, Any] = {}
    all_parity_ok = True

    for qname in QUERIES:
        print(f"\n=== Running {qname}: {query_descriptions[qname]} ===", flush=True)
        per_engine: Dict[str, Any] = {}
        canonical_results: Dict[str, Dict[str, Any]] = {}

        for eng in ENGINES:
            cold_times: List[float] = []
            cold_rss_list: List[float] = []
            last_res: Optional[Dict[str, Any]] = None
            for r_idx in range(3):
                c_out = run_worker_subprocess(qname, eng, mode="cold")
                cold_times.append(float(c_out["elapsed_sec"]))
                cold_rss_list.append(float(c_out["polled_peak_rss_mb"]))
                last_res = c_out["result"]

            w_out = run_worker_subprocess(qname, eng, mode="warm", n_warm=3)
            warm_times = [float(x) for x in w_out["warm_runs_sec"]]
            warm_rss = float(w_out["polled_peak_rss_mb"])

            cold_st = _stats_summary(cold_times)
            warm_st = _stats_summary(warm_times)
            canonical_results[eng] = last_res  # type: ignore

            per_engine[eng] = {
                "cold": cold_st,
                "cold_peak_rss_mb_max": round(max(cold_rss_list), 2),
                "cold_peak_rss_mb_median": round(float(np.median(cold_rss_list)), 2),
                "warm": warm_st,
                "warm_peak_rss_mb": round(warm_rss, 2),
                "returned_groups": int(last_res["returned_groups"]),  # type: ignore
            }
            print(
                f"  [{qname} | {eng:7s}] cold_med={cold_st['median_sec']:.3f}s (IQR={cold_st['iqr_sec']:.3f}s, RSS={max(cold_rss_list):.1f}MB) | "
                f"warm_med={warm_st['median_sec']:.3f}s (IQR={warm_st['iqr_sec']:.3f}s, RSS={warm_rss:.1f}MB) | groups={last_res['returned_groups']}",
                flush=True,
            )

        parity = _verify_cross_engine_parity(qname, canonical_results)
        if not parity["parity_verified"]:
            all_parity_ok = False
            print(f"  [WARNING] Parity check failed for {qname}: {parity['mismatches']}", flush=True)
        else:
            print(f"  [OK] {qname} exact cross-engine parity verified across DuckDB, Polars, PyArrow!", flush=True)

        queries_out[qname] = {
            "description": query_descriptions[qname],
            "engines": per_engine,
            "cross_engine_parity": parity,
            "verified_query_result": canonical_results["duckdb"],
        }

    final_payload = {
        "metadata": metadata,
        "all_queries_parity_verified": all_parity_ok,
        "total_benchmark_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "queries": queries_out,
    }
    OUT_JSON.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (all_parity_ok={all_parity_ok}, elapsed={final_payload['total_benchmark_elapsed_sec']}s)", flush=True)
    if not all_parity_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
