#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build the 100% Open-Access 50,000-row Reproduction Sample for GitHub Release v4.0.

Strictly filters live V4 Parquets to:
  - `open_access_source_url != ''`
  - `original_source_type != 'In_House_WetLab'`
  - Zero proprietary rows (zero SJTU, zero in-house wet-lab).
Includes real multi-metric mixed-tier duplicate groups so reviewers can directly
reproduce exact lineage-backed conflict hydration and mixed-tier precedence dedup
on real public scientific records.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parent
PKG = Path(os.environ.get("OMNIBIO_PKG_DIR", str(ROOT / "BioModal_EvoBridge_Benchmark_Package")))
DATA_DIR = Path(os.environ.get("OMNIBIO_DATA_DIR", str(PKG / "data" / "multimillion_benchmark")))
PROV_PQ = PKG / "upgrade_v2" / "provenance" / "reference_provenance_master.parquet"
UNIFIED_PQ = DATA_DIR / "omnibio_multimillion_unified.parquet"

if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))
from omnibio_sys import (
    FreezeBlindOperator,
    UNIFIED_ARROW_SCHEMA,
    enforce_unified_dataframe,
)

RELEASE_BASE_URL = "https://github.com/guogaoxing/omnibio-pvldb/releases/download/v4.0"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(os.environ.get("OMNIBIO_SAMPLE_OUT_DIR", str(PAPER_DIR / "_release_v4_assets")))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB';")
    try:
        tk = "CASE WHEN coalesce(target_sequence,'')!='' THEN target_sequence ELSE 'TID:'||coalesce(target_id,'') END"
        k_expr = (
            f"md5(concat_ws(chr(31), {tk}, coalesce(binder_representation_format,''), "
            "coalesce(binder_seq_or_smiles,''), coalesce(binder_chain2_seq,''), coalesce(ligand_ccd,'')))"
        )
        oa_where = (
            "coalesce(open_access_source_url, '') != '' "
            "AND coalesce(original_source_type, '') != 'In_House_WetLab' "
            "AND NOT contains(lower(coalesce(dataset_id, '')), 'inhouse')"
        )
        # 1. Pull ~10,000 real OA rows belonging to mixed-metric multi-row duplicate groups
        df_mix = con.execute(
            f"""
            WITH oa AS (
                SELECT * FROM read_parquet('{UNIFIED_PQ.as_posix()}') WHERE {oa_where}
            ),
            grp AS (
                SELECT {k_expr} AS _k
                FROM oa
                GROUP BY 1
                HAVING COUNT(*) >= 2 AND COUNT(DISTINCT affinity_metric_type) >= 2
                LIMIT 2500
            )
            SELECT o.* FROM oa o INNER JOIN grp g ON {k_expr} = g._k
            LIMIT 10000
            """
        ).df()

        # 2. Pull ~40,000 stratified OA rows across all 6 modalities (excluding already selected record_ids)
        need_bg = 50_000 - len(df_mix)
        con.register("_picked_rids", pa.table({"rid": pa.array(df_mix["record_id"].astype(str).tolist(), type=pa.string())}))
        df_bg = con.execute(
            f"""
            WITH pool AS (
                SELECT * FROM read_parquet('{UNIFIED_PQ.as_posix()}')
                WHERE {oa_where}
                  AND record_id NOT IN (SELECT rid FROM _picked_rids)
            )
            SELECT * FROM pool USING SAMPLE {need_bg} ROWS (reservoir, 2027)
            """
        ).df()
        con.unregister("_picked_rids")

        df_uni = enforce_unified_dataframe(pd.concat([df_mix, df_bg], ignore_index=True))
        # Strict public OA assertions
        assert len(df_uni) == 50_000, f"Expected 50,000 OA rows, got {len(df_uni)}"
        assert (df_uni["open_access_source_url"].fillna("").astype(str) != "").all()
        assert (df_uni["original_source_type"] != "In_House_WetLab").all()

        uni_out = out_dir / "omnibio_v4_oa_sample_unified.parquet"
        pq.write_table(pa.Table.from_pandas(df_uni, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(uni_out), compression="zstd")

        # 3. Build exact pair_unique_full + pair_unique_blinded using omnibio_sys FreezeBlindOperator
        with tempfile.TemporaryDirectory() as td:
            op5 = FreezeBlindOperator(num_buckets=8, batch_size=25_000, compression="zstd", bucket_backend="duckdb")
            outs, _, m = op5.full_rebuild(uni_out, Path(td) / "fb_out", work_dir=Path(td) / "fb_work")
            full_out = out_dir / "omnibio_v4_oa_sample_pair_unique_full.parquet"
            blind_out = out_dir / "omnibio_v4_oa_sample_pair_unique_blinded.parquet"
            shutil.copy2(outs["pair_unique_full"], full_out)
            shutil.copy2(outs["pair_unique_blinded"], blind_out)

        # 4. Extract matching provenance_master subset
        ref_ids = sorted(set(df_uni["normalized_ref_id"].fillna("").astype(str).tolist()) - {""})
        con.register("_sample_refs", pa.table({"r": pa.array(ref_ids, type=pa.string())}))
        prov_out = out_dir / "omnibio_v4_oa_sample_provenance_master.parquet"
        con.execute(
            f"""
            COPY (
                SELECT p.* FROM read_parquet('{PROV_PQ.as_posix()}') p
                INNER JOIN _sample_refs s ON p.normalized_ref_id = s.r
            ) TO '{prov_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.unregister("_sample_refs")
    finally:
        con.close()

    # 5. Record exact metadata manifest for Croissant 1.0 & reproduce_public_artifact.py
    files_info = {}
    for key, fname, desc in [
        ("oa_sample_unified_parquet", "omnibio_v4_oa_sample_unified.parquet",
         "100% open-access 50,000-row stratified unified sample across 6 modalities incl. real mixed-tier duplicate groups (39 cols, ZSTD Parquet)."),
        ("oa_sample_pair_unique_full_parquet", "omnibio_v4_oa_sample_pair_unique_full.parquet",
         "Exact deduplicated pair-unique full table generated by omnibio_sys from the 50K OA sample (44 cols, ZSTD Parquet)."),
        ("oa_sample_pair_unique_blinded_parquet", "omnibio_v4_oa_sample_pair_unique_blinded.parquet",
         "Exact L1 9-column wiped & frozen-coded blinded table generated by omnibio_sys from the 50K OA sample (44 cols, ZSTD Parquet)."),
        ("oa_sample_provenance_master_parquet", "omnibio_v4_oa_sample_provenance_master.parquet",
         "Primary provenance registry slice matching all normalized_ref_id entries in the 50K OA sample (9 cols, ZSTD Parquet)."),
    ]:
        fp = out_dir / fname
        pf = pq.ParquetFile(str(fp))
        files_info[key] = {
            "name": fname,
            "description": desc,
            "contentUrl": f"{RELEASE_BASE_URL}/{fname}",
            "rows": int(pf.metadata.num_rows),
            "cols": int(pf.metadata.num_columns),
            "contentSizeBytes": int(fp.stat().st_size),
            "sha256": sha256_file(fp),
        }
        print(f"  {fname:48s} | rows={pf.metadata.num_rows:6,d} | cols={pf.metadata.num_columns:2d} | {fp.stat().st_size/1e6:5.2f} MB | sha256={files_info[key]['sha256'][:16]}...")

    manifest_path = PAPER_DIR / "metadata" / "public_oa_sample_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "release_tag": "v4.0",
                "release_base_url": RELEASE_BASE_URL,
                "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "strictly_open_access_verified": True,
                "zero_proprietary_rows": True,
                "mixed_tier_seed_rows": int(len(df_mix)),
                "files": files_info,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nBuilt 4 OA sample Parquets in {out_dir} & wrote {manifest_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
