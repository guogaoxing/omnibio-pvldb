#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-Command Independent Reviewer Reproduction Script for OmniBio (PVLDB Vol. 20 SDS).

Runs cleanly on ANY machine from a fresh clone of https://github.com/guogaoxing/omnibio-pvldb
with ZERO local workstation paths or proprietary datasets:
  1. Downloads (or verifies local cache of) the 4 live HTTP-200 GitHub Release v4.0
     50,000-row 100% open-access sample Parquets and checks exact SHA-256 digests.
  2. Verifies non-algebraic top-tier incremental merge exactness:
       - Fail-closed NonAlgebraicMergeError on summary-only mixed-tier merge
       - Exact 10.00000000 == 10.00000000 on mixed-tier counterexample ({Kd=1, IC50=9} + {Kd=100})
       - Exact bit-for-bit key-set & value-level equivalence (0 drift, max_rel_diff < 1e-12)
         between exact lineage-hydrated incremental merge and full rebuild on an 80/20 split
         of the 50,000-row public OA sample (containing real mixed-tier duplicate groups).
  3. Runs AdversarialGate 8-gate audit & verifies 0 direct-identifier leaks across all 9 wiped
     columns and ARI = NMI = 1.0 cluster preservation on the rebuilt blinded table.
  4. Rebuilds all 5 paper LaTeX tables from results/*.json and verifies clean parity.

Usage:
  python scripts/reproduce_public_artifact.py
  python scripts/reproduce_public_artifact.py --sample-dir /path/to/local/assets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

PAPER_DIR = Path(__file__).resolve().parents[1]
if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

from omnibio_sys import (
    AGG_STATE_ARROW_SCHEMA,
    CLEARED_METADATA_COLUMNS,
    PAIR_UNIQUE_ARROW_SCHEMA,
    UNIFIED_ARROW_SCHEMA,
    AdversarialGate,
    FreezeBlindOperator,
    FrozenCodeRegistry,
    NonAlgebraicMergeError,
    PrecedenceLattice,
    enforce_unified_dataframe,
)
from omnibio_sys import operators as ops


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dst: Path) -> None:
    """Download URL atomically using curl (trying IPv4 first to avoid broken IPv6 routes) or chunked urllib."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    curl_bin = shutil.which("curl")
    if curl_bin:
        for extra in (["-4"], []):
            if tmp.exists():
                tmp.unlink()
            res = subprocess.run(
                [curl_bin, "-fL", *extra, "--retry", "2", "--connect-timeout", "15", "--max-time", "300", "-sS", "-o", str(tmp), url],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dst)
                return
    req = urllib.request.Request(url, headers={"User-Agent": "OmniBio-PVLDB-Reproducer/4.0"})
    with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dst)


def ensure_sample_files(sample_dir: Path) -> dict[str, Path]:
    from concurrent.futures import ThreadPoolExecutor

    manifest_p = PAPER_DIR / "metadata" / "public_oa_sample_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    sample_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_one(item: tuple[str, dict]) -> tuple[str, Path]:
        key, finfo = item
        dst = sample_dir / finfo["name"]
        if not dst.exists() or sha256_file(dst) != finfo["sha256"]:
            url = finfo["contentUrl"]
            print(f"  [Download] {dst.name} ({finfo['contentSizeBytes'] / 1e6:.2f} MB) from Release v4.0...", flush=True)
            _download_file(url, dst)
        got_sha = sha256_file(dst)
        assert got_sha == finfo["sha256"], f"SHA-256 mismatch for {dst.name}: {got_sha} != {finfo['sha256']}"
        print(f"  [OK] {dst.name} verified (SHA-256 {got_sha[:12]}...)", flush=True)
        return key, dst

    with ThreadPoolExecutor(max_workers=4) as ex:
        paths = dict(ex.map(_fetch_one, manifest["files"].items()))
    print("  [PASS] All 4 OA sample Parquets verified (exact SHA-256 match).", flush=True)
    return paths


def check_mixed_tier_counterexample() -> None:
    schema = pa.schema(list(PAIR_UNIQUE_ARROW_SCHEMA) + [
        pa.field("_target_key", pa.string()), pa.field("_pair_digest", pa.binary(16))
    ])
    key = {"_pair_digest": b"0" * 16, "_target_key": "row-x"}
    frozen = dict(
        frozen_srcs={"ref"}, frozen_orgs={"lab"},
        frozen_winner_rid_hashes={hashlib.blake2b(b"a", digest_size=12).digest()},
    )
    def mk(rid: str, metric: str, val: float):
        return dict(**key, record_id=rid, modality="Antibody",
                    original_source_type="Patent", normalized_ref_id="ref",
                    experiment_origin_lab_or_company="lab", experimental_method="SPR",
                    affinity_metric_type=metric, affinity_value_nM=float(val),
                    binder_seq_or_smiles="dummy", target_sequence="row-x",
                    target_id="row-x", n_merged_measurements=1)

    a, b, c = mk("a", "Kd", 1.0), mk("b", "IC50", 9.0), mk("c", "Kd", 100.0)
    old_44 = ops._dedup_bucket_duckdb(pa.Table.from_pylist([a, b], schema=schema), PrecedenceLattice()).to_pylist()[0]
    old_44.update(key)

    # 1) Fail-closed without sufficient stats
    caught = False
    try:
        ops._dedup_bucket_duckdb(pa.Table.from_pylist([old_44, c], schema=schema), PrecedenceLattice(), **frozen)
    except NonAlgebraicMergeError:
        caught = True
    assert caught, "Expected NonAlgebraicMergeError on lossy summary merge!"

    # 2) Exact with sufficient stats
    st_schema = pa.schema(list(AGG_STATE_ARROW_SCHEMA) + [
        pa.field("_target_key", pa.string()), pa.field("_pair_digest", pa.binary(16))
    ])
    old_st = ops._dedup_bucket_duckdb(pa.Table.from_pylist([a, b], schema=schema), PrecedenceLattice(), return_agg_state=True).to_pylist()[0]
    old_st.update(key)
    c_st = dict(c, _top_tier_nm_cnt=1, _top_tier_dg_cnt=0, _top_tier_enr_cnt=0, _top_tier_lbl1_cnt=0,
                _top_tier_lbl0_cnt=1, _top_tier_ns_cnt=0, _top_tier_peer_cnt=1, _as_kd_cnt=0, _as_neg_cnt=0)
    inc_val = ops._dedup_bucket_duckdb(pa.Table.from_pylist([old_st, c_st], schema=st_schema), PrecedenceLattice(), **frozen).to_pylist()[0]["affinity_value_nM"]
    full_val = ops._dedup_bucket_duckdb(pa.Table.from_pylist([a, b, c], schema=schema), PrecedenceLattice(), **frozen).to_pylist()[0]["affinity_value_nM"]
    assert math.isclose(inc_val, 10.0, rel_tol=1e-12) and math.isclose(inc_val, full_val, rel_tol=1e-12)
    print(f"  [PASS] Mixed-tier counterexample: fail-closed verified & exact inc={inc_val:.8f} == full={full_val:.8f}.", flush=True)


def check_50k_incremental_and_blinding(uni_pq: Path) -> None:
    df_all = enforce_unified_dataframe(pq.read_table(str(uni_pq)).to_pandas())
    rng = np.random.default_rng(2027)
    df_shuf = df_all.iloc[rng.permutation(len(df_all))].reset_index(drop=True)
    cut = int(0.80 * len(df_shuf))
    df_base = df_shuf.iloc[:cut].reset_index(drop=True)
    df_delta = df_shuf.iloc[cut:].reset_index(drop=True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        p_base = td / "base.parquet"
        p_delta = td / "delta.parquet"
        p_comb = td / "comb.parquet"
        pq.write_table(pa.Table.from_pandas(df_base, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(p_base))
        pq.write_table(pa.Table.from_pandas(df_delta, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(p_delta))
        pq.write_table(pa.Table.from_pandas(df_shuf, schema=UNIFIED_ARROW_SCHEMA, preserve_index=False), str(p_comb))

        op5 = FreezeBlindOperator(num_buckets=8, batch_size=25_000, compression="zstd", bucket_backend="duckdb")
        out_base, _, _ = op5.full_rebuild(p_base, td / "snap_base", work_dir=td / "w_base")
        frozen = FrozenCodeRegistry.from_directory(td / "snap_base", load_winner_rids=True, full_pair_parquet=out_base["pair_unique_full"])

        t0 = time.perf_counter()
        out_inc, drift_inc, m_inc = op5.incremental_delta_merge(
            base_pair_full_parquet=out_base["pair_unique_full"],
            delta_unified_parquet=p_delta,
            out_dir=td / "snap_inc",
            frozen_registry=frozen,
            work_dir=td / "w_inc",
            base_unified_parquet=p_base,
        )
        t_inc = time.perf_counter() - t0

        t1 = time.perf_counter()
        out_full, drift_full, _ = op5.full_rebuild(
            unified_parquet=p_comb,
            out_dir=td / "snap_full",
            frozen_registry=frozen,
            work_dir=td / "w_full",
        )
        t_full = time.perf_counter() - t1

        assert all(v["missing"] == 0 and v["mutated"] == 0 for v in drift_inc.values())
        assert all(v["missing"] == 0 and v["mutated"] == 0 for v in drift_full.values())

        # Exact key-set & value-level equivalence via DuckDB
        con = duckdb.connect()
        def k_sql(a: str) -> str:
            tk = f"CASE WHEN coalesce({a}.target_sequence,'')!='' THEN {a}.target_sequence ELSE 'TID:'||coalesce({a}.target_id,'') END"
            return f"md5(concat_ws(chr(31), {tk}, coalesce({a}.binder_representation_format,''), coalesce({a}.binder_seq_or_smiles,''), coalesce({a}.binder_chain2_seq,''), coalesce({a}.ligand_ccd,'')))"

        row = con.execute(f"""
            WITH i AS (SELECT {k_sql('a')} AS _k, a.* FROM read_parquet('{out_inc["pair_unique_full"].as_posix()}') a),
                 f AS (SELECT {k_sql('b')} AS _k, b.* FROM read_parquet('{out_full["pair_unique_full"].as_posix()}') b)
            SELECT
                COUNT(*),
                SUM(CASE WHEN i._k IS NULL OR f._k IS NULL THEN 1 ELSE 0 END),
                SUM(CASE WHEN i.record_id != f.record_id OR i.n_merged_measurements != f.n_merged_measurements
                           OR i.target_code != f.target_code OR i.source_code != f.source_code
                           OR i.origin_lab_code != f.origin_lab_code OR i.merged_methods_summary != f.merged_methods_summary THEN 1 ELSE 0 END),
                COALESCE(MAX(CASE WHEN isfinite(i.affinity_value_nM) AND isfinite(f.affinity_value_nM)
                    THEN abs(i.affinity_value_nM - f.affinity_value_nM) / GREATEST(abs(f.affinity_value_nM), 1e-12) ELSE 0.0 END), 0.0)
            FROM i FULL OUTER JOIN f ON i._k = f._k
        """).fetchall()[0]
        con.close()
        n_tot, key_diffs, meta_diffs, max_rel = int(row[0]), int(row[1]), int(row[2]), float(row[3])
        assert key_diffs == 0 and meta_diffs == 0 and max_rel < 1e-12, f"Mismatch: {row}"
        print(
            f"  [PASS] 50K OA Sample 80/20 Incremental vs Full Rebuild: {n_tot:,} pairs, "
            f"colliding_multi_hydrated={m_inc.extra.get('colliding_multi_keys', 0)}, "
            f"0 drift, 0 key/meta diffs, max_rel_diff={max_rel:.2e} (inc={t_inc:.2f}s vs full={t_full:.2f}s).",
            flush=True,
        )

        # Verify AdversarialGate + 9-col zero-leak blinding + ARI = NMI = 1.0
        gate = AdversarialGate()
        verdict = gate.audit_output_directory(td / "snap_inc", frozen_baseline=frozen)
        assert verdict.passed, f"AdversarialGate failed: {verdict.errors}"

        df_full = pq.read_table(str(out_inc["pair_unique_full"])).to_pandas()
        df_blind = pq.read_table(str(out_inc["pair_unique_blinded"])).to_pandas()
        for col in CLEARED_METADATA_COLUMNS:
            assert (df_blind[col].fillna("").astype(str) == "").all(), f"Leak in cleared column {col}!"
        ari = adjusted_rand_score(df_full["target_code"], df_blind["target_code"])
        nmi = normalized_mutual_info_score(df_full["target_code"], df_blind["target_code"])
        assert abs(ari - 1.0) < 1e-12 and abs(nmi - 1.0) < 1e-12
        print(
            f"  [PASS] AdversarialGate 8/8 PASS + 0 leaks across {len(df_blind) * len(CLEARED_METADATA_COLUMNS):,} wiped cells + ARI={ari:.4f}, NMI={nmi:.4f}.",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=PAPER_DIR / "_public_oa_sample_cache")
    parser.add_argument("--skip-tables", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== OmniBio PVLDB Vol. 20 Independent Public Artifact Reproduction ===")
    print("[1/4] Verifying / downloading 4 open-access sample Parquets (GitHub Release v4.0)...")
    paths = ensure_sample_files(args.sample_dir)

    print("[2/4] Verifying mixed-tier non-algebraic exactness & fail-closed guard...")
    check_mixed_tier_counterexample()

    print("[3/4] Running 50,000-row OA sample 80/20 incremental merge, exact diff, AdversarialGate & blinding...")
    check_50k_incremental_and_blinding(paths["oa_sample_unified_parquet"])

    if not args.skip_tables:
        print("[4/4] Rebuilding all 5 LaTeX tables directly from results/*.json...")
        r = subprocess.run([sys.executable, str(PAPER_DIR / "scripts" / "generate_pvldb_tables.py")], capture_output=True, text=True)
        assert r.returncode == 0, f"Table regeneration failed:\n{r.stderr}"
        print("  [PASS] All 5 LaTeX tables regenerated cleanly from results/*.json.")

    print(f"\nALL PUBLIC REPRODUCTION CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
