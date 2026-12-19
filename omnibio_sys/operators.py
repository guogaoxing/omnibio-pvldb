#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniBio Reference System Operators (PVLDB Vol. 20 Reference Implementation).

Implements the 5 formal, composable, benchmarkable curation operators faithful to
OmniBio's live 14.14M-row / 11.65M-pair architecture:
  1. StreamIngestOperator  - Streaming Arrow batches, bounded-memory parallel
                             SmilesCanonicalizerCache, zero-unpack gzipped MySQL/TSV streamer.
  2. PhysicsExtractOperator - 2D HTML/CALS colspan & transposed table expander,
                             cross-table VH/VL clone joiner, Ig domain classifier,
                             macrocyclic peptide SMILES checker, LC-MS [M+H]+ exact-mass
                             balance (10 ESI/APCI adducts + 37Cl/81Br +2 isotopologues),
                             SMARTS intermediate & [C-]#[N+] isonitrile quarantine,
                             thermodynamic pAffinity/deltaG parity validator.
  3. ResolveLineageOperator - Primary provenance DAG mapper & anti-aggregator /
                             depositor / curator disguise sanitizer.
  4. PartitionDedupOperator - Out-of-core B-bucket external BLAKE2b hash-partitioned
                             deduplication, CrossFamilyPatentDeduplicator, 7-tuple
                             mergesort precedence lattice, AlphaSeq majority-LOD rule,
                             log-space geometric mean & thermodynamic recomputation.
  5. FreezeBlindOperator    - Append-only bijective frozen-code assigner (TGT_/SRC_/ORG_/DS_/OB2P_),
                             verify_zero_frozen_code_drift hard gate, incremental delta merge
                             vs full rebuild modes, and 9-column metadata erasure.
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import html as html_mod
import io
import json
import math
import os
import re
import shutil
import tarfile
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from bs4 import BeautifulSoup, Tag
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

from .data_model import (
    AA_RE,
    AFFINITY_MAX_NM,
    AFFINITY_MIN_NM,
    ALLOWED_SPLITS,
    BINDING_THRESHOLD_NM,
    BUCKET_ARROW_SCHEMA,
    DEFAULT_BLINDING_POLICY,
    DNA_RE,
    GENERIC_TARGET_NAMES,
    GENOTYPE_OR_HASH_RE,
    HIGH_TIER_METHODS,
    LN10,
    MID_TIER_METHODS,
    PAIR_UNIQUE_ARROW_SCHEMA,
    PAIR_UNIQUE_COLUMNS,
    R_KCAL,
    RNA_RE,
    UNIFIED_ARROW_SCHEMA,
    UNIFIED_COLUMNS,
    BlindingPolicy,
    ConstraintResult,
    OperatorMetrics,
    PhysicsAuditSummary,
    PhysicsConstraintRegistry,
    PrecedenceLattice,
    choose_primary_target_name,
    compute_pair_digest,
    compute_target_key,
    deterministic_blake2b_split,
    enforce_unified_dataframe,
    get_rss_mb,
    method_tier,
    normalize_ref_id,
)

RDLogger.DisableLog("rdApp.*")

# ============================================================================
# OPERATOR 1: StreamIngestOperator
# ============================================================================

METRIC_NORMALIZATION_MAP: Dict[str, str] = {
    "&Delta;G": "deltaG",
    "DeltaG": "deltaG",
    "binding deltaG": "deltaG",
    "delta_g": "deltaG",
    "dG": "deltaG",
    "DG": "deltaG",
    "Kd1_app": "Kd",
    "Kdapp": "Kd",
    "K d": "Kd",
    "KD": "Kd",
    "kd": "Kd",
    "Kd_app": "Kd",
    "Kd_mean": "Kd",
    "KI": "Ki",
    "ki": "Ki",
    "IC 50": "IC50",
    "ic50": "IC50",
    "EC 50": "EC50",
    "ec50": "EC50",
    "-T&Delta;S": "Thermodynamic_TdS",
    "&Delta;H": "Thermodynamic_dH",
}

_NON_CANON_WS = re.compile(r"\s+")
_BDB_RSID_RE = re.compile(r"^(?:BDB202611|BDB_RS)_(\d+)")

_MYSQL_UNESCAPE: Dict[str, str] = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "0": "\0",
    "Z": "\x1a",
    "'": "'",
    '"': '"',
    "\\": "\\",
}
_INSERT_INTO_RE = re.compile(r"^INSERT\s+INTO\s+`?([A-Za-z0-9_]+)`?\s+VALUES\s*(.+);?\s*$", re.IGNORECASE)


def _init_rdkit_worker() -> None:
    RDLogger.DisableLog("rdApp.*")


def _canon_smiles_chunk(smis: List[str]) -> Tuple[List[str], List[Tuple[str, str]], List[str]]:
    """Top-level worker helper (spawn-safe on Windows) for parallel RDKit canonicalization."""
    already: List[str] = []
    remapped: List[Tuple[str, str]] = []
    invalid: List[str] = []
    mol_from = Chem.MolFromSmiles
    mol_to = Chem.MolToSmiles
    for s in smis:
        mol = mol_from(s)
        if mol is None:
            invalid.append(s)
        else:
            can = mol_to(mol, isomericSmiles=True, canonical=True)
            if can == s:
                already.append(s)
            else:
                remapped.append((s, can))
    return already, remapped, invalid


class SmilesCanonicalizerCache:
    """
    Bounded-memory parallel RDKit SMILES canonicalizer.

    Stores 12-byte BLAKE2b digests for already-canonical and invalid SMILES and caps
    the raw->canonical `remapped` dictionary at `max_remapped_size` to guarantee
    strictly bounded RAM across multi-million-row streaming ingestion.
    """

    def __init__(
        self,
        max_remapped_size: int = 1_500_000,
        n_workers: int = 8,
        parallel_threshold: int = 4000,
    ) -> None:
        self.valid_canon_hashes: Set[bytes] = set()
        self.invalid_hashes: Set[bytes] = set()
        self.remapped: Dict[str, str] = {}
        self.max_remapped_size = max(1, int(max_remapped_size))
        self.n_workers = min(max(1, int(n_workers)), os.cpu_count() or 4)
        self.parallel_threshold = max(1, int(parallel_threshold))
        self._pool: Optional[ProcessPoolExecutor] = None
        self.total_parsed: int = 0
        self.total_invalid: int = 0
        self.total_cache_hits: int = 0
        self.remapped_cap_drops: int = 0

    def __enter__(self) -> "SmilesCanonicalizerCache":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    @staticmethod
    def _h(s: str) -> bytes:
        return hashlib.blake2b(s.encode("utf-8"), digest_size=12).digest()

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.n_workers, initializer=_init_rdkit_worker)
        return self._pool

    def canonicalize(self, smi: str) -> Optional[str]:
        s = str(smi or "").strip()
        if not s:
            return None
        if s in self.remapped:
            self.total_cache_hits += 1
            return self.remapped[s]
        h = self._h(s)
        if h in self.valid_canon_hashes:
            self.total_cache_hits += 1
            return s
        if h in self.invalid_hashes:
            self.total_cache_hits += 1
            return None

        mol = Chem.MolFromSmiles(s)
        if mol is None:
            self.total_invalid += 1
            self.invalid_hashes.add(h)
            return None

        can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        self.total_parsed += 1
        if can == s:
            self.valid_canon_hashes.add(h)
        else:
            if len(self.remapped) < self.max_remapped_size:
                self.remapped[s] = can
            else:
                self.remapped_cap_drops += 1
            self.valid_canon_hashes.add(self._h(can))
        return can

    def canonicalize_batch(self, raw_smis: Sequence[str]) -> Tuple[List[Optional[str]], int, int]:
        """Canonicalize a batch of SMILES with bounded cache + optional parallel ProcessPool."""
        stripped = [str(s or "").strip() for s in raw_smis]
        unseen_set: Set[str] = set()
        remapped = self.remapped
        valid_h = self.valid_canon_hashes
        invalid_h = self.invalid_hashes
        _h = self._h

        for s in stripped:
            if not s:
                continue
            if s in remapped:
                self.total_cache_hits += 1
                continue
            h = _h(s)
            if h in valid_h or h in invalid_h:
                self.total_cache_hits += 1
            else:
                unseen_set.add(s)

        # Transient dict for entries canonicalized in this batch even if remapped cache is full
        batch_remapped: Dict[str, str] = {}
        if unseen_set:
            unseen_list = list(unseen_set)
            if len(unseen_list) >= self.parallel_threshold and self.n_workers > 1:
                chunk_sz = max(250, (len(unseen_list) + self.n_workers * 2 - 1) // (self.n_workers * 2))
                chunks = [unseen_list[i : i + chunk_sz] for i in range(0, len(unseen_list), chunk_sz)]
                pool = self._get_pool()
                results_iter = pool.map(_canon_smiles_chunk, chunks)
            else:
                results_iter = [_canon_smiles_chunk(unseen_list)]

            for already, rmp, inv in results_iter:
                for s in already:
                    valid_h.add(_h(s))
                for raw_s, can_s in rmp:
                    batch_remapped[raw_s] = can_s
                    if len(remapped) < self.max_remapped_size:
                        remapped[raw_s] = can_s
                    else:
                        self.remapped_cap_drops += 1
                    valid_h.add(_h(can_s))
                for s in inv:
                    invalid_h.add(_h(s))
                self.total_parsed += len(already) + len(rmp)
                self.total_invalid += len(inv)

        out: List[Optional[str]] = []
        changed = 0
        invalid = 0
        for s in stripped:
            if not s:
                out.append(None)
                invalid += 1
            elif s in remapped:
                out.append(remapped[s])
                changed += 1
            elif s in batch_remapped:
                out.append(batch_remapped[s])
                changed += 1
            elif _h(s) in valid_h:
                out.append(s)
            else:
                out.append(None)
                invalid += 1
        return out, changed, invalid

    def stats(self) -> Dict[str, int]:
        return {
            "valid_canon_hashes": len(self.valid_canon_hashes),
            "invalid_hashes": len(self.invalid_hashes),
            "remapped_entries": len(self.remapped),
            "max_remapped_size": self.max_remapped_size,
            "remapped_cap_drops": self.remapped_cap_drops,
            "total_parsed": self.total_parsed,
            "total_invalid": self.total_invalid,
            "total_cache_hits": self.total_cache_hits,
        }


def _fmt_float_sig(val: float, sig: int = 4) -> str:
    if val is None or not math.isfinite(val):
        return ""
    if val == 0.0:
        return "0"
    return f"{val:.{sig}g}"


def normalize_ingest_batch(
    df: pd.DataFrame,
    smiles_cache: Optional[SmilesCanonicalizerCache] = None,
    canonicalize_smiles: bool = True,
    drop_invalid_rows: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Normalize metric aliases, biological sequence casing, RDKit Canonical_SMILES,
    and backward-compatible aliases (`seq_or_smiles`) on a streaming batch.
    """
    stats: Dict[str, int] = {
        "rows_in": len(df),
        "metrics_normalized": 0,
        "thermodynamic_nM_cleared": 0,
        "smiles_canonicalized": 0,
        "invalid_smiles": 0,
        "empty_binder": 0,
        "empty_target_nonfolding": 0,
        "rows_dropped": 0,
    }
    if df.empty:
        return df, stats

    out = df.copy()
    for col in (
        "binder_seq_or_smiles",
        "binder_chain2_seq",
        "ligand_ccd",
        "binder_representation_format",
        "target_id",
        "target_name",
        "target_sequence",
        "experimental_method",
        "affinity_metric_type",
        "measurement_scope",
        "assay_conditions_or_replicate",
    ):
        if col in out.columns:
            out[col] = out[col].fillna("").astype(str).str.strip()

    if "affinity_metric_type" in out.columns:
        orig_m = out["affinity_metric_type"]
        mapped_m = orig_m.replace(METRIC_NORMALIZATION_MAP)
        stats["metrics_normalized"] = int((orig_m != mapped_m).sum())
        out["affinity_metric_type"] = mapped_m

        thermo_mask = out["affinity_metric_type"].isin(["Thermodynamic_TdS", "Thermodynamic_dH"])
        if thermo_mask.any():
            stats["thermodynamic_nM_cleared"] = int(out.loc[thermo_mask, "affinity_value_nM"].notna().sum())
            out.loc[thermo_mask, ["affinity_value_nM", "pAffinity", "delta_g_kcal_mol"]] = np.nan

    fmt = out["binder_representation_format"]
    bio_mask = fmt.isin(["AA_Sequence", "DNA_Base_Sequence", "RNA_Base_Sequence"])
    if bio_mask.any():
        out.loc[bio_mask, "binder_seq_or_smiles"] = (
            out.loc[bio_mask, "binder_seq_or_smiles"].str.replace(_NON_CANON_WS, "", regex=True).str.upper()
        )
        c2_mask = bio_mask & (out["binder_chain2_seq"] != "")
        if c2_mask.any():
            out.loc[c2_mask, "binder_chain2_seq"] = (
                out.loc[c2_mask, "binder_chain2_seq"].str.replace(_NON_CANON_WS, "", regex=True).str.upper()
            )

    tgt_nonempty = out["target_sequence"] != ""
    if tgt_nonempty.any():
        is_smiles_tgt = out["target_sequence"].str.startswith("SMILES:") | out["target_id"].str.startswith("PUBCHEM_CID_")
        bio_tgt_mask = tgt_nonempty & (~is_smiles_tgt)
        if bio_tgt_mask.any():
            out.loc[bio_tgt_mask, "target_sequence"] = (
                out.loc[bio_tgt_mask, "target_sequence"].str.replace(_NON_CANON_WS, "", regex=True).str.upper()
            )
        smiles_tgt_mask = tgt_nonempty & is_smiles_tgt
        if smiles_tgt_mask.any():
            out.loc[smiles_tgt_mask, "target_sequence"] = out.loc[smiles_tgt_mask, "target_sequence"].str.strip()

    keep_mask = np.ones(len(out), dtype=bool)
    if canonicalize_smiles and smiles_cache is not None:
        smi_mask = fmt == "Canonical_SMILES"
        if smi_mask.any():
            raw_smis = out.loc[smi_mask, "binder_seq_or_smiles"].tolist()
            can_results, changed, invalid = smiles_cache.canonicalize_batch(raw_smis)
            can_smis = [cs if cs is not None else rs for rs, cs in zip(raw_smis, can_results)]
            stats["smiles_canonicalized"] = changed
            stats["invalid_smiles"] = invalid
            out.loc[smi_mask, "binder_seq_or_smiles"] = can_smis
            if drop_invalid_rows and invalid > 0:
                smi_indices = np.flatnonzero(smi_mask.to_numpy())
                for pos, cs in zip(smi_indices, can_results):
                    if cs is None:
                        keep_mask[pos] = False

    empty_binder_mask = (fmt != "PDB_CCD") & (out["binder_seq_or_smiles"] == "")
    stats["empty_binder"] = int(empty_binder_mask.sum())
    if drop_invalid_rows and stats["empty_binder"] > 0:
        keep_mask &= ~empty_binder_mask.to_numpy()

    nonfold_mask = (out["measurement_scope"] != "Folding_Stability") & (~out["target_id"].str.startswith("CELL_LINE:"))
    empty_tgt_mask = nonfold_mask & (out["target_sequence"] == "")
    stats["empty_target_nonfolding"] = int(empty_tgt_mask.sum())
    if drop_invalid_rows and stats["empty_target_nonfolding"] > 0:
        keep_mask &= ~empty_tgt_mask.to_numpy()

    c2 = out["binder_chain2_seq"]
    out["seq_or_smiles"] = np.where(c2 != "", out["binder_seq_or_smiles"] + ":" + c2, out["binder_seq_or_smiles"])

    if drop_invalid_rows and not keep_mask.all():
        stats["rows_dropped"] = int((~keep_mask).sum())
        out = out.loc[keep_mask].reset_index(drop=True)

    return out, stats


class StreamingExactDeduplicator:
    """
    Deterministic, memory-safe exact-measurement deduplicator using 128-bit BLAKE2b digests
    and 96-bit BindingDB RSID keys.
    """

    def __init__(self) -> None:
        self.seen_keys: Set[bytes] = set()
        self.seen_bdb_rsid_keys: Set[bytes] = set()
        self.total_in: int = 0
        self.total_kept: int = 0
        self.total_deduped: int = 0

    def filter_batch(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        if df.empty:
            return df, 0
        n = len(df)
        self.total_in += n

        scopes = df["measurement_scope"].tolist()
        methods = df["experimental_method"].str.lower().tolist()
        metrics = df["affinity_metric_type"].str.lower().tolist()
        temps = df["assay_temperature_C"].to_numpy(dtype=np.float64)
        conds = df["assay_conditions_or_replicate"].str.lower().tolist()
        fmts = df["binder_representation_format"].tolist()
        b1s = df["binder_seq_or_smiles"].tolist()
        b2s = df["binder_chain2_seq"].tolist()
        ccds = df["ligand_ccd"].tolist()
        tseqs = df["target_sequence"].tolist()
        tids = df["target_id"].tolist()
        nonspecs = df["is_nonspecific"].to_numpy(dtype=bool)
        vals_nm = df["affinity_value_nM"].to_numpy(dtype=np.float64)
        dgs = df["delta_g_kcal_mol"].to_numpy(dtype=np.float64)
        enrs = df["enrichment_score"].to_numpy(dtype=np.float64)
        labels = df["binding_label"].to_numpy(dtype=np.int32)
        rids = df["record_id"].tolist()

        keep_mask = np.zeros(n, dtype=bool)
        seen = self.seen_keys
        seen_bdb = self.seen_bdb_rsid_keys
        b2b = hashlib.blake2b

        for i in range(n):
            m_bdb = _BDB_RSID_RE.match(str(rids[i]))
            bdb_key: Optional[bytes] = None
            if m_bdb:
                bdb_key = b2b(f"{m_bdb.group(1)}\x1f{metrics[i]}".encode("utf-8"), digest_size=12).digest()
                if bdb_key in seen_bdb:
                    continue

            binder_id = ccds[i] if fmts[i] == "PDB_CCD" and not b1s[i] else b1s[i]
            target_key = tseqs[i] if tseqs[i] else tids[i]
            temp_str = f"{temps[i]:.2f}" if math.isfinite(temps[i]) else ""
            val_sig = (
                f"{_fmt_float_sig(vals_nm[i])}|{_fmt_float_sig(dgs[i])}|"
                f"{_fmt_float_sig(enrs[i])}|{int(labels[i])}|{1 if nonspecs[i] else 0}"
            )
            key_str = (
                f"{scopes[i]}\x1f{methods[i]}\x1f{metrics[i]}\x1f{temp_str}\x1f{conds[i]}\x1f"
                f"{fmts[i]}\x1f{binder_id}\x1f{b2s[i]}\x1f{target_key}\x1f{val_sig}"
            )
            dig = b2b(key_str.encode("utf-8"), digest_size=16).digest()
            if dig not in seen:
                seen.add(dig)
                if bdb_key is not None:
                    seen_bdb.add(bdb_key)
                keep_mask[i] = True

        kept = int(keep_mask.sum())
        dropped = n - kept
        self.total_kept += kept
        self.total_deduped += dropped
        if dropped == 0:
            return df, 0
        return df.loc[keep_mask].reset_index(drop=True), dropped


def unescape_mysql_str(s: str) -> str:
    """Unescape MySQL dump string literals without materializing intermediate files."""
    if "\\" not in s:
        return s
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            nxt = s[i + 1]
            out.append(_MYSQL_UNESCAPE.get(nxt, nxt))
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_mysql_values_tuples(values_sql: str) -> Iterator[List[Optional[str]]]:
    """Stream-parse a MySQL `VALUES (...),(...)` payload into Python field lists."""
    i = 0
    n = len(values_sql)
    while i < n:
        while i < n and values_sql[i] != "(":
            i += 1
        if i >= n:
            break
        i += 1  # skip '('
        row: List[Optional[str]] = []
        while i < n:
            while i < n and values_sql[i] in " \t":
                i += 1
            if i >= n:
                break
            if values_sql[i] == "'":
                i += 1
                buf: List[str] = []
                while i < n:
                    ch = values_sql[i]
                    if ch == "\\" and i + 1 < n:
                        buf.append(ch)
                        buf.append(values_sql[i + 1])
                        i += 2
                    elif ch == "'":
                        if i + 1 < n and values_sql[i + 1] == "'":
                            buf.append("'")
                            i += 2
                        else:
                            i += 1
                            break
                    else:
                        buf.append(ch)
                        i += 1
                row.append(unescape_mysql_str("".join(buf)))
                while i < n and values_sql[i] in " \t":
                    i += 1
                if i < n and values_sql[i] == ",":
                    i += 1
                    continue
                if i < n and values_sql[i] == ")":
                    i += 1
                    break
            else:
                start = i
                while i < n and values_sql[i] not in ",)":
                    i += 1
                tok = values_sql[start:i].strip()
                row.append(None if tok.upper() == "NULL" else tok)
                if i < n and values_sql[i] == ",":
                    i += 1
                    continue
                if i < n and values_sql[i] == ")":
                    i += 1
                    break
        yield row


class StreamIngestOperator:
    """
    Operator 1: Bounded-Memory Streaming Ingestion & Canonicalization.

    Supports:
      - Arrow Parquet `iter_batches` streaming with configurable `batch_size`, `n_workers`,
        `max_remapped_size`, and output `compression`.
      - Zero-unpack streaming line/row parsing directly over `.gz` and `.tar.gz` archives
        (TSV/CSV and MySQL `.dmp` `INSERT INTO` dumps, modeled on ChEMBL 37 19 GB streaming).
    """

    def __init__(
        self,
        batch_size: int = 250_000,
        n_workers: int = 8,
        max_remapped_size: int = 1_500_000,
        parallel_threshold: int = 4000,
        compression: str = "zstd",
    ) -> None:
        self.batch_size = int(batch_size)
        self.n_workers = int(n_workers)
        self.max_remapped_size = int(max_remapped_size)
        self.parallel_threshold = int(parallel_threshold)
        self.compression = compression

    def stream_parquet_batches(
        self,
        parquet_path: Union[str, Path],
        columns: Optional[Sequence[str]] = None,
        max_rows: Optional[int] = None,
    ) -> Iterator[pd.DataFrame]:
        """Yield Pandas DataFrames chunked via PyArrow `iter_batches` in bounded memory."""
        pf = pq.ParquetFile(str(parquet_path))
        yielded = 0
        for batch in pf.iter_batches(batch_size=self.batch_size, columns=list(columns) if columns else None):
            df = batch.to_pandas()
            if max_rows is not None and yielded + len(df) > max_rows:
                df = df.iloc[: max_rows - yielded].reset_index(drop=True)
                if not df.empty:
                    yield df
                break
            yielded += len(df)
            yield df
            if max_rows is not None and yielded >= max_rows:
                break

    @staticmethod
    def stream_gzip_lines(
        path: Union[str, Path],
        member_suffix: Optional[str] = None,
        encoding: str = "utf-8",
    ) -> Iterator[str]:
        """Zero-unpack line streamer directly over `.gz` or `.tar.gz` archives."""
        p = Path(path)
        name_low = p.name.lower()
        if name_low.endswith((".tar.gz", ".tgz")):
            with tarfile.open(str(p), mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    if member_suffix and not member.name.lower().endswith(member_suffix.lower()):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    try:
                        for raw_line in fobj:
                            yield raw_line.decode(encoding, errors="replace")
                    finally:
                        fobj.close()
        else:
            with gzip.open(str(p), mode="rt", encoding=encoding, errors="replace") as fh:
                for line in fh:
                    yield line

    @classmethod
    def stream_gzip_tsv_batches(
        cls,
        path: Union[str, Path],
        sep: str = "\t",
        chunk_rows: int = 50_000,
        member_suffix: Optional[str] = None,
    ) -> Iterator[pd.DataFrame]:
        """Zero-unpack streaming TSV/CSV chunk reader over `.gz` or `.tar.gz`."""
        lines_iter = cls.stream_gzip_lines(path, member_suffix=member_suffix)
        header_line = next(lines_iter, None)
        if header_line is None:
            return
        cols = [c.strip() for c in header_line.rstrip("\r\n").split(sep)]
        buf: List[List[str]] = []
        for line in lines_iter:
            raw = line.rstrip("\r\n")
            if not raw:
                continue
            parts = raw.split(sep)
            if len(parts) < len(cols):
                parts.extend([""] * (len(cols) - len(parts)))
            elif len(parts) > len(cols):
                parts = parts[: len(cols)]
            buf.append(parts)
            if len(buf) >= chunk_rows:
                yield pd.DataFrame(buf, columns=cols)
                buf = []
        if buf:
            yield pd.DataFrame(buf, columns=cols)

    @classmethod
    def stream_gzip_mysql_inserts(
        cls,
        path: Union[str, Path],
        wanted_tables: Optional[Set[str]] = None,
        member_suffix: str = ".dmp",
    ) -> Iterator[Tuple[str, List[Optional[str]]]]:
        """
        Zero-unpack streaming MySQL `.dmp` parser over `.gz` / `.tar.gz` archives.
        Yields `(table_name, row_values)` without ever unpacking the dump to disk.
        """
        suffix = member_suffix if str(path).lower().endswith((".tar.gz", ".tgz")) else None
        for line in cls.stream_gzip_lines(path, member_suffix=suffix):
            if not line.startswith("INSERT INTO"):
                continue
            m = _INSERT_INTO_RE.match(line)
            if not m:
                continue
            tbl = m.group(1)
            if wanted_tables is not None and tbl not in wanted_tables:
                continue
            for row in parse_mysql_values_tuples(m.group(2)):
                yield tbl, row

    def ingest_parquet(
        self,
        src_path: Union[str, Path],
        dst_path: Union[str, Path],
        canonicalize_smiles: bool = True,
        drop_invalid_rows: bool = False,
        exact_dedup: bool = False,
        max_rows: Optional[int] = None,
    ) -> OperatorMetrics:
        """
        Stream `src_path` in Arrow batches -> enforce schema -> normalize & canonicalize SMILES
        with bounded-memory cache -> optional exact dedup -> stream-write to `dst_path`.
        """
        t0 = time.perf_counter()
        peak_rss = get_rss_mb()
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_suffix(".parquet.tmp")

        rows_in = 0
        rows_out = 0
        agg_stats: Counter = Counter()
        deduper = StreamingExactDeduplicator() if exact_dedup else None

        with SmilesCanonicalizerCache(
            max_remapped_size=self.max_remapped_size,
            n_workers=self.n_workers,
            parallel_threshold=self.parallel_threshold,
        ) as smi_cache:
            writer = pq.ParquetWriter(str(tmp_dst), UNIFIED_ARROW_SCHEMA, compression=self.compression)
            try:
                for df_chunk in self.stream_parquet_batches(src_path, max_rows=max_rows):
                    rows_in += len(df_chunk)
                    df_enforced = enforce_unified_dataframe(df_chunk)
                    df_norm, bstats = normalize_ingest_batch(
                        df_enforced,
                        smiles_cache=smi_cache if canonicalize_smiles else None,
                        canonicalize_smiles=canonicalize_smiles,
                        drop_invalid_rows=drop_invalid_rows,
                    )
                    for k, v in bstats.items():
                        agg_stats[k] += int(v)
                    if deduper is not None and not df_norm.empty:
                        df_norm, n_dup = deduper.filter_batch(df_norm)
                        agg_stats["exact_duplicates_dropped"] += int(n_dup)
                    if not df_norm.empty:
                        tbl = pa.Table.from_pandas(df_norm[UNIFIED_COLUMNS], schema=UNIFIED_ARROW_SCHEMA, preserve_index=False)
                        writer.write_table(tbl)
                        rows_out += len(df_norm)
                    peak_rss = max(peak_rss, get_rss_mb())
            finally:
                writer.close()
            cache_summary = smi_cache.stats()

        os.replace(tmp_dst, dst)
        elapsed = time.perf_counter() - t0
        return OperatorMetrics(
            operator="StreamIngestOperator",
            elapsed_sec=elapsed,
            rows_in=rows_in,
            rows_out=rows_out,
            peak_rss_mb=peak_rss,
            extra={
                "batch_size": self.batch_size,
                "n_workers": self.n_workers,
                "compression": self.compression,
                "stats": dict(agg_stats),
                "smiles_cache": cache_summary,
            },
        )


# ============================================================================
# OPERATOR 2: PhysicsExtractOperator
# ============================================================================

# --- 2A. Immunoglobulin Domain Classifier ---
AA3_TO_1: Dict[str, str] = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
AA3_NONCANON: Set[str] = {
    "XAA", "ASX", "GLX", "SEC", "PYL", "ORN", "NLE", "AIB", "BHA", "HYP", "DAB", "DAP", "CIT",
}

ISOLATED_CONSTANT_PREFIX_RE = re.compile(
    r"^(?:"
    r"ASTKGPSVFPLAP|AKTTPPSVYPLAP|AKTTAPSVYPLAP|AETTAPSVYPLAP|ATTTAPSVYPLAP|"
    r"RTVAAPSVFIFPP|TVAAPSVFIFPP|ADAAPTVSIFPP|RADAAPTVSIFPP|PTVSIFPPSSEQL|"
    r"GQPKAAPSVTLFP|QPKAAPSVTLFPP|GQPKANPTVTLFP|QPKANPTVTLFPP|"
    r"EPKSCDKTHTCPP|DKTHTCPPCPAPE|ESKYGPPCPPCPA|ESKYGPPCPSCPA|"
    r"ERKCCVECPPCPA|ELKTPLGDTTHTC|APELLGGPSVFLF|GGGGSGGGGS(?:EPKSC|DKTHT|ESKYG)"
    r")"
)

HEAVY_VDOM_RE = re.compile(
    r"C[A-Z]{8,24}W[VFYILMA][RKHQ][QKPSEATN][A-Z]{48,110}"
    r"[YFVLIMH][YFCVHL]C[A-Z]{2,42}"
    r"(?:[WFYLRHS]G[A-Z]GT[A-Z][LVMI]TV|G[QKRGA]GT[A-Z][LVMI]TV|SSQGT[A-Z][LVMI]TV)"
)
HEAVY_VDOM_ALT_RE = re.compile(
    r"(?:[EQDAV][VMIK]QL[VQEKL]|Q[VMI]TL[KRQ]|E[VMI]KL[VQE]|Q[VMI]Q[LMV]K|Q[LMV]QL[VQE])"
    r"[A-Z]{10,26}C[A-Z]{8,24}W[VFYILMA][RKHQ][A-Z]{48,110}C[A-Z]{3,40}GT[A-Z]{1,3}TV"
)
LIGHT_VDOM_RE = re.compile(
    r"C[A-Z]{8,26}W[YFLVIH][QKRHL][QKRHPSAT][A-Z]{46,98}"
    r"[YFLVIMH][YFCVHL]C[A-Z]{2,26}FG[A-Z]GT[A-Z]{1,3}[LVMIKR]"
)
LIGHT_VDOM_ALT_RE = re.compile(
    r"(?:DIQMT|DIVMT|EIVLT|EIVMT|DIVLT|DVVMT|DVLMT|DIELT|QIVLT|QSVLT|SYELT|QSALT|QAVLT|QTVVT|SSELT|NFMLT|LPVLT|NIQMT|AIQLT|AIRMT|VIWMT|ENVLT|QIVLS|DVVLT)"
    r"[A-Z]{10,26}C[A-Z]{8,26}W[YFLVIH][QKRHL][A-Z]{46,98}C[A-Z]{2,26}F[GS][A-Z]GT"
)
VHH_FR2_HALLMARK_RE = re.compile(
    r"W[FY]RQ[A-Z]{2,6}(?:[KRQGN]ERE|[KRQG]GRE|KQRE|KQR[ED]L|EREL|EREF|GREL|GREF|FERG|TERE|RERE|KEHE|KELE|KERE|QERE)|"
    r"WVRQ[A-Z]{2,6}(?:KERE|QERE|EREF|EREL|KEHE)|"
    r"C[A-Z]{2,38}RGQGT[QL]VTVSS|"
    r"WGQGTQVTVSS"
)
CH1_CONSTANT_RE = re.compile(r"ASTKGPSVFPLAP|AKTTPPSVYPLAP|AKTTAPSVYPLAP|AETTAPSVYPLAP")
FC_HINGE_RE = re.compile(r"DKTHTCPPCP|EPKSCDKTHT|ESKYGPPCPP|ESKYGPPCPS|ERKCCVECPP")
CL_CONSTANT_RE = re.compile(r"RTVAAPSVFIFPP|TVAAPSVFIFPP|GQPKAAPSVTLFP|QPKAAPSVTLFPP|GQPKANPTVTLFP|ADAAPTVSIFPP")

VHH_LABEL_RE = re.compile(
    r"\b(?:vhh\d*|nanobod(?:y|ies)|sdab|isvd|single[- ]domain|camelid|heavy[- ]chain[- ]only|hcAb|\bnb\d*)\b",
    re.I,
)
VH_LABEL_RE = re.compile(
    r"(?:\bvh\b|\bv_h\b|\bhcvr\b|\bhvr\b|heavy\s+chain\s+variable|variable\s+heavy|\bhc\b|heavy\s+chain)",
    re.I,
)
VL_LABEL_RE = re.compile(
    r"(?:\bvl\b|\bv_l\b|\bvk\b|\bvκ\b|\bvλ\b|\blcvr\b|\blvr\b|light\s+chain\s+variable|variable\s+light|\blc\b|light\s+chain|kappa|lambda)",
    re.I,
)
CDR_LABEL_RE = re.compile(r"\b(?:h?cdr[123]|l?cdr[123]|cdr-?[hl][123]|fr[1234])\b", re.I)

# --- 2B. Chemical / Macrocycle / Synthesis-Intermediate SMARTS & Adducts ---
AMIDE_SMARTS = Chem.MolFromSmarts("[#7][CX3](=[OX1])[#6,#7]")
STRICT_AMIDE_SMARTS = Chem.MolFromSmarts("[NX3,NX4+;!$(N=*);!$(N#*)][CX3](=[OX1])[#6,#7]")
PEPTIDE_UNIT_SMARTS = Chem.MolFromSmarts("[#7X3,#7X4+][#6X4][#6X3](=[OX1])")
FREE_THIOL_SMARTS = Chem.MolFromSmarts("[SX2H1]")
ALPHA_AA_REPEAT_SMARTS = Chem.MolFromSmarts(
    "[NX3,NX4+][CX4H]([*])[CX3](=[OX1])[NX3][CX4H]([*])[CX3](=[OX1])[NX3][CX4H]([*])[CX3](=[OX1])[NX3]"
)

NBOC_SMARTS = Chem.MolFromSmarts("[#7][CX3](=[OX1])[OX2][CX4]([CH3])([CH3])[CH3]")
TBU_ESTER_SMARTS = Chem.MolFromSmarts("[#6][CX3](=[OX1])[OX2][CX4]([CH3])([CH3])[CH3]")
AG2_BOC_SMARTS = Chem.MolFromSmarts("CC(C)(C)OC(=O)N")
AG2_TBU_ESTER_SMARTS = Chem.MolFromSmarts("CC(C)(C)OC(=O)[#6]")
FMOC_SMARTS = Chem.MolFromSmarts("O=C(OCC1c2ccccc2-c2ccccc21)N")
BPIN_SMARTS = Chem.MolFromSmarts("B1OC(C)(C)C(C)(C)O1")
BORONATE_ESTER_SMARTS = Chem.MolFromSmarts("[#5](O[#6])O[#6]")
ISONITRILE_SMARTS = Chem.MolFromSmarts("[#6-]#[#7+]")
ISONITRILE_RE = re.compile(r"\[C-\]#\[N\+\]|\[N\+\]#\[C-\]")
FREE_CARBAMIC_ACID_SMARTS = Chem.MolFromSmarts("[#7][CX3](=[OX1])[OX2H1]")
BENZOPHENONE_IMINE_SMARTS = Chem.MolFromSmarts("[#7]=[CX3](c1ccccc1)c1ccccc1")
DIBENZYL_PHOSPHATE_SMARTS = Chem.MolFromSmarts("P(=O)(OCc1ccccc1)OCc1ccccc1")
N_TFA_SMARTS = Chem.MolFromSmarts("[#7][CX3](=[OX1])C(F)(F)F")

ALLOWED_ORGANIC_ATOMS: Set[int] = {1, 6, 7, 8, 9, 15, 16, 17, 34, 35, 53}
FORBIDDEN_PEPTIDE_METALS: Set[str] = {"B", "Si", "Sn", "Pd", "Pt", "As", "Hg", "Se"}

ALLOWED_COUNTERIONS: Set[str] = {
    "Cl", "[Cl-]", "Br", "[Br-]", "I", "[I-]", "F", "[F-]",
    "[Na+]", "[K+]", "[Li+]", "[Ca+2]", "[Mg+2]", "[Zn+2]", "[NH4+]", "N",
    "O", "[OH-]", "[H+]",
    "CO", "CCO", "CC(C)O",
    "O=CO", "[O-]C=O",
    "CC(=O)O", "CC(=O)[O-]",
    "O=C(O)C(F)(F)F", "O=C([O-])C(F)(F)F",
    "CS(=O)(=O)O", "CS(=O)(=O)[O-]",
    "O=S(=O)(O)O", "O=S(=O)([O-])O", "O=S(=O)([O-])[O-]",
    "O=P(O)(O)O", "O=P([O-])(O)O", "O=P([O-])([O-])O",
    "O=C(O)O", "O=C([O-])O",
    "O=N(=O)O", "O=[N+]([O-])[O-]",
    "O=C(O)C(=O)O", "O=C([O-])C(=O)O", "O=C([O-])C(=O)[O-]",
    "O=C(O)/C=C/C(=O)O", "O=C(O)/C=C\\C(=O)O", "O=C(O)C=CC(=O)O",
    "O=C([O-])/C=C/C(=O)O", "O=C([O-])/C=C\\C(=O)O",
    "O=C(O)CCC(=O)O", "O=C([O-])CCC(=O)O",
    "O=C(O)C(O)C(O)C(=O)O", "O=C(O)[C@H](O)[C@@H](O)C(=O)O", "O=C(O)[C@@H](O)[C@@H](O)C(=O)O",
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",
    "Cc1ccc(S(=O)(=O)O)cc1", "Cc1ccc(S(=O)(=O)[O-])cc1",
    "O=S(=O)(O)c1ccccc1", "O=S(=O)([O-])c1ccccc1",
}

_UNCHARGER = rdMolStandardize.Uncharger()
_SMI_MASS_CACHE: Dict[str, Tuple[float, float, int, bool]] = {}

UNIT_TO_NM: Dict[str, float] = {
    "fm": 1e-6, "femtomolar": 1e-6,
    "pm": 1e-3, "picomolar": 1e-3,
    "nm": 1.0, "nanomolar": 1.0,
    "um": 1e3, "µm": 1e3, "μm": 1e3, "micromolar": 1e3,
    "mm": 1e6, "millimolar": 1e6,
    "m": 1e9, "molar": 1e9,
}

_NUM_CELL_RE = re.compile(
    r"^([<>≤≥~=\s]*)"
    r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\d+(?:\.\d+)?\s*[×xX\*]\s*10\s*\^?\s*[-+]?\s*\d+)"
    r"(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?)?"
    r"\s*(fM|pM|nM|uM|µM|μM|mM|M|femtomolar|picomolar|nanomolar|micromolar|millimolar)?$",
    re.IGNORECASE,
)

CLONE_PREFIX_STRIP_RE = re.compile(
    r"^(?:anti-[A-Za-z0-9\-]+[\s,;]+)?(?:clone|mAb|Fab|IgG[1-4]?|hIgG[1-4]?|scFv|VHH|Ab)[\s\-_#:]*",
    re.IGNORECASE,
)
CLONE_SUFFIX_STRIP_RE = re.compile(
    r"[\s\-_]+(?:variable\s*\(?V[HL]\)?\s*region|V[HL]|H[CV]R|L[CV]R|HC|LC|heavy\s*chain|light\s*chain)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IgClassification:
    seq: str
    kind: str  # "VHH", "VH", "VL", "scFv", "HC_Full", "LC_Full", "VHH_Fc", "CDR", "Non_Ig"
    has_signal_peptide: bool = False
    is_camelid_hallmark: bool = False


@dataclass(frozen=True)
class JoinedClone:
    clone_stem: str
    raw_name: str
    seq1: str
    seq2: str
    binder_format: str
    seq1_sid: int = 0
    seq2_sid: int = 0


def parse_three_letter_aa_block(seq_body: str, min_len: int = 85) -> str:
    """Convert WIPO ST.25 3-letter amino acid sequence block into 1-letter canonical 20-AA."""
    if not seq_body:
        return ""
    tokens = re.findall(r"\b([A-Za-z]{3})\b", seq_body)
    if len(tokens) < min_len:
        return ""
    out: List[str] = []
    for tok in tokens:
        up = tok.upper()
        if up in AA3_TO_1:
            out.append(AA3_TO_1[up])
        else:
            return ""
    seq = "".join(out)
    if len(seq) < min_len or (len(seq) >= 18 and set(seq).issubset({"A", "C", "G", "T", "U"})):
        return ""
    return seq


def clean_raw_aa_sequence(raw: str) -> str:
    """Clean whitespace, numbering, SEQ ID annotations, and punctuation from a patent sequence."""
    if not raw:
        return ""
    s = unicodedata.normalize("NFKC", str(raw)).strip()
    s = re.sub(r"[\(\[]?\s*SEQ\s*ID\s*NOs?\.?\s*:?\s*\d*\s*[\)\]]?", " ", s, flags=re.I)
    s = re.sub(r"\(\s*\d{2,4}\s*(?:aa|amino\s+acids?)\s*\)", " ", s, flags=re.I)
    s = re.sub(r"^\s*\d+\s*[\)\]]\s*", " ", s)
    if re.search(r"\bXaa\b|\[[A-Z]/[A-Z]\]|\bPEG\b|\bNle\b|\bAib\b", s, re.I):
        return ""
    s = re.sub(r"[\d\s\u00a0\u2002\u2003\u2009\u200b]+", "", s)
    s = s.strip(".;,*•·-–—()[]{}:")
    s_up = s.upper()
    if not s_up or not AA_RE.fullmatch(s_up):
        return ""
    if len(s_up) >= 18 and set(s_up).issubset({"A", "C", "G", "T", "U"}):
        return ""
    if len(s_up) >= 24:
        acgt = sum(s_up.count(ch) for ch in ("A", "C", "G", "T", "U"))
        if acgt / len(s_up) >= 0.94:
            return ""
    return s_up


def classify_ig_sequence(raw_seq: str, label_hint: str = "", patent_is_vhh: bool = False) -> IgClassification:
    """Classify a 20-AA sequence into its exact Immunoglobulin chain role, rejecting Fc/constant/CDR."""
    seq = clean_raw_aa_sequence(raw_seq)
    if not seq:
        return IgClassification("", "Non_Ig")

    n = len(seq)
    if n < 85:
        if 4 <= n <= 42 and len(set(seq)) >= 3:
            return IgClassification(seq, "CDR")
        return IgClassification(seq, "Non_Ig")

    if len(set(seq)) < 8 or ISOLATED_CONSTANT_PREFIX_RE.search(seq):
        return IgClassification(seq, "Non_Ig")
    if n < 95 and CDR_LABEL_RE.search(label_hint or ""):
        return IgClassification(seq, "CDR")

    h_matches = list(HEAVY_VDOM_RE.finditer(seq)) or list(HEAVY_VDOM_ALT_RE.finditer(seq))
    l_matches = list(LIGHT_VDOM_RE.finditer(seq)) or list(LIGHT_VDOM_ALT_RE.finditer(seq))

    first_h_start = h_matches[0].start() if h_matches else 9999
    first_l_start = l_matches[0].start() if l_matches else 9999
    if min(first_h_start, first_l_start) > 65:
        return IgClassification(seq, "Non_Ig")

    has_leader = bool(seq.startswith("M") and min(first_h_start, first_l_start) >= 32)
    has_ch1 = bool(CH1_CONSTANT_RE.search(seq))
    has_fc = bool(FC_HINGE_RE.search(seq))
    has_cl = bool(CL_CONSTANT_RE.search(seq))
    has_vhh_fr2 = bool(VHH_FR2_HALLMARK_RE.search(seq[:180]))
    hint_vhh = bool(VHH_LABEL_RE.search(label_hint or ""))

    if h_matches and l_matches and n >= 205:
        h_span = h_matches[0].span()
        non_overlapping_l = [m for m in l_matches if m.start() >= h_span[1] - 10 or m.end() <= h_span[0] + 10]
        if non_overlapping_l:
            if has_ch1 and n >= 450:
                return IgClassification(seq, "HC_Full", has_leader, False)
            if 205 <= n <= 560 and not has_ch1 and not has_cl:
                return IgClassification(seq, "scFv", has_leader, False)

    if len(h_matches) >= 2 and not l_matches and not has_ch1 and 215 <= n <= 560:
        if has_vhh_fr2 or hint_vhh or patent_is_vhh:
            return IgClassification(seq, "VHH", has_leader, True)

    if h_matches and (not l_matches or first_h_start < first_l_start):
        if n < 95:
            return IgClassification(seq, "Non_Ig")
        if has_fc and not has_ch1 and 320 <= n <= 435:
            return IgClassification(seq, "VHH_Fc", has_leader, True)
        if has_ch1 and 205 <= n <= 525:
            return IgClassification(seq, "HC_Full", has_leader, False)
        if 95 <= n <= 185:
            if has_vhh_fr2 or hint_vhh or (patent_is_vhh and not VL_LABEL_RE.search(label_hint or "")):
                return IgClassification(seq, "VHH", has_leader, True)
            return IgClassification(seq, "VH", has_leader, False)

    if l_matches:
        if has_cl and 195 <= n <= 270:
            return IgClassification(seq, "LC_Full", has_leader, False)
        if 85 <= n <= 160:
            return IgClassification(seq, "VL", has_leader, False)

    return IgClassification(seq, "Non_Ig")


def expand_table_grid(html_or_tag: Union[str, Tag]) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Expand HTML (`colspan`, `rowspan`) and CALS XML (`namest`, `nameend`, `morerows`) tables
    into aligned 2D `(text_grid, molfile_grid)` matrices so multi-row headers never misalign.
    """
    if isinstance(html_or_tag, str):
        soup = BeautifulSoup(html_or_tag, "lxml")
        tb = soup.find(["table", "tgroup"]) or soup
    else:
        tb = html_or_tag

    colspec_map: Dict[str, int] = {}
    for idx, cs in enumerate(tb.find_all("colspec")):
        cname = cs.get("colname")
        if cname:
            colspec_map[str(cname).strip()] = idx

    tr_list = tb.find_all(["tr", "row"])
    if not tr_list:
        return [], []

    grid_txt: Dict[Tuple[int, int], str] = {}
    grid_mol: Dict[Tuple[int, int], str] = {}
    occupied: Set[Tuple[int, int]] = set()
    max_col = 0

    for r_idx, tr in enumerate(tr_list):
        c_cursor = 0
        cells = tr.find_all(["th", "td", "entry"], recursive=False)
        if not cells:
            cells = tr.find_all(["th", "td", "entry"])
        for cell in cells:
            while (r_idx, c_cursor) in occupied:
                c_cursor += 1

            colspan = 1
            rowspan = 1
            if cell.get("colspan"):
                try:
                    colspan = max(1, min(30, int(str(cell.get("colspan")).strip())))
                except Exception:
                    colspan = 1
            elif cell.get("namest") and cell.get("nameend"):
                ns, ne = str(cell.get("namest")).strip(), str(cell.get("nameend")).strip()
                if ns in colspec_map and ne in colspec_map:
                    c_cursor = colspec_map[ns]
                    while (r_idx, c_cursor) in occupied:
                        c_cursor += 1
                    colspan = max(1, colspec_map[ne] - colspec_map[ns] + 1)
                else:
                    m1, m2 = re.search(r"(\d+)$", ns), re.search(r"(\d+)$", ne)
                    if m1 and m2:
                        colspan = max(1, min(30, int(m2.group(1)) - int(m1.group(1)) + 1))

            if cell.get("rowspan"):
                try:
                    rowspan = max(1, min(30, int(str(cell.get("rowspan")).strip())))
                except Exception:
                    rowspan = 1
            elif cell.get("morerows"):
                try:
                    rowspan = max(1, min(30, int(str(cell.get("morerows")).strip()) + 1))
                except Exception:
                    rowspan = 1

            txt = re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()
            cell_html = str(cell)
            m_mol = re.search(r'file="([^"]+?\.MOL)"', cell_html, re.IGNORECASE)
            mol_f = m_mol.group(1) if m_mol else ""

            for dr in range(rowspan):
                for dc in range(colspan):
                    rr, cc = r_idx + dr, c_cursor + dc
                    occupied.add((rr, cc))
                    grid_txt[(rr, cc)] = txt if dr == 0 else (txt if rowspan <= 4 and len(txt) <= 30 else "")
                    if dr == 0 and dc == 0 and mol_f:
                        grid_mol[(rr, cc)] = mol_f
            c_cursor += colspan
            if c_cursor > max_col:
                max_col = c_cursor

    if max_col == 0:
        return [], []

    out_txt: List[List[str]] = []
    out_mol: List[List[str]] = []
    for r_idx in range(len(tr_list)):
        rt = [grid_txt.get((r_idx, c_idx), "") for c_idx in range(max_col)]
        rm = [grid_mol.get((r_idx, c_idx), "") for c_idx in range(max_col)]
        if any(rt) or any(rm):
            out_txt.append(rt)
            out_mol.append(rm)
    return out_txt, out_mol


_TRANSPOSED_ROW_METRIC_RE = re.compile(
    r"^(?:kd|ki|ic\s*50|ec\s*50|vh|vl|hc|lc|hcvr|lcvr|vhh|scfv|seq\s*id)\b",
    re.IGNORECASE,
)


def untranspose_table_if_needed(grid: List[List[str]]) -> Tuple[List[List[str]], bool]:
    """
    Detect transposed patent tables (where metrics/chains occupy column 0 and clones/compounds
    occupy columns 1..K across rows 0..2) and transpose back to canonical row-per-entity layout.
    """
    if len(grid) < 2 or len(grid[0]) < 3:
        return grid, False

    col0_hits = sum(1 for row in grid[1:] if row and _TRANSPOSED_ROW_METRIC_RE.search(row[0].strip()))
    hdr0_hits = sum(1 for cell in grid[0][1:] if _TRANSPOSED_ROW_METRIC_RE.search(cell.strip()))
    if col0_hits >= 2 and hdr0_hits == 0:
        # Handle optional banner super-header row 0 spanning value columns 1..K
        work = grid
        row0_vals = {c.strip() for c in grid[0][1:] if c.strip()}
        if len(grid) >= 3 and len(row0_vals) <= 1 and len({c.strip() for c in grid[1][1:] if c.strip()}) >= 2:
            work = grid[1:]
        n_cols = max(len(r) for r in work)
        padded = [r + [""] * (n_cols - len(r)) for r in work]
        transposed = [[padded[r][c] for r in range(len(padded))] for c in range(n_cols)]
        return transposed, True
    return grid, False


def normalize_clone_stem(raw_name: str) -> str:
    """Normalize antibody clone identifiers by stripping glued prefixes (`Fab06D02`, `IgG1-06D02`, `mAb-`)."""
    s = unicodedata.normalize("NFKC", str(raw_name or "")).strip()
    s = CLONE_PREFIX_STRIP_RE.sub("", s).strip()
    s = CLONE_SUFFIX_STRIP_RE.sub("", s).strip()
    s = re.sub(r"[^A-Za-z0-9\-_.]", "", s).strip("-_.").upper()
    return s


class CrossTableCloneJoiner:
    """
    Join separate Heavy Chain (VH/HC) and Light Chain (VL/LC) SEQ-ID tables across a patent,
    enforcing strict Ig domain gates (`seq1 >= 95 aa`, `seq2 >= 85 aa`, `VH != VL`, zero Fc/CDR).
    """

    def __init__(self, seq_id_bank: Dict[int, str], patent_is_vhh: bool = False) -> None:
        self.seq_id_bank = {int(k): clean_raw_aa_sequence(v) for k, v in seq_id_bank.items()}
        self.patent_is_vhh = patent_is_vhh
        self._heavy: Dict[str, Tuple[str, int, IgClassification, str]] = {}
        self._light: Dict[str, Tuple[str, int, IgClassification, str]] = {}
        self._single: Dict[str, Tuple[str, int, IgClassification, str]] = {}

    def ingest_table_grid(self, grid: List[List[str]]) -> None:
        if len(grid) < 2:
            return
        grid, _ = untranspose_table_if_needed(grid)
        hdr = [c.lower().strip() for c in grid[0]]
        clone_col = 0
        vh_col = -1
        vl_col = -1
        single_col = -1

        for idx, h in enumerate(hdr):
            if idx == 0 and any(tok in h for tok in ("clone", "antibody", "mab", "fab", "name", "id", "variant")):
                clone_col = idx
            if VHH_LABEL_RE.search(h) or "scfv" in h:
                single_col = idx
            elif VH_LABEL_RE.search(h) and not VL_LABEL_RE.search(h):
                vh_col = idx
            elif VL_LABEL_RE.search(h) and not VH_LABEL_RE.search(h):
                vl_col = idx

        for row in grid[1:]:
            if clone_col >= len(row):
                continue
            raw_clone = row[clone_col].strip()
            stem = normalize_clone_stem(raw_clone)
            if not stem:
                continue

            if single_col >= 0 and single_col < len(row):
                self._register_cell(stem, raw_clone, row[single_col], role_hint="single")
            if vh_col >= 0 and vh_col < len(row):
                self._register_cell(stem, raw_clone, row[vh_col], role_hint="heavy")
            if vl_col >= 0 and vl_col < len(row):
                self._register_cell(stem, raw_clone, row[vl_col], role_hint="light")

    def _resolve_seq_cell(self, cell: str) -> Tuple[int, str]:
        s = str(cell or "").strip()
        m_sid = re.search(r"(?:SEQ\s*ID\s*NO\.?\s*:?\s*)?(\d+)\b", s, re.IGNORECASE)
        if m_sid and len(re.sub(r"[^A-Za-z]", "", s)) < 30:
            sid = int(m_sid.group(1))
            if sid in self.seq_id_bank:
                return sid, self.seq_id_bank[sid]
        cleaned = clean_raw_aa_sequence(s)
        return 0, cleaned

    def _register_cell(self, stem: str, raw_clone: str, cell: str, role_hint: str) -> None:
        sid, seq = self._resolve_seq_cell(cell)
        if not seq:
            return
        is_vhh_ctx = self.patent_is_vhh and (role_hint == "single")
        hint = "VHH" if is_vhh_ctx else role_hint
        cls = classify_ig_sequence(seq, label_hint=hint, patent_is_vhh=is_vhh_ctx)
        if cls.kind in ("CDR", "Non_Ig"):
            return
        if cls.kind in ("VHH", "VHH_Fc", "scFv"):
            self._single.setdefault(stem, (raw_clone, sid, cls, seq))
        elif cls.kind in ("VH", "HC_Full") and len(seq) >= 95:
            self._heavy.setdefault(stem, (raw_clone, sid, cls, seq))
        elif cls.kind in ("VL", "LC_Full") and len(seq) >= 85:
            self._light.setdefault(stem, (raw_clone, sid, cls, seq))

    def build_joined_clones(self) -> List[JoinedClone]:
        out: List[JoinedClone] = []
        for stem, (raw_name, sid, cls, seq) in sorted(self._single.items()):
            if len(seq) >= 95:
                bfmt = "scFv" if cls.kind == "scFv" else "VHH_Nanobody"
                out.append(JoinedClone(stem, raw_name, seq, "", bfmt, seq1_sid=sid, seq2_sid=0))

        for stem in sorted(set(self._heavy.keys()) & set(self._light.keys())):
            raw_h, sid_h, cls_h, seq_h = self._heavy[stem]
            _raw_l, sid_l, cls_l, seq_l = self._light[stem]
            if len(seq_h) < 95 or len(seq_l) < 85 or seq_h == seq_l:
                continue
            bfmt = "Paired_IgG_HC_LC" if (cls_h.kind == "HC_Full" or cls_l.kind == "LC_Full") else "Paired_VH_VL"
            out.append(JoinedClone(stem, raw_h, seq_h, seq_l, bfmt, seq1_sid=sid_h, seq2_sid=sid_l))
        return out


# --- 2C. Macrocyclic Peptide SMILES Ring / Amide / Free-Thiol Checker ---
def validate_macrocyclic_peptide_smiles(
    smi: str,
    expected_mw: Optional[float] = None,
    mw_tol: float = 3.0,
    reject_uncyclized_dithiol: bool = True,
) -> Tuple[bool, str, str, str]:
    """
    Validate an RDKit SMILES as a genuine modified or macrocyclic peptide.
    Returns `(is_valid, canonical_smiles, binder_format, reason)`.
    """
    if not smi or "." in smi:
        return False, "", "", "empty_or_multicomponent"
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return False, "", "", "invalid_rdkit_smiles"
    if any(a.GetSymbol() in FORBIDDEN_PEPTIDE_METALS for a in mol.GetAtoms()):
        return False, "", "", "forbidden_organometallic_atom"
    if len(Chem.GetMolFrags(mol)) != 1:
        return False, "", "", "multicomponent_fragment"
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 25 or n_heavy > 750:
        return False, "", "", f"heavy_atom_bounds_{n_heavy}"
    if AMIDE_SMARTS is not None and len(mol.GetSubstructMatches(AMIDE_SMARTS)) < 3:
        return False, "", "", "lt_3_amides"
    if STRICT_AMIDE_SMARTS is not None and len(mol.GetSubstructMatches(STRICT_AMIDE_SMARTS)) < 3:
        return False, "", "", "lt_3_strict_amides"
    if PEPTIDE_UNIT_SMARTS is not None and len(mol.GetSubstructMatches(PEPTIDE_UNIT_SMARTS)) < 2:
        return False, "", "", "lt_2_aa_backbone_units"

    rings = mol.GetRingInfo().AtomRings()
    is_macro = any(len(r) >= 9 for r in rings)
    if reject_uncyclized_dithiol and FREE_THIOL_SMARTS is not None:
        n_free_sh = len(mol.GetSubstructMatches(FREE_THIOL_SMARTS))
        if n_free_sh >= 2 and not is_macro:
            return False, "", "", "uncyclized_2SH_free_thiol"

    if expected_mw is not None and expected_mw > 200.0:
        calc_mw = float(Descriptors.MolWt(mol))
        calc_exact = float(Descriptors.ExactMolWt(mol))
        if min(abs(calc_mw - expected_mw), abs(calc_exact - expected_mw)) > mw_tol:
            return False, "", "", f"mw_mismatch_calc_{calc_exact:.2f}_exp_{expected_mw:.2f}"

    can = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    if not can or "." in can or Chem.MolFromSmiles(can) is None:
        return False, "", "", "canonical_roundtrip_failed"

    bfmt = "Macrocyclic_Peptide_SMILES" if is_macro else "Modified_Peptide_SMILES"
    return True, can, bfmt, "ok"


# --- 2D. LC-MS [M+H]+ Exact-Mass Balance & SMARTS Synthesis-Intermediate Quarantine ---
def get_smiles_mass_and_ha(can_smi: str) -> Tuple[float, float, int, bool]:
    """Cached `(exact_mw, avg_mw, heavy_atoms, has_cl_or_br)` per canonical SMILES."""
    if not can_smi:
        return 0.0, 0.0, 0, False
    hit = _SMI_MASS_CACHE.get(can_smi)
    if hit is not None:
        return hit
    mol = Chem.MolFromSmiles(can_smi)
    if mol is None:
        return 0.0, 0.0, 0, False
    exact_mw = float(Descriptors.ExactMolWt(mol))
    avg_mw = float(Descriptors.MolWt(mol))
    ha = int(mol.GetNumHeavyAtoms())
    has_hal = any(a.GetAtomicNum() in (17, 35) for a in mol.GetAtoms())
    res = (exact_mw, avg_mw, ha, has_hal)
    if len(_SMI_MASS_CACHE) < 250_000:
        _SMI_MASS_CACHE[can_smi] = res
    return res


def compute_lcms_adduct_peaks(can_smi: str) -> Dict[str, float]:
    """
    Compute expected LC-MS molecular ion m/z peaks across 10 standard ESI/APCI adducts
    plus 37Cl/81Br (+1.9970 Da) +2 isotopologues and doubly-charged [M+2H]2+ (MW >= 600).
    """
    exact_mw, avg_mw, _ha, has_hal = get_smiles_mass_and_ha(can_smi)
    if exact_mw <= 50.0:
        return {}
    peaks: Dict[str, float] = {
        "[M+H]+_exact": exact_mw + 1.0073,
        "[M+H]+_avg": avg_mw + 1.0080,
        "[M-H]-_exact": exact_mw - 1.0073,
        "[M-H]-_avg": avg_mw - 1.0080,
        "[M+Na]+": exact_mw + 22.9892,
        "[M+NH4]+": exact_mw + 18.0338,
        "[M+K]+": exact_mw + 38.9632,
        "[M]+": exact_mw,
        "[M+HCOO]-": exact_mw + 44.9982,
        "[M+OAc]-": exact_mw + 59.0139,
    }
    if has_hal:
        peaks["[M+H+2]+_37Cl_81Br"] = exact_mw + 1.0073 + 1.9970
        peaks["[M-H+2]-_37Cl_81Br"] = exact_mw - 1.0073 + 1.9970
    if exact_mw >= 600.0:
        peaks["[M+2H]2+_exact"] = (exact_mw + 2.0146) / 2.0
        peaks["[M+2H]2+_avg"] = (avg_mw + 2.0160) / 2.0
    return peaks


def matches_reported_mz(
    can_smi: str,
    mz_values: Sequence[float],
    tol: float = 1.65,
) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Verify whether `can_smi` matches any reported final-step LC-MS m/z across the 10 ESI/APCI
    adducts + 37Cl/81Br +2 isotopologues + [M+2H]2+ within `tol` Da.
    Returns `(matched, best_adduct_name, best_abs_diff_da)`.
    """
    if not can_smi or not mz_values:
        return False, None, None
    peaks = compute_lcms_adduct_peaks(can_smi)
    if not peaks:
        return False, None, None
    best_adduct: Optional[str] = None
    best_diff: Optional[float] = None
    for mz in mz_values:
        if mz is None or not math.isfinite(float(mz)):
            continue
        mz_f = float(mz)
        for name, pk in peaks.items():
            diff = abs(pk - mz_f)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_adduct = name
    matched = best_diff is not None and best_diff <= tol
    return matched, best_adduct, best_diff


def quarantine_small_molecule_smiles(
    raw_input: str,
    is_molblock: bool = False,
    min_heavy: int = 17,
    max_heavy: int = 115,
    reject_polypeptide: bool = True,
    reject_ntfa: bool = True,
) -> Tuple[str, str]:
    """
    Clean small-molecule SMILES/MOL block, strip whitelisted pharmaceutical salt counterions,
    and quarantine synthesis intermediates (Bpin/boronates, Fmoc, Boc/tBu, benzophenone-imine,
    free carbamic acid, dibenzyl-phosphate, N-TFA, Si/Sn/Pd/B) and `[C-]#[N+]` isonitrile
    inversion artifacts. Returns `(canonical_smiles, reason)` where `reason == "ok"` on pass.
    """
    if not raw_input or not str(raw_input).strip():
        return "", "empty_input"
    s = str(raw_input).strip()
    if not is_molblock and ISONITRILE_RE.search(s):
        return "", "isonitrile_inversion_artifact"
    try:
        mol = Chem.MolFromMolBlock(s, sanitize=True) if is_molblock else Chem.MolFromSmiles(s)
        if mol is None and not is_molblock and " |" in s:
            mol = Chem.MolFromSmiles(s.split(" |", 1)[0].strip())
        if mol is None or mol.GetNumAtoms() == 0:
            return "", "invalid_rdkit_smiles"
    except Exception:
        return "", "rdkit_parse_exception"

    frags = list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))
    had_ionic_salt = False
    if len(frags) > 1:
        drug_frags = []
        for f in frags:
            ha = f.GetNumHeavyAtoms()
            n_c = sum(1 for a in f.GetAtoms() if a.GetAtomicNum() == 6)
            f_smi = Chem.MolToSmiles(f, isomericSmiles=True, canonical=True)
            if f_smi in ALLOWED_COUNTERIONS:
                if any(a.GetFormalCharge() != 0 for a in f.GetAtoms()) or f_smi in (
                    "Cl", "Br", "I", "O=C(O)C(F)(F)F", "CC(=O)O", "O=CO", "CS(=O)(=O)O"
                ):
                    had_ionic_salt = True
            elif ha >= min_heavy and n_c >= 7:
                drug_frags.append(f)
            else:
                return "", "unrecognized_multicomponent_mixture"
        if len(drug_frags) != 1:
            return "", "ambiguous_drug_fragment_count"
        mol = drug_frags[0]
        if had_ionic_salt:
            try:
                mol = _UNCHARGER.uncharge(mol)
                Chem.SanitizeMol(mol)
            except Exception:
                return "", "salt_uncharge_failed"

    ha = mol.GetNumHeavyAtoms()
    if ha < min_heavy or ha > max_heavy:
        return "", f"heavy_atom_bounds_{ha}"

    # Quarantine SMARTS intermediates BEFORE atomic-number rejection so Bpin/boronate get exact tags
    smarts_checks: List[Tuple[str, Any]] = [
        ("isonitrile_inversion_artifact", ISONITRILE_SMARTS),
        ("bpin_boronate_intermediate", BPIN_SMARTS),
        ("boronate_ester_intermediate", BORONATE_ESTER_SMARTS),
        ("fmoc_protecting_group", FMOC_SMARTS),
        ("nboc_protecting_group", NBOC_SMARTS),
        ("tbu_ester_intermediate", TBU_ESTER_SMARTS),
        ("free_carbamic_acid_intermediate", FREE_CARBAMIC_ACID_SMARTS),
        ("benzophenone_imine_intermediate", BENZOPHENONE_IMINE_SMARTS),
        ("dibenzyl_phosphate_intermediate", DIBENZYL_PHOSPHATE_SMARTS),
    ]
    if reject_ntfa:
        smarts_checks.append(("n_tfa_intermediate", N_TFA_SMARTS))
    for reason, pat in smarts_checks:
        if pat is not None and mol.HasSubstructMatch(pat):
            return "", reason

    n_carbons = 0
    n_polar_hetero = 0
    n_no = 0
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum not in ALLOWED_ORGANIC_ATOMS:
            return "", f"forbidden_element_Z{anum}_{atom.GetSymbol()}"
        if anum == 6:
            n_carbons += 1
        elif anum in (7, 8, 15, 16):
            n_polar_hetero += 1
            if anum in (7, 8):
                n_no += 1
    if n_carbons < 7 or n_polar_hetero < 2 or n_no < 1:
        return "", "insufficient_organic_complexity"
    if rdMolDescriptors.CalcNumRings(mol) < 1:
        return "", "acyclic_fragment"

    if ha <= 35:
        if AG2_BOC_SMARTS is not None and mol.HasSubstructMatch(AG2_BOC_SMARTS):
            return "", "nboc_protecting_group"
        if AG2_TBU_ESTER_SMARTS is not None and mol.HasSubstructMatch(AG2_TBU_ESTER_SMARTS):
            return "", "tbu_ester_intermediate"

    if reject_polypeptide and ALPHA_AA_REPEAT_SMARTS is not None and AMIDE_SMARTS is not None:
        if len(mol.GetSubstructMatches(ALPHA_AA_REPEAT_SMARTS)) >= 2 and len(mol.GetSubstructMatches(AMIDE_SMARTS)) >= 5:
            return "", "polypeptide_misclassified_as_sm"

    can_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    if not can_smi or "." in can_smi or "*" in can_smi or ISONITRILE_RE.search(can_smi):
        return "", "post_canonical_invalid"
    return can_smi, "ok"


# --- 2E. Unit Detection, Numeric Cell Parsing & Thermodynamic Parity ---
def detect_unit_in_text(text: str) -> Tuple[str, bool]:
    """
    Detect explicit potency unit or p-scale (`pIC50`/`pKi`/`pKd`/`pEC50`), stripping
    reagent/enzyme/ATP concentrations like `(20 nM enz.)` or `[400 uM ATP]` first.
    """
    if not text:
        return "", False
    s = str(text).replace("−", "-")
    s = re.sub(
        r"[\(\[]\s*\d+(?:\.\d+)?\s*(?:fM|pM|nM|uM|µM|μM|mM|M)\s*(?:enz\.?|enzyme|ATP|GTP|substrate|probe|tracer|peptide|ligand|buffer)?\s*[\)\]]",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:fM|pM|nM|uM|µM|μM|mM)\s*(?:enz\.?|enzyme|ATP|GTP|substrate|probe|tracer)\b",
        " ",
        s,
        flags=re.IGNORECASE,
    )
    if re.search(r"\bp(?:IC\s*50|EC\s*50|K\s*[diDI])\b", s):
        return "plog", True
    if re.search(r"(?:[\(\[\s,/]|in\s+)(?:fm|femtomolar)\b", s, re.IGNORECASE):
        return "fm", False
    if re.search(r"(?:[\(\[\s,/]|in\s+)(?:pm|picomolar)\b", s, re.IGNORECASE):
        return "pm", False
    if re.search(r"(?:[\(\[\s,/]|in\s+)(?:nm|nanomolar)\b", s, re.IGNORECASE):
        return "nm", False
    if re.search(r"(?:[\(\[\s,/]|in\s+)(?:um|µm|μm|micromolar|umol/l|µmol/l|μmol/l)\b", s, re.IGNORECASE):
        return "um", False
    if re.search(r"(?:[\(\[\s,/]|in\s+)(?:mm|millimolar)\b", s, re.IGNORECASE):
        return "mm", False
    if re.search(r"[\(\[]\s*(?:M|mol\s*/\s*l)\s*[\)\]]|\bin\s+molar\b", s, re.IGNORECASE):
        return "m", False
    return "", False


def parse_numeric_affinity_cell(
    raw_cell: str,
    default_unit: str = "nm",
    is_plog: bool = False,
) -> Tuple[Optional[float], str]:
    """
    Strictly parse quantitative or single-sided censored affinity cells, inverting
    inequality direction when converting `pIC50`/`pKd`/`pKi` to nM (`pIC50 < 8.48` -> `> 3.31 nM`).
    Rejects letter bins (A/B/C), range bins (`10-100`), and percentages (`%`).
    """
    if not raw_cell:
        return None, ""
    s = html_mod.unescape(str(raw_cell)).replace("−", "-").replace(",", "").strip()
    s = re.sub(r"\s*\(\s*n\s*=\s*\d+\s*\)\s*$", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\s+[\*†‡§¶]+\s*$", "", s).strip()
    if not s or not any(ch.isdigit() for ch in s) or "%" in s:
        return None, ""
    if re.search(r"\d\s*[-–—~]\s*\d", s) and not re.search(r"[eE][-+]?\d+$|10\s*\^?\s*-\s*\d+", s):
        return None, ""
    m = _NUM_CELL_RE.match(s)
    if not m:
        return None, ""
    raw_rel, raw_num, inline_unit = m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()

    rel_clean = raw_rel.replace(" ", "")
    rel_map = {"": "=", "=": "=", "~": "=", "≈": "=", "<": "<", "<=": "<=", "≤": "<=", "=<": "<=", ">": ">", ">=": ">=", "≥": ">=", "=>": ">="}
    if rel_clean not in rel_map:
        return None, ""
    rel = rel_map[rel_clean]

    try:
        if re.search(r"[×xX\*]\s*10", raw_num):
            parts = re.split(r"[×xX\*]\s*10\s*\^?", raw_num)
            val = float(parts[0].strip()) * (10.0 ** int(parts[1].replace(" ", "")))
        else:
            val = float(raw_num)
    except Exception:
        return None, ""

    if not math.isfinite(val):
        return None, ""

    if is_plog and not inline_unit:
        if not (3.0 <= val <= 12.5):
            return None, ""
        val_nm = 10.0 ** (9.0 - val)
        inv = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}
        return val_nm, inv[rel]

    if val <= 0.0:
        return None, ""
    u_key = (inline_unit or default_unit or "").strip().lower().replace("µ", "u").replace("μ", "u")
    mult = UNIT_TO_NM.get(u_key)
    if mult is None:
        return None, ""
    val_nm = val * mult
    if not (AFFINITY_MIN_NM <= val_nm <= AFFINITY_MAX_NM):
        return None, ""
    return val_nm, rel


def compute_thermo_and_v2_label(
    val_nm: float,
    rel: str = "=",
    temp_c: float = 25.0,
) -> Tuple[float, float, int, bool]:
    """Compute `(pAffinity, delta_g_kcal_mol, binding_label, is_nonspecific)` per V2 physics invariants."""
    p_aff = 9.0 - math.log10(val_nm)
    t_k = 273.15 + (temp_c if math.isfinite(temp_c) and -10.0 <= temp_c <= 100.0 else 25.0)
    dg = -R_KCAL * t_k * LN10 * p_aff
    if val_nm >= BINDING_THRESHOLD_NM:
        return p_aff, dg, 0, True
    if rel in (">", ">="):
        return p_aff, dg, -1, False
    return p_aff, dg, 1, False


def validate_thermodynamic_parity(
    df: pd.DataFrame,
    paff_tol: float = 0.05,
    dg_tol: float = 0.35,
) -> Dict[str, Any]:
    """Verify exact thermodynamic consistency and physical bounds across a DataFrame."""
    n = len(df)
    aff = pd.to_numeric(df["affinity_value_nM"], errors="coerce").to_numpy(dtype=np.float64)
    paff = pd.to_numeric(df["pAffinity"], errors="coerce").to_numpy(dtype=np.float64)
    dg = pd.to_numeric(df["delta_g_kcal_mol"], errors="coerce").to_numpy(dtype=np.float64)
    temp_c = pd.to_numeric(
        df["assay_temperature_C"] if "assay_temperature_C" in df.columns else pd.Series(np.nan, index=df.index),
        errors="coerce",
    ).fillna(25.0).to_numpy(dtype=np.float64)
    scope = df["measurement_scope"].fillna("").astype(str).to_numpy() if "measurement_scope" in df.columns else np.full(n, "")

    nonpos_mask = np.isfinite(aff) & (aff <= 0.0)
    lt_1fm_mask = np.isfinite(aff) & (aff > 0.0) & (aff < AFFINITY_MIN_NM)
    gt_10m_mask = np.isfinite(aff) & (aff > AFFINITY_MAX_NM)
    folding_nm_mask = (scope == "Folding_Stability") & np.isfinite(aff)

    paff_viol = np.zeros(n, dtype=bool)
    max_paff_diff = 0.0
    both_ap = np.isfinite(aff) & (aff > 0.0) & np.isfinite(paff)
    if both_ap.any():
        exp_p = 9.0 - np.log10(aff[both_ap])
        diff_p = np.abs(exp_p - paff[both_ap])
        max_paff_diff = float(diff_p.max())
        paff_viol[both_ap] = diff_p > paff_tol

    dg_viol = np.zeros(n, dtype=bool)
    max_dg_diff = 0.0
    both_pd = np.isfinite(paff) & np.isfinite(dg) & (scope != "Folding_Stability")
    if both_pd.any():
        t_k = np.clip(273.15 + temp_c[both_pd], 263.15, 373.15)
        exp_dg = -R_KCAL * t_k * LN10 * paff[both_pd]
        diff_dg = np.abs(exp_dg - dg[both_pd])
        max_dg_diff = float(diff_dg.max())
        dg_viol[both_pd] = diff_dg > dg_tol

    any_viol = nonpos_mask | lt_1fm_mask | gt_10m_mask | folding_nm_mask | paff_viol | dg_viol
    return {
        "non_positive_affinity_nM": int(nonpos_mask.sum()),
        "extreme_lt_1fM": int(lt_1fm_mask.sum()),
        "extreme_gt_10M": int(gt_10m_mask.sum()),
        "folding_with_affinity_nM": int(folding_nm_mask.sum()),
        "pAffinity_mismatch": int(paff_viol.sum()),
        "pAffinity_max_abs_diff": max_paff_diff,
        "deltaG_mismatch": int(dg_viol.sum()),
        "deltaG_max_abs_diff": max_dg_diff,
        "violation_mask": any_viol,
        "passed": not bool(any_viol.any()),
    }


def build_biomolecular_constraint_registry(
    paff_tol: float = 0.05,
    dg_tol: float = 0.35,
) -> PhysicsConstraintRegistry:
    """Build the default biomolecular Sigma_phys constraint registry."""
    reg = PhysicsConstraintRegistry()

    def _thermo_check(df: pd.DataFrame) -> ConstraintResult:
        res = validate_thermodynamic_parity(df, paff_tol=paff_tol, dg_tol=dg_tol)
        mask = res.pop("violation_mask")
        v_cnt = int(mask.sum())
        return ConstraintResult(
            constraint_name="thermodynamic_parity",
            domain="biomolecular",
            severity="error",
            passed=(v_cnt == 0),
            violation_count=v_cnt,
            violation_mask=mask,
            samples=df.loc[mask, "record_id"].head(5).tolist() if v_cnt and "record_id" in df.columns else [],
            details=res,
        )

    def _seq_format_check(df: pd.DataFrame) -> ConstraintResult:
        n = len(df)
        mask = np.zeros(n, dtype=bool)
        fmt = df["binder_representation_format"].fillna("").astype(str)
        b1 = df["binder_seq_or_smiles"].fillna("").astype(str)

        aa_m = fmt == "AA_Sequence"
        if aa_m.any():
            mask[aa_m.to_numpy()] |= (~b1.loc[aa_m].str.match(AA_RE)).to_numpy()
        dna_m = fmt == "DNA_Base_Sequence"
        if dna_m.any():
            mask[dna_m.to_numpy()] |= (~b1.loc[dna_m].str.match(DNA_RE)).to_numpy()
        rna_m = fmt == "RNA_Base_Sequence"
        if rna_m.any():
            mask[rna_m.to_numpy()] |= (~b1.loc[rna_m].str.match(RNA_RE)).to_numpy()
        mask |= b1.str.contains(GENOTYPE_OR_HASH_RE, na=False).to_numpy()

        v_cnt = int(mask.sum())
        return ConstraintResult(
            constraint_name="sequence_alphabet_and_no_placeholders",
            domain="biomolecular",
            severity="error",
            passed=(v_cnt == 0),
            violation_count=v_cnt,
            violation_mask=mask,
            samples=b1[mask].head(5).tolist() if v_cnt else [],
        )

    def _target_presence_check(df: pd.DataFrame) -> ConstraintResult:
        scope = df["measurement_scope"].fillna("").astype(str)
        tid = df["target_id"].fillna("").astype(str)
        tseq = df["target_sequence"].fillna("").astype(str)
        need_tgt = (scope != "Folding_Stability") & (~tid.str.startswith("CELL_LINE:"))
        mask = (need_tgt & (tseq == "")).to_numpy() | tid.str.startswith("PROT_SEQ_").to_numpy() | tseq.str.startswith("PROT_SEQ_").to_numpy()
        v_cnt = int(mask.sum())
        return ConstraintResult(
            constraint_name="target_sequence_completeness",
            domain="biomolecular",
            severity="error",
            passed=(v_cnt == 0),
            violation_count=v_cnt,
            violation_mask=mask,
            samples=tid[mask].head(5).tolist() if v_cnt else [],
        )

    reg.register("thermodynamic_parity", _thermo_check, domain="biomolecular", description="pAffinity, deltaG, and 1 fM..10 M bounds")
    reg.register("sequence_alphabet_and_no_placeholders", _seq_format_check, domain="biomolecular", description="Strict AA/DNA/RNA alphabet & zero genotype placeholders")
    reg.register("target_sequence_completeness", _target_presence_check, domain="biomolecular", description="Non-folding binding rows require complete target sequences")
    return reg


class PhysicsExtractOperator:
    """
    Operator 2: Domain-Physics Extraction & Invariant Validation (Sigma_phys).

    Exposes structured extraction primitives (2D HTML/CALS table grid expansion,
    transposed-table recovery, cross-table VH/VL clone joining, Ig domain classifier,
    macrocyclic peptide checker, LC-MS adduct exact-mass gating, SMARTS synthesis-intermediate
    & isonitrile quarantine) and executes pluggable `PhysicsConstraintRegistry` gates.
    """

    def __init__(self, registry: Optional[PhysicsConstraintRegistry] = None) -> None:
        self.registry = registry if registry is not None else build_biomolecular_constraint_registry()

    def expand_table(self, html_or_tag: Union[str, Tag], auto_untranspose: bool = True) -> Tuple[List[List[str]], List[List[str]], bool]:
        txt_grid, mol_grid = expand_table_grid(html_or_tag)
        was_transposed = False
        if auto_untranspose and txt_grid:
            txt_grid, was_transposed = untranspose_table_if_needed(txt_grid)
        return txt_grid, mol_grid, was_transposed

    @staticmethod
    def join_vh_vl_tables(
        table_grids: Sequence[List[List[str]]],
        seq_id_bank: Dict[int, str],
        patent_is_vhh: bool = False,
    ) -> List[JoinedClone]:
        joiner = CrossTableCloneJoiner(seq_id_bank=seq_id_bank, patent_is_vhh=patent_is_vhh)
        for g in table_grids:
            joiner.ingest_table_grid(g)
        return joiner.build_joined_clones()

    @staticmethod
    def classify_ig(raw_seq: str, label_hint: str = "", patent_is_vhh: bool = False) -> IgClassification:
        return classify_ig_sequence(raw_seq, label_hint=label_hint, patent_is_vhh=patent_is_vhh)

    @staticmethod
    def check_macrocyclic_peptide(
        smi: str,
        expected_mw: Optional[float] = None,
        mw_tol: float = 3.0,
        reject_uncyclized_dithiol: bool = True,
    ) -> Tuple[bool, str, str, str]:
        return validate_macrocyclic_peptide_smiles(
            smi,
            expected_mw=expected_mw,
            mw_tol=mw_tol,
            reject_uncyclized_dithiol=reject_uncyclized_dithiol,
        )

    @staticmethod
    def check_lcms_mass_balance(
        can_smi: str,
        mz_values: Sequence[float],
        tol: float = 1.65,
    ) -> Tuple[bool, Optional[str], Optional[float]]:
        return matches_reported_mz(can_smi, mz_values, tol=tol)

    @staticmethod
    def quarantine_small_molecule(
        raw_smiles: str,
        is_molblock: bool = False,
        min_heavy: int = 17,
        max_heavy: int = 115,
    ) -> Tuple[str, str]:
        return quarantine_small_molecule_smiles(
            raw_smiles, is_molblock=is_molblock, min_heavy=min_heavy, max_heavy=max_heavy
        )

    @staticmethod
    def check_thermodynamic_parity(
        df: pd.DataFrame,
        paff_tol: float = 0.05,
        dg_tol: float = 0.35,
    ) -> Dict[str, Any]:
        return validate_thermodynamic_parity(df, paff_tol=paff_tol, dg_tol=dg_tol)

    def filter_dataframe(
        self,
        df: pd.DataFrame,
        domains: Optional[Sequence[str]] = None,
        drop_violations: bool = True,
    ) -> Tuple[pd.DataFrame, PhysicsAuditSummary, OperatorMetrics]:
        t0 = time.perf_counter()
        summary = self.registry.evaluate(df, domains=domains)
        out_df = df.loc[summary.pass_mask].reset_index(drop=True) if drop_violations else df.copy()
        elapsed = time.perf_counter() - t0
        metrics = OperatorMetrics(
            operator="PhysicsExtractOperator",
            elapsed_sec=elapsed,
            rows_in=len(df),
            rows_out=len(out_df),
            peak_rss_mb=get_rss_mb(),
            extra={"violated_rows": summary.violated_rows, "passed": summary.passed},
        )
        return out_df, summary, metrics


# ============================================================================
# OPERATOR 3: ResolveLineageOperator
# ============================================================================

BIOLIPOX_RE = re.compile(r"\bBiolipox(?:\s+AB)?\b", re.IGNORECASE)
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

DISGUISED_ORIGIN_RE = re.compile(
    r"(?:^\d+\s*\(|^pubchem\b|NEEDS_HYDRATION|Unresolved|Author\s+Affiliation\s+Unlisted|"
    r"EMBL-EBI\s+Dataset\s+Depositor|Anne\s+Hersey|&#\d+|&amp;|"
    r"\b(?:surechembl|bindingdb|chembl|iedb|biolip|biolip2|ppb-affinity|ppb_affinity|"
    r"skempi|skempi2|pdbbind|bindingmoad|huggingface|jglaser|bindingnorm|sabdab|thera-sabdab|"
    r"cov-abdab|drugcentral|iuphar|gtopdb|wombat|zinc|drugbank|pdsp|404ll|omnidisplay|"
    r"google\s+patents|uspto|wipo|epo)\b)",
    re.IGNORECASE,
)

PATENT_DISGUISED_ORIGIN_RE = re.compile(
    r"(?:" + DISGUISED_ORIGIN_RE.pattern + r"|\bpubchem\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProvenanceNode:
    """Canonical primary provenance node in G_prov."""

    normalized_ref_id: str
    original_source_type: str
    experiment_origin_lab_or_company: str
    original_title_or_patent_title: str = ""
    open_access_source_url: str = ""
    original_reference_id: str = ""


def is_disguised_origin(origin: str, is_patent: bool = False) -> bool:
    """Return True if an origin string is an aggregator, depositor ID, curator leak, or unlisted placeholder."""
    s = str(origin or "").strip()
    if not s:
        return True
    low = s.lower()
    if low in {"tba", "tbd", "unknown", "none", "n/a", "na", "null", "nan", "individual", "unassigned", "patent assignee"}:
        return True
    s_no_biolipox = BIOLIPOX_RE.sub("", s).strip()
    rx = PATENT_DISGUISED_ORIGIN_RE if is_patent else DISGUISED_ORIGIN_RE
    return bool(rx.search(s_no_biolipox))


def sanitize_origin_string(raw_origin: str, is_patent: bool = False) -> str:
    """Clean HTML entities & boilerplate, returning `""` if the origin fails anti-aggregator checks."""
    s = str(raw_origin or "").strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return ""
    if "&" in s:
        s = re.sub(r"&#(\d+)(?!;)", lambda m: f"&#{m.group(1)};", s)
        s = html_mod.unescape(s)
        if "&" in s:
            s = html_mod.unescape(s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-")
    if is_patent:
        s = re.sub(r"\s*\((?:Patent\s+Assignee|Patent\s+Inventor|Patent\s+Applicant[^)]*)\)\s*$", "", s, flags=re.I).strip()
        s = re.sub(r"\s*(?:\[[A-Z]{2}\]|\([A-Z]{2}\))\s*$", "", s).strip()
        if CJK_CHAR_RE.search(s) or not re.search(r"[A-Za-z]{2,}", s):
            return ""
    if is_disguised_origin(s, is_patent=is_patent):
        return ""
    if is_patent:
        return f"{s} (Patent Assignee)"
    return s


class ResolveLineageOperator:
    """
    Operator 3: Primary Provenance DAG Mapper & Anti-Aggregator Disguise Sanitizer (G_prov).

    Resolves secondary/raw reference strings along `raw_ref -> normalized_ref_id -> primary_node`,
    keeps `aggregator_source` strictly orthogonal to `experiment_origin_lab_or_company`, and
    downgrades unresolved/disguised origins explicitly to `Unresolved_Secondary` instead of
    silently leaking aggregators, depositor IDs, or curator names.
    """

    def __init__(
        self,
        master_nodes: Optional[Dict[str, ProvenanceNode]] = None,
        alias_edges: Optional[Dict[str, str]] = None,
    ) -> None:
        self.master_nodes: Dict[str, ProvenanceNode] = dict(master_nodes or {})
        self.alias_edges: Dict[str, str] = dict(alias_edges or {})

    @classmethod
    def from_provenance_master_parquet(cls, path: Union[str, Path]) -> "ResolveLineageOperator":
        df = pq.read_table(str(path)).to_pandas()
        nodes: Dict[str, ProvenanceNode] = {}
        for row in df.itertuples(index=False):
            nid = str(getattr(row, "normalized_ref_id", "") or "").strip()
            ost = str(getattr(row, "original_source_type", "") or "").strip()
            orig = str(getattr(row, "experiment_origin_lab_or_company", "") or "").strip()
            if not nid or ost == "Unresolved_Secondary" or is_disguised_origin(orig):
                continue
            nodes[nid] = ProvenanceNode(
                normalized_ref_id=nid,
                original_source_type=ost,
                experiment_origin_lab_or_company=orig,
                original_title_or_patent_title=str(getattr(row, "original_title_or_patent_title", "") or "").strip(),
                open_access_source_url=str(getattr(row, "open_access_source_url", "") or "").strip(),
                original_reference_id=str(getattr(row, "original_reference_id", "") or "").strip(),
            )
        return cls(master_nodes=nodes)

    def add_node(self, node: ProvenanceNode) -> None:
        self.master_nodes[node.normalized_ref_id] = node

    def add_alias_edge(self, secondary_ref: str, primary_ref: str) -> None:
        src_n = normalize_ref_id(secondary_ref) or secondary_ref.strip()
        dst_n = normalize_ref_id(primary_ref) or primary_ref.strip()
        if src_n and dst_n and src_n != dst_n:
            self.alias_edges[src_n] = dst_n

    def resolve_ref_dag(self, raw_ref: str, max_hops: int = 8) -> Tuple[str, Optional[ProvenanceNode], int]:
        """Follow DAG edges with cycle protection to reach the canonical primary ProvenanceNode."""
        cur = normalize_ref_id(raw_ref) or str(raw_ref or "").strip()
        visited: Set[str] = set()
        hops = 0
        while cur and cur in self.alias_edges and cur not in visited and hops < max_hops:
            visited.add(cur)
            cur = self.alias_edges[cur]
            hops += 1
        return cur, self.master_nodes.get(cur), hops

    def resolve_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, OperatorMetrics]:
        t0 = time.perf_counter()
        out = df.copy()
        n = len(out)
        if n == 0:
            return out, OperatorMetrics("ResolveLineageOperator", 0.0, 0, 0, get_rss_mb())

        orig_refs = out["original_reference_id"].fillna("").astype(str).tolist()
        norm_refs = out["normalized_ref_id"].fillna("").astype(str).tolist()
        src_types = out["original_source_type"].fillna("").astype(str).tolist()
        origins = out["experiment_origin_lab_or_company"].fillna("").astype(str).tolist()
        titles = out["original_title_or_patent_title"].fillna("").astype(str).tolist()
        urls = out["open_access_source_url"].fillna("").astype(str).tolist()
        aggs = out["aggregator_source"].fillna("").astype(str).tolist()

        new_nref: List[str] = []
        new_ost: List[str] = []
        new_orig: List[str] = []
        new_title: List[str] = []
        new_url: List[str] = []
        new_agg: List[str] = []

        resolved_via_dag = 0
        disguises_purged = 0
        unresolved_count = 0
        total_hops = 0

        for i in range(n):
            seed_ref = norm_refs[i] or orig_refs[i]
            can_ref, node, hops = self.resolve_ref_dag(seed_ref)
            total_hops += hops
            agg_val = aggs[i]
            orig_val = origins[i].strip()
            ost_val = src_types[i].strip()
            title_val = titles[i].strip()
            url_val = urls[i].strip()

            if node is not None:
                resolved_via_dag += 1
                if is_disguised_origin(orig_val) and orig_val and not agg_val:
                    agg_val = orig_val
                new_nref.append(node.normalized_ref_id)
                new_ost.append(node.original_source_type)
                new_orig.append(node.experiment_origin_lab_or_company)
                new_title.append(title_val or node.original_title_or_patent_title)
                new_url.append(url_val or node.open_access_source_url)
                new_agg.append(agg_val)
            else:
                # Check if existing row is already clean primary provenance
                is_pat = (ost_val == "Patent") or can_ref.startswith("PATENT:")
                if ost_val != "Unresolved_Secondary" and orig_val:
                    if is_disguised_origin(orig_val):
                        disguises_purged += 1
                        if not agg_val:
                            agg_val = orig_val
                        new_nref.append(can_ref)
                        new_ost.append("Unresolved_Secondary")
                        new_orig.append("Unresolved_Secondary")
                        new_title.append(title_val)
                        new_url.append(url_val)
                        new_agg.append(agg_val)
                        unresolved_count += 1
                    else:
                        clean_orig = sanitize_origin_string(orig_val, is_patent=is_pat) if ("&#" in orig_val or "&amp;" in orig_val) else orig_val
                        new_nref.append(can_ref)
                        new_ost.append(ost_val or ("Patent" if is_pat else "Primary_Literature"))
                        new_orig.append(clean_orig or orig_val)
                        new_title.append(title_val)
                        new_url.append(url_val)
                        new_agg.append(agg_val)
                else:
                    new_nref.append(can_ref)
                    new_ost.append("Unresolved_Secondary")
                    new_orig.append("Unresolved_Secondary")
                    new_title.append(title_val)
                    new_url.append(url_val)
                    new_agg.append(agg_val)
                    unresolved_count += 1

        out["normalized_ref_id"] = new_nref
        out["original_source_type"] = new_ost
        out["experiment_origin_lab_or_company"] = new_orig
        out["original_title_or_patent_title"] = new_title
        out["open_access_source_url"] = new_url
        out["aggregator_source"] = new_agg

        elapsed = time.perf_counter() - t0
        return out, OperatorMetrics(
            operator="ResolveLineageOperator",
            elapsed_sec=elapsed,
            rows_in=n,
            rows_out=n,
            peak_rss_mb=get_rss_mb(),
            extra={
                "resolved_via_dag": resolved_via_dag,
                "disguises_purged": disguises_purged,
                "unresolved_secondary": unresolved_count,
                "primary_attribution_rate": round((n - unresolved_count) / n, 6) if n else 1.0,
                "total_dag_hops": total_hops,
            },
        )


# ============================================================================
# OPERATOR 4: PartitionDedupOperator
# ============================================================================

_REL_CENSORED_RE = re.compile(r"(?:^|;)rel=>=?")
_REL_LT_RE = re.compile(r"(?:^|;)rel=<=?")
_PATENT_DOC_ROOT_RE = re.compile(r"^([A-Z]{2}\d+)")

_ASSIGNEE_BOILERPLATE: Set[str] = {
    "inc", "incorporated", "ltd", "limited", "llc", "llp", "lp", "plc", "corp", "corporation",
    "co", "company", "ag", "gmbh", "kg", "kgaa", "sa", "sas", "sarl", "bv", "nv", "ab", "as",
    "oy", "kk", "spa", "srl", "pty", "pte", "holdings", "holding", "operations",
    "pharma", "pharmaceutical", "pharmaceuticals", "therapeutics", "biosciences", "bioscience",
    "biotech", "biotechnology", "biopharma", "biopharmaceutical", "biopharmaceuticals",
    "biologics", "medicine", "medicines",
}


def patent_doc_root(pat_ref: str) -> str:
    """Extract jurisdiction+number document root (`PATENT:US10123456B2` -> `US10123456`)."""
    tok = str(pat_ref or "").split(":", 1)[-1].strip().upper()
    m = _PATENT_DOC_ROOT_RE.match(tok)
    return m.group(1) if m else tok


def normalize_assignee_core(origin: str) -> str:
    """Normalize primary patent assignee stem for cross-family duplicate detection."""
    s = html_mod.unescape(str(origin or "")).strip()
    if not s:
        return ""
    s = re.sub(r"\s*\((?:Patent\s+Assignee|Patent\s+Inventor|Patent\s+Applicant[^)]*)\)\s*$", "", s, flags=re.I).strip()
    first = s.split(";")[0].strip().lower()
    tokens = re.findall(r"[a-z0-9]+", first)
    if not tokens:
        return ""
    core = [t for t in tokens if t not in _ASSIGNEE_BOILERPLATE]
    joined = " ".join(core).strip()
    return joined if len(joined) >= 3 else " ".join(tokens).strip()


class CrossFamilyPatentDeduplicator:
    """
    Suppresses cross-jurisdiction (`US/EP/WO/CN/JP/KR`) & continuation patent duplicates
    on identical `(binder, target, metric, sig4(val), censor_dir)` within the same
    patent family ID, doc root, or normalized assignee core — ONLY when the incoming
    row carries a DIFFERENT `normalized_ref_id` from the first patent that claimed it
    (preserving within-patent replicate rows).
    """

    def __init__(self, family_map: Optional[Dict[str, str]] = None) -> None:
        self.family_map: Dict[str, str] = {
            normalize_ref_id(k) or k: str(v).strip().upper()
            for k, v in (family_map or {}).items()
        }
        self._assignee_fp: Dict[bytes, bytes] = {}
        self._family_fp: Dict[bytes, bytes] = {}
        self._docroot_fp: Dict[bytes, bytes] = {}
        self.base_patents_indexed: int = 0
        self.checked_rows: int = 0
        self.suppressed_rows: int = 0
        self.suppressed_by_reason: Dict[str, int] = {
            "same_family_id": 0,
            "same_doc_root": 0,
            "same_assignee_core": 0,
        }

    @staticmethod
    def _h16(s: str) -> bytes:
        return hashlib.blake2b(s.encode("utf-8"), digest_size=16).digest()

    @staticmethod
    def _h8(s: str) -> bytes:
        return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()

    @staticmethod
    def _censor_sig(cond: str, lbl: int) -> str:
        if _REL_CENSORED_RE.search(cond):
            return f">{lbl}"
        if _REL_LT_RE.search(cond):
            return f"<{lbl}"
        return f"={lbl}"

    def _row_keys(
        self,
        nref: str,
        origin: str,
        fmt: str,
        b1: str,
        b2: str,
        ccd: str,
        tseq: str,
        tid: str,
        metric: str,
        val_nm: float,
        cond: str,
        lbl: int,
    ) -> Tuple[Optional[bytes], Optional[bytes], Optional[bytes], bytes]:
        binder_id = ccd if fmt == "PDB_CCD" and not b1 else b1
        target_key = tseq if tseq else tid
        val_s = _fmt_float_sig(val_nm, 4)
        if not binder_id or not target_key or not val_s:
            return None, None, None, b""
        meas_sig = f"{fmt}\x1f{binder_id}\x1f{b2}\x1f{target_key}\x1f{metric.lower()}\x1f{val_s}\x1f{self._censor_sig(cond, lbl)}"
        nref_h = self._h8(nref)
        a_core = normalize_assignee_core(origin)
        k_ass = self._h16(f"A\x1f{a_core}\x1f{meas_sig}") if a_core else None
        fam_id = self.family_map.get(nref, "")
        k_fam = self._h16(f"F\x1f{fam_id}\x1f{meas_sig}") if fam_id else None
        droot = patent_doc_root(nref)
        k_root = self._h16(f"R\x1f{droot}\x1f{meas_sig}") if droot else None
        return k_ass, k_fam, k_root, nref_h

    def index_base_batch(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        pat_mask = (df["original_source_type"] == "Patent") | df["normalized_ref_id"].fillna("").astype(str).str.startswith("PATENT:")
        if not pat_mask.any():
            return
        sub = df.loc[pat_mask]
        for row in sub.itertuples(index=False):
            k_ass, k_fam, k_root, nref_h = self._row_keys(
                str(row.normalized_ref_id or ""),
                str(row.experiment_origin_lab_or_company or ""),
                str(row.binder_representation_format or ""),
                str(row.binder_seq_or_smiles or ""),
                str(row.binder_chain2_seq or ""),
                str(row.ligand_ccd or ""),
                str(row.target_sequence or ""),
                str(row.target_id or ""),
                str(row.affinity_metric_type or ""),
                float(row.affinity_value_nM) if pd.notna(row.affinity_value_nM) else math.nan,
                str(row.assay_conditions_or_replicate or ""),
                int(row.binding_label) if pd.notna(row.binding_label) else -1,
            )
            if not nref_h:
                continue
            if k_ass is not None and k_ass not in self._assignee_fp:
                self._assignee_fp[k_ass] = nref_h
            if k_fam is not None and k_fam not in self._family_fp:
                self._family_fp[k_fam] = nref_h
            if k_root is not None and k_root not in self._docroot_fp:
                self._docroot_fp[k_root] = nref_h
        self.base_patents_indexed += len(sub)

    def filter_incoming_batch(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        if df.empty:
            return df, 0
        n = len(df)
        self.checked_rows += n
        keep = np.ones(n, dtype=bool)
        dropped = 0

        nrefs = df["normalized_ref_id"].fillna("").astype(str).tolist()
        origs = df["experiment_origin_lab_or_company"].fillna("").astype(str).tolist()
        fmts = df["binder_representation_format"].fillna("").astype(str).tolist()
        b1s = df["binder_seq_or_smiles"].fillna("").astype(str).tolist()
        b2s = df["binder_chain2_seq"].fillna("").astype(str).tolist()
        ccds = df["ligand_ccd"].fillna("").astype(str).tolist()
        tseqs = df["target_sequence"].fillna("").astype(str).tolist()
        tids = df["target_id"].fillna("").astype(str).tolist()
        mets = df["affinity_metric_type"].fillna("").astype(str).tolist()
        vals = df["affinity_value_nM"].to_numpy(dtype=np.float64)
        conds = df["assay_conditions_or_replicate"].fillna("").astype(str).tolist()
        lbls = df["binding_label"].to_numpy(dtype=np.int32)

        for i in range(n):
            k_ass, k_fam, k_root, nref_h = self._row_keys(
                nrefs[i], origs[i], fmts[i], b1s[i], b2s[i], ccds[i],
                tseqs[i], tids[i], mets[i], float(vals[i]), conds[i], int(lbls[i]),
            )
            if not nref_h:
                continue
            reason = ""
            if k_fam is not None and k_fam in self._family_fp and self._family_fp[k_fam] != nref_h:
                reason = "same_family_id"
            elif k_root is not None and k_root in self._docroot_fp and self._docroot_fp[k_root] != nref_h:
                reason = "same_doc_root"
            elif k_ass is not None and k_ass in self._assignee_fp and self._assignee_fp[k_ass] != nref_h:
                reason = "same_assignee_core"

            if reason:
                keep[i] = False
                dropped += 1
                self.suppressed_by_reason[reason] += 1
            else:
                if k_ass is not None and k_ass not in self._assignee_fp:
                    self._assignee_fp[k_ass] = nref_h
                if k_fam is not None and k_fam not in self._family_fp:
                    self._family_fp[k_fam] = nref_h
                if k_root is not None and k_root not in self._docroot_fp:
                    self._docroot_fp[k_root] = nref_h

        self.suppressed_rows += dropped
        if dropped == 0:
            return df, 0
        return df.loc[keep].reset_index(drop=True), dropped


class NonAlgebraicMergeError(ValueError):
    """Raised when attempting summary-only incremental re-aggregation on pre-merged
    rows (`n_merged_measurements > 1`) without exact top-tier sufficient statistics
    or raw lineage hydration (`base_unified_parquet`)."""


AGG_STATE_COLUMNS: Tuple[str, ...] = (
    "_top_tier_nm_cnt",
    "_top_tier_dg_cnt",
    "_top_tier_enr_cnt",
    "_top_tier_lbl1_cnt",
    "_top_tier_lbl0_cnt",
    "_top_tier_ns_cnt",
    "_top_tier_peer_cnt",
    "_as_kd_cnt",
    "_as_neg_cnt",
)

AGG_STATE_ARROW_SCHEMA = pa.schema(
    list(PAIR_UNIQUE_ARROW_SCHEMA) + [pa.field(c, pa.int32()) for c in AGG_STATE_COLUMNS]
)


def aggregate_duplicate_groups(
    multi_df: pd.DataFrame,
    lattice: Optional[PrecedenceLattice] = None,
    frozen_srcs: Optional[Set[str]] = None,
    frozen_orgs: Optional[Set[str]] = None,
    frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
    allow_lossy_summary_merge: bool = False,
    return_agg_state: bool = False,
) -> pd.DataFrame:
    """
    Collapse multi-row groups sharing `_pair_digest` into 1 canonical pair record using:
      1. Deterministic 7-tuple mergesort precedence lattice (`PrecedenceLattice`),
      2. AlphaSeq majority-LOD override rule,
      3. Log-space geometric mean (`exp(mean(log(nM)))`) across same-tier peers,
      4. Exact thermodynamic recomputation (`pAffinity`, `delta_g_kcal_mol`, V2 `binding_label`).

    Because top-tier priority geometric mean is non-algebraic over the 44-column summary
    table alone (`n_merged_measurements` counts all tiers while geometric means average
    only winning-tier peers), re-aggregating pre-merged rows (`n_merged_measurements > 1`)
    without exact sufficient statistics (`_top_tier_nm_cnt`, etc.) raises
    `NonAlgebraicMergeError` unless `allow_lossy_summary_merge=True` is explicitly set.
    """
    if multi_df.empty:
        return multi_df

    has_agg_state = "_top_tier_nm_cnt" in multi_df.columns
    if "n_merged_measurements" in multi_df.columns and not has_agg_state and not allow_lossy_summary_merge:
        prev_n_chk = pd.to_numeric(multi_df["n_merged_measurements"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
        if bool((prev_n_chk > 1).any()):
            raise NonAlgebraicMergeError(
                "Top-tier priority geometric mean is non-algebraic over 44-column summary rows "
                "with n_merged_measurements > 1. Supply exact sufficient statistics (_top_tier_nm_cnt) "
                "or hydrate colliding keys from base_unified_parquet via FreezeBlindOperator.incremental_delta_merge, "
                "or explicitly pass allow_lossy_summary_merge=True."
            )

    lat = lattice or PrecedenceLattice()
    work = lat.attach_and_sort(
        multi_df,
        group_col="_pair_digest",
        frozen_srcs=frozen_srcs,
        frozen_orgs=frozen_orgs,
        frozen_winner_rid_hashes=frozen_winner_rid_hashes,
    )

    digs = work["_pair_digest"].tolist()
    w_prov = work["_prov_rank"].to_numpy()
    w_mod = work["_mod_rank"].to_numpy()
    w_qval = work["_quant_valid"].to_numpy()
    w_met = work["_met_rank"].to_numpy()
    w_metrics = work["affinity_metric_type"].fillna("").astype(str).tolist()
    w_methods = work["experimental_method"].fillna("").astype(str).tolist()
    w_prev_msum = (
        work["merged_methods_summary"].fillna("").astype(str).tolist()
        if "merged_methods_summary" in work.columns
        else [""] * len(work)
    )
    w_prev_n = (
        pd.to_numeric(work["n_merged_measurements"], errors="coerce").fillna(1).to_numpy(dtype=np.int32)
        if "n_merged_measurements" in work.columns
        else np.ones(len(work), dtype=np.int32)
    )
    w_nm = work["affinity_value_nM"].to_numpy(dtype=np.float64)
    w_paff = work["pAffinity"].to_numpy(dtype=np.float64)
    w_dg = work["delta_g_kcal_mol"].to_numpy(dtype=np.float64)
    w_enr = work["enrichment_score"].to_numpy(dtype=np.float64)
    w_temp = work["assay_temperature_C"].to_numpy(dtype=np.float64)
    w_lbl = work["binding_label"].to_numpy(dtype=np.int32)
    w_ns = work["is_nonspecific"].to_numpy(dtype=bool)
    w_scopes = work["measurement_scope"].fillna("").astype(str).tolist()

    def _state_arr(col: str, default_arr: np.ndarray) -> np.ndarray:
        if has_agg_state and col in work.columns:
            return pd.to_numeric(work[col], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
        return default_arr

    nm_ok_arr = np.isfinite(w_nm) & (w_nm > 0.0)
    dg_ok_arr = np.isfinite(w_dg)
    enr_ok_arr = np.isfinite(w_enr)
    w_nm_cnt = _state_arr("_top_tier_nm_cnt", np.where(nm_ok_arr, np.maximum(1, w_prev_n), 0).astype(np.int32))
    w_dg_cnt = _state_arr("_top_tier_dg_cnt", np.where(dg_ok_arr, np.maximum(1, w_prev_n), 0).astype(np.int32))
    w_enr_cnt = _state_arr("_top_tier_enr_cnt", np.where(enr_ok_arr, np.maximum(1, w_prev_n), 0).astype(np.int32))
    w_lbl1_cnt = _state_arr("_top_tier_lbl1_cnt", (w_lbl == 1).astype(np.int32))
    w_lbl0_cnt = _state_arr("_top_tier_lbl0_cnt", (w_lbl == 0).astype(np.int32))
    w_ns_cnt = _state_arr("_top_tier_ns_cnt", w_ns.astype(np.int32))
    w_peer_cnt = _state_arr("_top_tier_peer_cnt", np.ones(len(work), dtype=np.int32))
    w_as_kd_cnt = _state_arr(
        "_as_kd_cnt",
        np.array(
            [int(w_prev_n[i]) if (w_metrics[i] == "Kd" and nm_ok_arr[i]) else 0 for i in range(len(work))],
            dtype=np.int32,
        ),
    )
    w_as_neg_cnt = _state_arr(
        "_as_neg_cnt",
        np.array(
            [int(w_prev_n[i]) if w_metrics[i] == "AlphaSeq_Below_LOD" else 0 for i in range(len(work))],
            dtype=np.int32,
        ),
    )

    keep_rows: List[int] = []
    out_n_merged: List[int] = []
    out_meth_sum: List[str] = []
    new_nm: List[float] = []
    new_paff: List[float] = []
    new_dg: List[float] = []
    new_enr: List[float] = []
    new_lbl: List[int] = []
    new_ns: List[bool] = []
    out_state: Dict[str, List[int]] = {c: [] for c in AGG_STATE_COLUMNS}

    start = 0
    n_work = len(work)
    while start < n_work:
        d0 = digs[start]
        end = start + 1
        while end < n_work and digs[end] == d0:
            end += 1

        total_merged = int(np.sum(w_prev_n[start:end]))
        uniq_meths_set: Set[str] = set()
        for idx in range(start, end):
            raw_m = w_prev_msum[idx] if w_prev_msum[idx] else w_methods[idx]
            for m_tok in (t.strip() for t in raw_m.split(";")):
                if m_tok and not m_tok.startswith("(+"):
                    uniq_meths_set.add(m_tok)
        uniq_meths = sorted(uniq_meths_set)
        methods_summary = "; ".join(uniq_meths[:6])
        if len(uniq_meths) > 6:
            methods_summary += f" (+{len(uniq_meths) - 6} more)"

        # AlphaSeq majority-LOD rule
        chosen_idx = start
        n_alphaseq_kd = 0
        n_alphaseq_neg = 0
        first_neg_idx = -1
        all_alphaseq = True
        for idx in range(start, end):
            if "AlphaSeq" not in w_methods[idx]:
                all_alphaseq = False
                break
            n_alphaseq_neg += int(w_as_neg_cnt[idx])
            n_alphaseq_kd += int(w_as_kd_cnt[idx])
            if w_metrics[idx] == "AlphaSeq_Below_LOD" and first_neg_idx == -1:
                first_neg_idx = idx
        if all_alphaseq and n_alphaseq_neg > 0 and n_alphaseq_kd > 0 and n_alphaseq_neg > n_alphaseq_kd:
            chosen_idx = first_neg_idx

        top_prov = w_prov[chosen_idx]
        top_mod = w_mod[chosen_idx]
        top_qval = w_qval[chosen_idx]
        top_met = w_met[chosen_idx]

        peer_nm: List[float] = []
        peer_nm_w: List[float] = []
        peer_dg: List[float] = []
        peer_dg_w: List[float] = []
        peer_enr: List[float] = []
        peer_enr_w: List[float] = []
        peer_n1 = 0
        peer_n0 = 0
        peer_ns_true = 0
        peer_cnt_tot = 0

        for idx in range(start, end):
            if w_prov[idx] == top_prov and w_mod[idx] == top_mod and w_qval[idx] == top_qval and w_met[idx] == top_met:
                if nm_ok_arr[idx] and w_nm_cnt[idx] > 0:
                    peer_nm.append(float(w_nm[idx]))
                    peer_nm_w.append(float(w_nm_cnt[idx]))
                if dg_ok_arr[idx] and w_dg_cnt[idx] > 0:
                    peer_dg.append(float(w_dg[idx]))
                    peer_dg_w.append(float(w_dg_cnt[idx]))
                if enr_ok_arr[idx] and w_enr_cnt[idx] > 0:
                    peer_enr.append(float(w_enr[idx]))
                    peer_enr_w.append(float(w_enr_cnt[idx]))
                peer_n1 += int(w_lbl1_cnt[idx])
                peer_n0 += int(w_lbl0_cnt[idx])
                peer_ns_true += int(w_ns_cnt[idx])
                peer_cnt_tot += int(w_peer_cnt[idx])

        v_nm = float(w_nm[chosen_idx])
        v_paff = float(w_paff[chosen_idx])
        v_dg = float(w_dg[chosen_idx])
        v_enr = float(w_enr[chosen_idx])
        v_lbl = int(w_lbl[chosen_idx])
        v_ns = bool(w_ns[chosen_idx])

        if w_scopes[chosen_idx] == "Folding_Stability":
            if peer_dg:
                v_dg = float(np.average(peer_dg, weights=peer_dg_w))
                v_enr = -v_dg
        elif peer_nm:
            gmean_nm = float(math.exp(float(np.average(np.log(peer_nm), weights=peer_nm_w))))
            v_nm = gmean_nm
            v_paff = float(9.0 - math.log10(gmean_nm))
            t_c = w_temp[chosen_idx]
            t_k = (273.15 + float(t_c)) if math.isfinite(t_c) else 298.15
            v_dg = float(R_KCAL * t_k * math.log(gmean_nm * 1e-9))
            if peer_enr:
                v_enr = float(np.average(peer_enr, weights=peer_enr_w))
            if v_lbl != -1:
                v_lbl = 1 if gmean_nm < BINDING_THRESHOLD_NM else 0
                v_ns = bool(gmean_nm >= BINDING_THRESHOLD_NM)
        elif peer_dg:
            v_dg = float(np.average(peer_dg, weights=peer_dg_w))
            if peer_enr:
                v_enr = float(np.average(peer_enr, weights=peer_enr_w))
        elif peer_enr:
            v_enr = float(np.average(peer_enr, weights=peer_enr_w))
            if peer_n1 + peer_n0 > 0:
                v_lbl = 1 if peer_n1 >= peer_n0 else 0
                v_ns = bool(peer_ns_true > peer_cnt_tot / 2.0)

        keep_rows.append(chosen_idx)
        out_n_merged.append(total_merged)
        out_meth_sum.append(methods_summary)
        new_nm.append(v_nm)
        new_paff.append(v_paff)
        new_dg.append(v_dg)
        new_enr.append(v_enr)
        new_lbl.append(v_lbl)
        new_ns.append(v_ns)
        if return_agg_state:
            out_state["_top_tier_nm_cnt"].append(int(round(sum(peer_nm_w))))
            out_state["_top_tier_dg_cnt"].append(int(round(sum(peer_dg_w))))
            out_state["_top_tier_enr_cnt"].append(int(round(sum(peer_enr_w))))
            out_state["_top_tier_lbl1_cnt"].append(int(peer_n1))
            out_state["_top_tier_lbl0_cnt"].append(int(peer_n0))
            out_state["_top_tier_ns_cnt"].append(int(peer_ns_true))
            out_state["_top_tier_peer_cnt"].append(int(peer_cnt_tot))
            out_state["_as_kd_cnt"].append(int(n_alphaseq_kd) if all_alphaseq else 0)
            out_state["_as_neg_cnt"].append(int(n_alphaseq_neg) if all_alphaseq else 0)
        start = end

    res = work.iloc[keep_rows].copy().reset_index(drop=True)
    res["n_merged_measurements"] = np.asarray(out_n_merged, dtype=np.int32)
    res["merged_methods_summary"] = out_meth_sum
    res["affinity_value_nM"] = np.asarray(new_nm, dtype=np.float64)
    res["pAffinity"] = np.asarray(new_paff, dtype=np.float64)
    res["delta_g_kcal_mol"] = np.asarray(new_dg, dtype=np.float64)
    res["enrichment_score"] = np.asarray(new_enr, dtype=np.float64)
    res["binding_label"] = np.asarray(new_lbl, dtype=np.int32)
    res["is_nonspecific"] = np.asarray(new_ns, dtype=bool)
    if return_agg_state:
        for c in AGG_STATE_COLUMNS:
            res[c] = np.asarray(out_state[c], dtype=np.int32)
    res.drop(
        columns=["_prov_rank", "_frozen_prim", "_mod_rank", "_quant_valid", "_met_rank", "_meth_rank"],
        inplace=True,
    )
    return res


def _attach_pair_keys(df: pd.DataFrame, num_buckets: int) -> Tuple[List[str], List[bytes], np.ndarray]:
    """Compute canonical `_target_key`, 16-byte BLAKE2b `_pair_digest`, and bucket IDs."""
    n = len(df)
    tseqs = df["target_sequence"].fillna("").astype(str).tolist()
    tids = df["target_id"].fillna("").astype(str).tolist()
    fmts = df["binder_representation_format"].fillna("").astype(str).tolist()
    b1s = df["binder_seq_or_smiles"].fillna("").astype(str).tolist()
    b2s = df["binder_chain2_seq"].fillna("").astype(str).tolist()
    ccds = df["ligand_ccd"].fillna("").astype(str).tolist()

    tkeys: List[str] = []
    pdigests: List[bytes] = []
    bucket_ids = np.empty(n, dtype=np.int32)
    b2b = hashlib.blake2b
    for i in range(n):
        tkey = tseqs[i] if tseqs[i] else f"TID:{tids[i]}"
        tkeys.append(tkey)
        dig = b2b(f"{tkey}\x1f{fmts[i]}\x1f{b1s[i]}\x1f{b2s[i]}\x1f{ccds[i]}".encode("utf-8"), digest_size=16).digest()
        pdigests.append(dig)
        bucket_ids[i] = int.from_bytes(dig[:2], "little") % num_buckets
    return tkeys, pdigests, bucket_ids


def _dedup_bucket_dataframe(
    df_b: pd.DataFrame,
    lattice: PrecedenceLattice,
    frozen_srcs: Optional[Set[str]] = None,
    frozen_orgs: Optional[Set[str]] = None,
    frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
    allow_lossy_summary_merge: bool = False,
    return_agg_state: bool = False,
) -> pd.DataFrame:
    if df_b.empty:
        return df_b
    dup_mask = df_b.duplicated(subset=["_pair_digest"], keep=False).to_numpy()
    single_df = df_b.loc[~dup_mask].copy()
    if not single_df.empty:
        if "n_merged_measurements" not in single_df.columns:
            single_df["n_merged_measurements"] = np.int32(1)
        else:
            single_df["n_merged_measurements"] = (
                pd.to_numeric(single_df["n_merged_measurements"], errors="coerce").fillna(1).astype(np.int32)
            )
        if "merged_methods_summary" not in single_df.columns:
            single_df["merged_methods_summary"] = single_df["experimental_method"].fillna("").astype(str)
        else:
            empty_ms = single_df["merged_methods_summary"].fillna("").astype(str) == ""
            single_df.loc[empty_ms, "merged_methods_summary"] = single_df.loc[empty_ms, "experimental_method"].fillna("").astype(str)
        if return_agg_state:
            s_nm = pd.to_numeric(single_df["affinity_value_nM"], errors="coerce").to_numpy(dtype=np.float64)
            s_dg = pd.to_numeric(single_df["delta_g_kcal_mol"], errors="coerce").to_numpy(dtype=np.float64)
            s_enr = pd.to_numeric(single_df["enrichment_score"], errors="coerce").to_numpy(dtype=np.float64)
            s_lbl = pd.to_numeric(single_df["binding_label"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
            s_ns = single_df["is_nonspecific"].fillna(False).to_numpy(dtype=bool)
            s_met = single_df["affinity_metric_type"].fillna("").astype(str)
            s_meth = single_df["experimental_method"].fillna("").astype(str)
            s_is_as = s_meth.str.contains("AlphaSeq", na=False).to_numpy()
            s_nm_ok = np.isfinite(s_nm) & (s_nm > 0.0)
            s_defaults = {
                "_top_tier_nm_cnt": s_nm_ok.astype(np.int32),
                "_top_tier_dg_cnt": np.isfinite(s_dg).astype(np.int32),
                "_top_tier_enr_cnt": np.isfinite(s_enr).astype(np.int32),
                "_top_tier_lbl1_cnt": (s_lbl == 1).astype(np.int32),
                "_top_tier_lbl0_cnt": (s_lbl == 0).astype(np.int32),
                "_top_tier_ns_cnt": s_ns.astype(np.int32),
                "_top_tier_peer_cnt": np.ones(len(single_df), dtype=np.int32),
                "_as_kd_cnt": (s_is_as & (s_met == "Kd").to_numpy() & s_nm_ok).astype(np.int32),
                "_as_neg_cnt": (s_is_as & (s_met == "AlphaSeq_Below_LOD").to_numpy()).astype(np.int32),
            }
            for col_s, def_arr in s_defaults.items():
                if col_s not in single_df.columns:
                    single_df[col_s] = def_arr

    multi_df = df_b.loc[dup_mask].copy()
    dedup_multi = (
        aggregate_duplicate_groups(
            multi_df,
            lattice=lattice,
            frozen_srcs=frozen_srcs,
            frozen_orgs=frozen_orgs,
            frozen_winner_rid_hashes=frozen_winner_rid_hashes,
            allow_lossy_summary_merge=allow_lossy_summary_merge,
            return_agg_state=return_agg_state,
        )
        if not multi_df.empty
        else multi_df
    )

    if not single_df.empty and not dedup_multi.empty:
        out_df = pd.concat([single_df, dedup_multi], ignore_index=True)
    elif not single_df.empty:
        out_df = single_df.reset_index(drop=True)
    else:
        out_df = dedup_multi.reset_index(drop=True)
    return out_df


def _sql_quote_str(val: str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


def _duckdb_compression_sql(compression: str) -> str:
    c = str(compression or "zstd").strip().lower()
    if c in ("none", "uncompressed"):
        return "UNCOMPRESSED"
    if c == "snappy":
        return "SNAPPY"
    if c == "gzip":
        return "GZIP"
    return "ZSTD"


def _build_lattice_sql_cases(lattice: PrecedenceLattice) -> Tuple[str, str, Optional[str]]:
    """Build exact DuckDB SQL CASE expressions mirroring `PrecedenceLattice`."""
    mod_when = " ".join(
        f"WHEN {_sql_quote_str(k)} THEN {int(v)}" for k, v in lattice.modality_priority.items()
    )
    mod_case = f"CASE coalesce(modality, '') {mod_when} ELSE 0 END" if mod_when else "0"

    met_when = " ".join(
        f"WHEN {_sql_quote_str(k)} THEN {int(v)}" for k, v in lattice.metric_priority.items()
    )
    met_case = f"CASE coalesce(affinity_metric_type, '') {met_when} ELSE 2 END" if met_when else "2"

    meth_case: Optional[str] = None
    if lattice.method_tier_fn is method_tier:
        hi_in = ", ".join(_sql_quote_str(x) for x in sorted(HIGH_TIER_METHODS))
        mid_in = ", ".join(_sql_quote_str(x) for x in sorted(MID_TIER_METHODS))
        meth_case = (
            "CASE "
            f"WHEN coalesce(experimental_method, '') IN ({hi_in}) "
            "  OR contains(coalesce(experimental_method, ''), 'SPR') "
            "  OR contains(coalesce(experimental_method, ''), 'ITC') "
            "  OR contains(coalesce(experimental_method, ''), 'BLI') "
            "  OR contains(coalesce(experimental_method, ''), 'KinExA') "
            "  OR contains(coalesce(experimental_method, ''), 'Tite-Seq') "
            "  OR contains(coalesce(experimental_method, ''), 'SORTCERY') "
            "  OR contains(coalesce(experimental_method, ''), 'AUC') THEN 4 "
            f"WHEN coalesce(experimental_method, '') IN ({mid_in}) "
            "  OR contains(coalesce(experimental_method, ''), 'FPA') "
            "  OR contains(coalesce(experimental_method, ''), 'RBA') "
            "  OR contains(coalesce(experimental_method, ''), 'AlphaSeq') "
            "  OR contains(coalesce(experimental_method, ''), 'TR-FRET') "
            "  OR contains(coalesce(experimental_method, ''), 'FRET') "
            "  OR contains(coalesce(experimental_method, ''), 'ELISA') "
            "  OR contains(coalesce(experimental_method, ''), 'Enzymatic') THEN 3 "
            "WHEN contains(coalesce(experimental_method, ''), 'Cell_Assay') "
            "  OR contains(coalesce(experimental_method, ''), 'Biochemical') "
            "  OR contains(coalesce(experimental_method, ''), 'DEL') "
            "  OR contains(coalesce(experimental_method, ''), 'Binding_Assay') "
            "  OR contains(coalesce(experimental_method, ''), 'Functional_Assay') THEN 2 "
            "ELSE 1 END"
        )
    return mod_case, met_case, meth_case


def _attach_pair_keys_arrow(
    batch: pa.RecordBatch,
    num_buckets: int,
    prefix_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[bytes], np.ndarray]:
    """Compute canonical `_target_key`, 16-byte BLAKE2b `_pair_digest`, and bucket IDs directly from Arrow columns."""
    n = batch.num_rows
    tseqs = batch.column(batch.schema.get_field_index("target_sequence")).to_pylist()
    tids = batch.column(batch.schema.get_field_index("target_id")).to_pylist()
    fmts = batch.column(batch.schema.get_field_index("binder_representation_format")).to_pylist()
    b1s = batch.column(batch.schema.get_field_index("binder_seq_or_smiles")).to_pylist()
    b2s = batch.column(batch.schema.get_field_index("binder_chain2_seq")).to_pylist()
    ccds = batch.column(batch.schema.get_field_index("ligand_ccd")).to_pylist()

    tkeys: List[str] = []
    pdigests: List[bytes] = []
    bucket_ids = np.empty(n, dtype=np.int32)
    b2b = hashlib.blake2b
    cache = prefix_cache if prefix_cache is not None else {}
    for i in range(n):
        ts = tseqs[i] or ""
        tkey = ts if ts else f"TID:{tids[i] or ''}"
        tkeys.append(tkey)
        st = cache.get(tkey)
        if st is None:
            st = b2b((tkey + "\x1f").encode("utf-8"), digest_size=16)
            cache[tkey] = st
        h = st.copy()
        h.update(f"{fmts[i] or ''}\x1f{b1s[i] or ''}\x1f{b2s[i] or ''}\x1f{ccds[i] or ''}".encode("utf-8"))
        dig = h.digest()
        pdigests.append(dig)
        bucket_ids[i] = int.from_bytes(dig[:2], "little") % num_buckets
    return tkeys, pdigests, bucket_ids


def _dedup_bucket_duckdb(
    source: Union[Path, str, pa.Table, pd.DataFrame],
    lattice: PrecedenceLattice,
    frozen_srcs: Optional[Set[str]] = None,
    frozen_orgs: Optional[Set[str]] = None,
    frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
    con: Optional[Any] = None,
    memory_limit: str = "2GB",
    temp_dir: Optional[Union[str, Path]] = None,
    has_registered_frozen_sets: bool = False,
    allow_lossy_summary_merge: bool = False,
    return_agg_state: bool = False,
) -> pa.Table:
    """
    Vectorized DuckDB 2.0 per-bucket deduplicator with 100% parity to `_dedup_bucket_dataframe`:
      - Singletons (`COUNT(*) = 1`) bypass ranking/log-exp arithmetic untouched.
      - Multi-row groups execute the exact 7-tuple precedence lattice + deterministic `_orig_idx`
        mergesort tie-breaker, AlphaSeq majority-LOD override, weighted same-top-tier log-space
        geometric mean, exact thermodynamic & V2 label recomputation, and ordered `merged_methods_summary`.
      - Enforces exact algebraic soundness: re-aggregating pre-merged summary rows
        (`n_merged_measurements > 1`) inside multi-row groups without top-tier sufficient
        statistics (`_top_tier_nm_cnt`) raises `NonAlgebraicMergeError` unless
        `allow_lossy_summary_merge=True` is explicitly requested.
    Returns an Arrow Table strictly aligned to `PAIR_UNIQUE_ARROW_SCHEMA`
    (or `AGG_STATE_ARROW_SCHEMA` when `return_agg_state=True`).
    """
    import duckdb

    out_schema = AGG_STATE_ARROW_SCHEMA if return_agg_state else PAIR_UNIQUE_ARROW_SCHEMA
    out_cols = list(PAIR_UNIQUE_COLUMNS) + (list(AGG_STATE_COLUMNS) if return_agg_state else [])

    mod_case, met_case, meth_case = _build_lattice_sql_cases(lattice)
    if meth_case is None:
        # Custom non-default Python `method_tier_fn`: fall back cleanly to Pandas reference implementation
        if isinstance(source, (Path, str)):
            df_fb = pq.read_table(str(source)).to_pandas()
        elif isinstance(source, pa.Table):
            df_fb = source.to_pandas()
        else:
            df_fb = source
        out_fb = _dedup_bucket_dataframe(
            df_fb,
            lattice=lattice,
            frozen_srcs=frozen_srcs,
            frozen_orgs=frozen_orgs,
            frozen_winner_rid_hashes=frozen_winner_rid_hashes,
            allow_lossy_summary_merge=allow_lossy_summary_merge,
            return_agg_state=return_agg_state,
        )
        out_fb.drop(columns=["_target_key", "_pair_digest"], inplace=True, errors="ignore")
        for c in ("target_code", "source_code", "origin_lab_code"):
            if c not in out_fb.columns:
                out_fb[c] = ""
        out_fb["n_merged_measurements"] = (
            pd.to_numeric(out_fb["n_merged_measurements"], errors="coerce").fillna(1).astype(np.int32)
        )
        out_fb["merged_methods_summary"] = out_fb["merged_methods_summary"].fillna("").astype(str)
        return pa.Table.from_pandas(out_fb[out_cols], schema=out_schema, preserve_index=False)

    owns_con = con is None
    if owns_con:
        con = duckdb.connect()
        con.execute(f"SET memory_limit={_sql_quote_str(memory_limit)};")
        if temp_dir is not None:
            Path(temp_dir).mkdir(parents=True, exist_ok=True)
            con.execute(f"SET temp_directory={_sql_quote_str(Path(temp_dir).as_posix())};")
            con.execute("SET max_temp_directory_size='80GB';")
        con.execute("SET preserve_insertion_order=true;")

    reg_temp_names: List[str] = []
    try:
        if isinstance(source, (Path, str)):
            bp_pos = Path(source).as_posix()
            src_sql = f"read_parquet({_sql_quote_str(bp_pos)})"
            src_cols = set(pq.read_schema(str(source)).names)
        elif isinstance(source, pa.Table):
            if source.num_rows == 0:
                return pa.Table.from_pylist([], schema=out_schema)
            con.register("_omnibio_bkt_src", source)
            reg_temp_names.append("_omnibio_bkt_src")
            src_sql = "_omnibio_bkt_src"
            src_cols = set(source.column_names)
        else:
            if source.empty:
                return pa.Table.from_pylist([], schema=out_schema)
            con.register("_omnibio_bkt_src", source)
            reg_temp_names.append("_omnibio_bkt_src")
            src_sql = "_omnibio_bkt_src"
            src_cols = set(source.columns)

        has_n_merged = "n_merged_measurements" in src_cols
        has_msum = "merged_methods_summary" in src_cols
        has_tcode = "target_code" in src_cols
        has_scode = "source_code" in src_cols
        has_ocode = "origin_lab_code" in src_cols
        has_agg_state = "_top_tier_nm_cnt" in src_cols

        # Fail-closed guard against non-algebraic summary-only re-aggregation
        if has_n_merged and not has_agg_state and not allow_lossy_summary_merge:
            n_bad_summary = con.execute(
                f"""
                WITH g AS (
                    SELECT _pair_digest FROM {src_sql} GROUP BY _pair_digest HAVING COUNT(*) > 1
                )
                SELECT COUNT(*)
                FROM {src_sql} s
                INNER JOIN g ON s._pair_digest = g._pair_digest
                WHERE CAST(coalesce(s.n_merged_measurements, 1) AS INTEGER) > 1
                """
            ).fetchall()[0][0]
            if int(n_bad_summary or 0) > 0:
                raise NonAlgebraicMergeError(
                    f"Refusing non-algebraic re-aggregation on {int(n_bad_summary)} pre-merged summary row(s) "
                    "(n_merged_measurements > 1) without exact sufficient statistics (_top_tier_nm_cnt) or "
                    "raw lineage hydration (base_unified_parquet). Supply base_unified_parquet / "
                    "base_agg_state_parquet to FreezeBlindOperator.incremental_delta_merge, or set "
                    "allow_lossy_summary_merge=True explicitly."
                )

        use_f_so = bool(frozen_srcs and frozen_orgs)
        use_f_win = bool(frozen_winner_rid_hashes)

        if use_f_so and not has_registered_frozen_sets:
            con.register("_omnibio_f_srcs", pa.table({"_k": pa.array(list(frozen_srcs), type=pa.string())}))
            con.register("_omnibio_f_orgs", pa.table({"_k": pa.array(list(frozen_orgs), type=pa.string())}))
            reg_temp_names.extend(["_omnibio_f_srcs", "_omnibio_f_orgs"])

        matched_win_rids: List[str] = []
        if use_f_win:
            # Only candidate record_ids in multi-row groups can affect winner selection
            cand_rows = con.execute(
                f"""
                WITH g AS (
                    SELECT _pair_digest FROM {src_sql} GROUP BY _pair_digest HAVING COUNT(*) > 1
                )
                SELECT DISTINCT coalesce(s.record_id, '')
                FROM {src_sql} s
                INNER JOIN g ON s._pair_digest = g._pair_digest
                WHERE coalesce(s.original_source_type, '') != 'Unresolved_Secondary'
                """
            ).fetchall()
            b2b = hashlib.blake2b
            win_set = frozen_winner_rid_hashes or set()
            for (rid_val,) in cand_rows:
                rs = str(rid_val or "")
                if b2b(rs.encode("utf-8"), digest_size=12).digest() in win_set:
                    matched_win_rids.append(rs)

        has_matched_wins = len(matched_win_rids) > 0
        if has_matched_wins:
            con.register("_omnibio_f_wins", pa.table({"_rid": pa.array(matched_win_rids, type=pa.string())}))
            reg_temp_names.append("_omnibio_f_wins")

        if has_matched_wins and use_f_so:
            frozen_prim_expr = (
                "CASE "
                "WHEN coalesce(n.original_source_type, '') != 'Unresolved_Secondary' "
                " AND fw._rid IS NOT NULL THEN 2 "
                "WHEN coalesce(n.original_source_type, '') != 'Unresolved_Secondary' "
                " AND fs._k IS NOT NULL AND fo._k IS NOT NULL THEN 1 "
                "ELSE 0 END"
            )
            frozen_joins = (
                "LEFT JOIN _omnibio_f_wins fw ON coalesce(n.record_id, '') = fw._rid "
                "LEFT JOIN _omnibio_f_srcs fs ON coalesce(n.normalized_ref_id, '') = fs._k "
                "LEFT JOIN _omnibio_f_orgs fo ON coalesce(n.experiment_origin_lab_or_company, '') = fo._k"
            )
        elif has_matched_wins:
            frozen_prim_expr = (
                "CASE "
                "WHEN coalesce(n.original_source_type, '') != 'Unresolved_Secondary' "
                " AND fw._rid IS NOT NULL THEN 2 "
                "ELSE 0 END"
            )
            frozen_joins = "LEFT JOIN _omnibio_f_wins fw ON coalesce(n.record_id, '') = fw._rid"
        elif use_f_so:
            frozen_prim_expr = (
                "CASE "
                "WHEN coalesce(n.original_source_type, '') != 'Unresolved_Secondary' "
                " AND fs._k IS NOT NULL AND fo._k IS NOT NULL THEN 1 "
                "ELSE 0 END"
            )
            frozen_joins = (
                "LEFT JOIN _omnibio_f_srcs fs ON coalesce(n.normalized_ref_id, '') = fs._k "
                "LEFT JOIN _omnibio_f_orgs fo ON coalesce(n.experiment_origin_lab_or_company, '') = fo._k"
            )
        else:
            frozen_prim_expr = "0"
            frozen_joins = ""

        prev_n_expr = "CAST(coalesce(n.n_merged_measurements, 1) AS INTEGER)" if has_n_merged else "CAST(1 AS INTEGER)"
        raw_msum_expr = (
            "CASE WHEN coalesce(n.merged_methods_summary, '') != '' THEN n.merged_methods_summary "
            "ELSE coalesce(n.experimental_method, '') END"
            if has_msum
            else "coalesce(n.experimental_method, '')"
        )
        tcode_s = "CAST(coalesce(n.target_code, '') AS VARCHAR)" if has_tcode else "CAST('' AS VARCHAR)"
        scode_s = "CAST(coalesce(n.source_code, '') AS VARCHAR)" if has_scode else "CAST('' AS VARCHAR)"
        ocode_s = "CAST(coalesce(n.origin_lab_code, '') AS VARCHAR)" if has_ocode else "CAST('' AS VARCHAR)"
        tcode_c = "CAST(coalesce(c.target_code, '') AS VARCHAR)" if has_tcode else "CAST('' AS VARCHAR)"
        scode_c = "CAST(coalesce(c.source_code, '') AS VARCHAR)" if has_scode else "CAST('' AS VARCHAR)"
        ocode_c = "CAST(coalesce(c.origin_lab_code, '') AS VARCHAR)" if has_ocode else "CAST('' AS VARCHAR)"

        def _state_col_expr(col: str, fallback_sql: str) -> str:
            if has_agg_state and col in src_cols:
                return f"CAST(coalesce(n.{col}, 0) AS INTEGER)"
            return f"CAST(({fallback_sql}) AS INTEGER)"

        nm_ok_sql = "(n.affinity_value_nM IS NOT NULL AND isfinite(n.affinity_value_nM) AND n.affinity_value_nM > 0.0)"
        dg_ok_sql = "(n.delta_g_kcal_mol IS NOT NULL AND isfinite(n.delta_g_kcal_mol))"
        enr_ok_sql = "(n.enrichment_score IS NOT NULL AND isfinite(n.enrichment_score))"

        w_nm_expr = _state_col_expr("_top_tier_nm_cnt", f"CASE WHEN {nm_ok_sql} THEN GREATEST(1, {prev_n_expr}) ELSE 0 END")
        w_dg_expr = _state_col_expr("_top_tier_dg_cnt", f"CASE WHEN {dg_ok_sql} THEN GREATEST(1, {prev_n_expr}) ELSE 0 END")
        w_enr_expr = _state_col_expr("_top_tier_enr_cnt", f"CASE WHEN {enr_ok_sql} THEN GREATEST(1, {prev_n_expr}) ELSE 0 END")
        w_lbl1_expr = _state_col_expr("_top_tier_lbl1_cnt", "CASE WHEN coalesce(n.binding_label, 0) = 1 THEN 1 ELSE 0 END")
        w_lbl0_expr = _state_col_expr("_top_tier_lbl0_cnt", "CASE WHEN coalesce(n.binding_label, 0) = 0 THEN 1 ELSE 0 END")
        w_ns_expr = _state_col_expr("_top_tier_ns_cnt", "CASE WHEN coalesce(n.is_nonspecific, FALSE) THEN 1 ELSE 0 END")
        w_pcnt_expr = _state_col_expr("_top_tier_peer_cnt", "1")
        w_askd_expr = _state_col_expr(
            "_as_kd_cnt",
            f"CASE WHEN contains(coalesce(n.experimental_method, ''), 'AlphaSeq') AND coalesce(n.affinity_metric_type, '') = 'Kd' AND {nm_ok_sql} THEN {prev_n_expr} ELSE 0 END",
        )
        w_asneg_expr = _state_col_expr(
            "_as_neg_cnt",
            f"CASE WHEN contains(coalesce(n.experimental_method, ''), 'AlphaSeq') AND coalesce(n.affinity_metric_type, '') = 'AlphaSeq_Below_LOD' THEN {prev_n_expr} ELSE 0 END",
        )

        sing_state_select = (
            f""",
                {w_nm_expr} AS _top_tier_nm_cnt,
                {w_dg_expr} AS _top_tier_dg_cnt,
                {w_enr_expr} AS _top_tier_enr_cnt,
                {w_lbl1_expr} AS _top_tier_lbl1_cnt,
                {w_lbl0_expr} AS _top_tier_lbl0_cnt,
                {w_ns_expr} AS _top_tier_ns_cnt,
                {w_pcnt_expr} AS _top_tier_peer_cnt,
                {w_askd_expr} AS _as_kd_cnt,
                {w_asneg_expr} AS _as_neg_cnt"""
            if return_agg_state
            else ""
        )
        multi_state_select = (
            """,
                CAST(coalesce(p._peer_nm_w, 0) AS INTEGER) AS _top_tier_nm_cnt,
                CAST(coalesce(p._peer_dg_w, 0) AS INTEGER) AS _top_tier_dg_cnt,
                CAST(coalesce(p._peer_enr_w, 0) AS INTEGER) AS _top_tier_enr_cnt,
                CAST(coalesce(p._peer_n1, 0) AS INTEGER) AS _top_tier_lbl1_cnt,
                CAST(coalesce(p._peer_n0, 0) AS INTEGER) AS _top_tier_lbl0_cnt,
                CAST(coalesce(p._peer_ns_true, 0) AS INTEGER) AS _top_tier_ns_cnt,
                CAST(coalesce(p._peer_cnt, 0) AS INTEGER) AS _top_tier_peer_cnt,
                CAST(CASE WHEN c._all_alphaseq THEN coalesce(c._n_as_kd, 0) ELSE 0 END AS INTEGER) AS _as_kd_cnt,
                CAST(CASE WHEN c._all_alphaseq THEN coalesce(c._n_as_neg, 0) ELSE 0 END AS INTEGER) AS _as_neg_cnt"""
            if return_agg_state
            else ""
        )

        sql = f"""
        WITH numbered AS MATERIALIZED (
            SELECT
                *,
                ROW_NUMBER() OVER () AS _orig_idx
            FROM {src_sql}
        ),
        grp_counts AS (
            SELECT _pair_digest, COUNT(*) AS _grp_cnt
            FROM numbered
            GROUP BY _pair_digest
        ),
        singletons AS (
            SELECT
                CAST(coalesce(n.record_id, '') AS VARCHAR) AS record_id,
                CAST(coalesce(n.dataset_id, '') AS VARCHAR) AS dataset_id,
                CAST(coalesce(n.modality, '') AS VARCHAR) AS modality,
                CAST(coalesce(n.binder_format, '') AS VARCHAR) AS binder_format,
                CAST(coalesce(n.ligand_or_binder_type, '') AS VARCHAR) AS ligand_or_binder_type,
                CAST(coalesce(n.platform_or_assay, '') AS VARCHAR) AS platform_or_assay,
                CAST(coalesce(n.experimental_method, '') AS VARCHAR) AS experimental_method,
                CAST(coalesce(n.measurement_scope, '') AS VARCHAR) AS measurement_scope,
                CAST(coalesce(n.affinity_metric_type, '') AS VARCHAR) AS affinity_metric_type,
                CAST(n.affinity_value_nM AS DOUBLE) AS affinity_value_nM,
                CAST(n.pAffinity AS DOUBLE) AS pAffinity,
                CAST(n.delta_g_kcal_mol AS DOUBLE) AS delta_g_kcal_mol,
                CAST(n.enrichment_score AS DOUBLE) AS enrichment_score,
                CAST(n.assay_temperature_C AS DOUBLE) AS assay_temperature_C,
                CAST(coalesce(n.assay_conditions_or_replicate, '') AS VARCHAR) AS assay_conditions_or_replicate,
                CAST(coalesce(n.binder_seq_or_smiles, '') AS VARCHAR) AS binder_seq_or_smiles,
                CAST(coalesce(n.binder_chain2_seq, '') AS VARCHAR) AS binder_chain2_seq,
                CAST(coalesce(n.ligand_ccd, '') AS VARCHAR) AS ligand_ccd,
                CAST(coalesce(n.binder_representation_format, '') AS VARCHAR) AS binder_representation_format,
                CAST(coalesce(n.cdr_or_core_motif, '') AS VARCHAR) AS cdr_or_core_motif,
                CAST(coalesce(n.target_id, '') AS VARCHAR) AS target_id,
                CAST(coalesce(n.target_name, '') AS VARCHAR) AS target_name,
                CAST(coalesce(n.target_sequence, '') AS VARCHAR) AS target_sequence,
                CAST(coalesce(n.target_pdb_id, '') AS VARCHAR) AS target_pdb_id,
                CAST(coalesce(n.target_uniprot_id, '') AS VARCHAR) AS target_uniprot_id,
                CAST(coalesce(n.original_source_type, '') AS VARCHAR) AS original_source_type,
                CAST(coalesce(n.original_reference_id, '') AS VARCHAR) AS original_reference_id,
                CAST(coalesce(n.normalized_ref_id, '') AS VARCHAR) AS normalized_ref_id,
                CAST(coalesce(n.experiment_origin_lab_or_company, '') AS VARCHAR) AS experiment_origin_lab_or_company,
                CAST(coalesce(n.original_title_or_patent_title, '') AS VARCHAR) AS original_title_or_patent_title,
                CAST(coalesce(n.open_access_source_url, '') AS VARCHAR) AS open_access_source_url,
                CAST(coalesce(n.source_citation, '') AS VARCHAR) AS source_citation,
                CAST(coalesce(n.source_location, '') AS VARCHAR) AS source_location,
                CAST(coalesce(n.aggregator_source, '') AS VARCHAR) AS aggregator_source,
                CAST(coalesce(n.binding_label, 0) AS INTEGER) AS binding_label,
                CAST(coalesce(n.is_nonspecific, FALSE) AS BOOLEAN) AS is_nonspecific,
                CAST(coalesce(n.split, '') AS VARCHAR) AS split,
                CAST(coalesce(n.seq_or_smiles, '') AS VARCHAR) AS seq_or_smiles,
                CAST(coalesce(n.doi_or_pmid, '') AS VARCHAR) AS doi_or_pmid,
                {tcode_s} AS target_code,
                {scode_s} AS source_code,
                {ocode_s} AS origin_lab_code,
                {prev_n_expr} AS n_merged_measurements,
                CAST({raw_msum_expr} AS VARCHAR) AS merged_methods_summary{sing_state_select}
            FROM numbered n
            INNER JOIN grp_counts g ON n._pair_digest = g._pair_digest
            WHERE g._grp_cnt = 1
        ),
        multi_scored AS (
            SELECT
                n.*,
                CASE WHEN coalesce(n.original_source_type, '') = 'Unresolved_Secondary' THEN 0 ELSE 1 END AS _prov_rank,
                {frozen_prim_expr} AS _frozen_prim,
                {mod_case} AS _mod_rank,
                CASE WHEN (n.affinity_value_nM IS NOT NULL AND isfinite(n.affinity_value_nM) AND n.affinity_value_nM > 0.0)
                       OR (n.delta_g_kcal_mol IS NOT NULL AND isfinite(n.delta_g_kcal_mol))
                     THEN 1 ELSE 0 END AS _quant_valid,
                {met_case} AS _met_rank,
                {meth_case} AS _meth_rank,
                {prev_n_expr} AS _prev_n,
                {raw_msum_expr} AS _raw_msum,
                (n.affinity_value_nM IS NOT NULL AND isfinite(n.affinity_value_nM) AND n.affinity_value_nM > 0.0) AS _nm_ok,
                (n.delta_g_kcal_mol IS NOT NULL AND isfinite(n.delta_g_kcal_mol)) AS _dg_ok,
                (n.enrichment_score IS NOT NULL AND isfinite(n.enrichment_score)) AS _enr_ok,
                {w_nm_expr} AS _w_nm,
                {w_dg_expr} AS _w_dg,
                {w_enr_expr} AS _w_enr,
                {w_lbl1_expr} AS _w_lbl1,
                {w_lbl0_expr} AS _w_lbl0,
                {w_ns_expr} AS _w_ns,
                {w_pcnt_expr} AS _w_pcnt,
                {w_askd_expr} AS _w_askd,
                {w_asneg_expr} AS _w_asneg
            FROM numbered n
            INNER JOIN grp_counts g ON n._pair_digest = g._pair_digest
            {frozen_joins}
            WHERE g._grp_cnt > 1
        ),
        multi_ranked AS (
            SELECT
                *,
                ROW_NUMBER() OVER (
                    PARTITION BY _pair_digest
                    ORDER BY _prov_rank DESC, _frozen_prim DESC, _mod_rank DESC,
                             _quant_valid DESC, _met_rank DESC, _meth_rank DESC,
                             coalesce(record_id, '') ASC, _orig_idx ASC
                ) AS _rn
            FROM multi_scored
        ),
        group_choice_raw AS (
            SELECT
                _pair_digest,
                CAST(SUM(_prev_n) AS INTEGER) AS _total_merged,
                bool_and(contains(coalesce(experimental_method, ''), 'AlphaSeq')) AS _all_alphaseq,
                SUM(_w_asneg) AS _n_as_neg,
                SUM(_w_askd) AS _n_as_kd,
                MIN(CASE WHEN coalesce(affinity_metric_type, '') = 'AlphaSeq_Below_LOD' THEN _rn ELSE NULL END) AS _first_neg_rn,
                list_filter(
                    list_transform(
                        flatten(list_transform(LIST(_raw_msum ORDER BY _rn ASC), lambda s: string_split(s, ';'))),
                        lambda tok: trim(tok)
                    ),
                    lambda tok: tok != '' AND NOT starts_with(tok, '(+')
                ) AS _raw_toks
            FROM multi_ranked
            GROUP BY _pair_digest
        ),
        group_choice_uniq AS (
            SELECT
                _pair_digest,
                _total_merged,
                _all_alphaseq,
                _n_as_kd,
                _n_as_neg,
                CASE WHEN _all_alphaseq AND _n_as_neg > 0 AND _n_as_kd > 0 AND _n_as_neg > _n_as_kd
                     THEN _first_neg_rn ELSE 1 END AS _chosen_rn,
                CASE WHEN len(_raw_toks) = 0 THEN CAST([] AS VARCHAR[])
                     ELSE list_sort(list_distinct(_raw_toks))
                END AS _utoks
            FROM group_choice_raw
        ),
        group_choice AS (
            SELECT
                _pair_digest,
                _total_merged,
                _all_alphaseq,
                _n_as_kd,
                _n_as_neg,
                _chosen_rn,
                CASE WHEN len(_utoks) = 0 THEN ''
                     WHEN len(_utoks) > 6
                     THEN array_to_string(_utoks[1:6], '; ') || ' (+' || CAST(len(_utoks) - 6 AS VARCHAR) || ' more)'
                     ELSE array_to_string(_utoks, '; ')
                END AS _methods_summary
            FROM group_choice_uniq
        ),
        chosen_rows AS (
            SELECT
                r.*,
                gc._total_merged,
                gc._all_alphaseq,
                gc._n_as_kd,
                gc._n_as_neg,
                gc._methods_summary
            FROM multi_ranked r
            INNER JOIN group_choice gc
              ON r._pair_digest = gc._pair_digest AND r._rn = gc._chosen_rn
        ),
        peer_agg AS (
            SELECT
                r._pair_digest,
                CASE WHEN SUM(CASE WHEN r._nm_ok AND r._w_nm > 0 THEN CAST(r._w_nm AS DOUBLE) ELSE 0.0 END) > 0.0
                     THEN EXP(
                         SUM(CASE WHEN r._nm_ok AND r._w_nm > 0 THEN CAST(r._w_nm AS DOUBLE) * LN(r.affinity_value_nM) ELSE 0.0 END)
                         / SUM(CASE WHEN r._nm_ok AND r._w_nm > 0 THEN CAST(r._w_nm AS DOUBLE) ELSE 0.0 END)
                     )
                     ELSE NULL END AS _gmean_nm,
                CASE WHEN SUM(CASE WHEN r._dg_ok AND r._w_dg > 0 THEN CAST(r._w_dg AS DOUBLE) ELSE 0.0 END) > 0.0
                     THEN SUM(CASE WHEN r._dg_ok AND r._w_dg > 0 THEN CAST(r._w_dg AS DOUBLE) * r.delta_g_kcal_mol ELSE 0.0 END)
                          / SUM(CASE WHEN r._dg_ok AND r._w_dg > 0 THEN CAST(r._w_dg AS DOUBLE) ELSE 0.0 END)
                     ELSE NULL END AS _avg_dg,
                CASE WHEN SUM(CASE WHEN r._enr_ok AND r._w_enr > 0 THEN CAST(r._w_enr AS DOUBLE) ELSE 0.0 END) > 0.0
                     THEN SUM(CASE WHEN r._enr_ok AND r._w_enr > 0 THEN CAST(r._w_enr AS DOUBLE) * r.enrichment_score ELSE 0.0 END)
                          / SUM(CASE WHEN r._enr_ok AND r._w_enr > 0 THEN CAST(r._w_enr AS DOUBLE) ELSE 0.0 END)
                     ELSE NULL END AS _avg_enr,
                SUM(CASE WHEN r._nm_ok AND r._w_nm > 0 THEN r._w_nm ELSE 0 END) AS _peer_nm_w,
                SUM(CASE WHEN r._dg_ok AND r._w_dg > 0 THEN r._w_dg ELSE 0 END) AS _peer_dg_w,
                SUM(CASE WHEN r._enr_ok AND r._w_enr > 0 THEN r._w_enr ELSE 0 END) AS _peer_enr_w,
                SUM(r._w_lbl1) AS _peer_n1,
                SUM(r._w_lbl0) AS _peer_n0,
                SUM(r._w_ns) AS _peer_ns_true,
                SUM(r._w_pcnt) AS _peer_cnt
            FROM multi_ranked r
            INNER JOIN chosen_rows c
              ON r._pair_digest = c._pair_digest
             AND r._prov_rank = c._prov_rank
             AND r._mod_rank = c._mod_rank
             AND r._quant_valid = c._quant_valid
             AND r._met_rank = c._met_rank
            GROUP BY r._pair_digest
        ),
        multi_out AS (
            SELECT
                CAST(coalesce(c.record_id, '') AS VARCHAR) AS record_id,
                CAST(coalesce(c.dataset_id, '') AS VARCHAR) AS dataset_id,
                CAST(coalesce(c.modality, '') AS VARCHAR) AS modality,
                CAST(coalesce(c.binder_format, '') AS VARCHAR) AS binder_format,
                CAST(coalesce(c.ligand_or_binder_type, '') AS VARCHAR) AS ligand_or_binder_type,
                CAST(coalesce(c.platform_or_assay, '') AS VARCHAR) AS platform_or_assay,
                CAST(coalesce(c.experimental_method, '') AS VARCHAR) AS experimental_method,
                CAST(coalesce(c.measurement_scope, '') AS VARCHAR) AS measurement_scope,
                CAST(coalesce(c.affinity_metric_type, '') AS VARCHAR) AS affinity_metric_type,
                CAST(
                    CASE WHEN coalesce(c.measurement_scope, '') != 'Folding_Stability' AND p._gmean_nm IS NOT NULL
                         THEN p._gmean_nm
                         ELSE c.affinity_value_nM
                    END AS DOUBLE
                ) AS affinity_value_nM,
                CAST(
                    CASE WHEN coalesce(c.measurement_scope, '') != 'Folding_Stability' AND p._gmean_nm IS NOT NULL
                         THEN 9.0 - LOG10(p._gmean_nm)
                         ELSE c.pAffinity
                    END AS DOUBLE
                ) AS pAffinity,
                CAST(
                    CASE WHEN coalesce(c.measurement_scope, '') = 'Folding_Stability'
                         THEN (CASE WHEN p._avg_dg IS NOT NULL THEN p._avg_dg ELSE c.delta_g_kcal_mol END)
                         WHEN p._gmean_nm IS NOT NULL
                         THEN {R_KCAL} * (CASE WHEN c.assay_temperature_C IS NOT NULL AND isfinite(c.assay_temperature_C)
                                               THEN 273.15 + c.assay_temperature_C ELSE 298.15 END) * LN(p._gmean_nm * 1e-9)
                         WHEN p._avg_dg IS NOT NULL
                         THEN p._avg_dg
                         ELSE c.delta_g_kcal_mol
                    END AS DOUBLE
                ) AS delta_g_kcal_mol,
                CAST(
                    CASE WHEN coalesce(c.measurement_scope, '') = 'Folding_Stability'
                         THEN (CASE WHEN p._avg_dg IS NOT NULL THEN -p._avg_dg ELSE c.enrichment_score END)
                         WHEN p._avg_enr IS NOT NULL
                         THEN p._avg_enr
                         ELSE c.enrichment_score
                    END AS DOUBLE
                ) AS enrichment_score,
                CAST(c.assay_temperature_C AS DOUBLE) AS assay_temperature_C,
                CAST(coalesce(c.assay_conditions_or_replicate, '') AS VARCHAR) AS assay_conditions_or_replicate,
                CAST(coalesce(c.binder_seq_or_smiles, '') AS VARCHAR) AS binder_seq_or_smiles,
                CAST(coalesce(c.binder_chain2_seq, '') AS VARCHAR) AS binder_chain2_seq,
                CAST(coalesce(c.ligand_ccd, '') AS VARCHAR) AS ligand_ccd,
                CAST(coalesce(c.binder_representation_format, '') AS VARCHAR) AS binder_representation_format,
                CAST(coalesce(c.cdr_or_core_motif, '') AS VARCHAR) AS cdr_or_core_motif,
                CAST(coalesce(c.target_id, '') AS VARCHAR) AS target_id,
                CAST(coalesce(c.target_name, '') AS VARCHAR) AS target_name,
                CAST(coalesce(c.target_sequence, '') AS VARCHAR) AS target_sequence,
                CAST(coalesce(c.target_pdb_id, '') AS VARCHAR) AS target_pdb_id,
                CAST(coalesce(c.target_uniprot_id, '') AS VARCHAR) AS target_uniprot_id,
                CAST(coalesce(c.original_source_type, '') AS VARCHAR) AS original_source_type,
                CAST(coalesce(c.original_reference_id, '') AS VARCHAR) AS original_reference_id,
                CAST(coalesce(c.normalized_ref_id, '') AS VARCHAR) AS normalized_ref_id,
                CAST(coalesce(c.experiment_origin_lab_or_company, '') AS VARCHAR) AS experiment_origin_lab_or_company,
                CAST(coalesce(c.original_title_or_patent_title, '') AS VARCHAR) AS original_title_or_patent_title,
                CAST(coalesce(c.open_access_source_url, '') AS VARCHAR) AS open_access_source_url,
                CAST(coalesce(c.source_citation, '') AS VARCHAR) AS source_citation,
                CAST(coalesce(c.source_location, '') AS VARCHAR) AS source_location,
                CAST(coalesce(c.aggregator_source, '') AS VARCHAR) AS aggregator_source,
                CAST(
                    CASE WHEN coalesce(c.measurement_scope, '') = 'Folding_Stability'
                         THEN coalesce(c.binding_label, 0)
                         WHEN p._gmean_nm IS NOT NULL
                         THEN (CASE WHEN coalesce(c.binding_label, 0) != -1
                                    THEN (CASE WHEN p._gmean_nm < {BINDING_THRESHOLD_NM} THEN 1 ELSE 0 END)
                                    ELSE coalesce(c.binding_label, 0) END)
                         WHEN p._avg_dg IS NOT NULL
                         THEN coalesce(c.binding_label, 0)
                         WHEN p._avg_enr IS NOT NULL AND (coalesce(p._peer_n1, 0) + coalesce(p._peer_n0, 0)) > 0
                         THEN (CASE WHEN p._peer_n1 >= p._peer_n0 THEN 1 ELSE 0 END)
                         ELSE coalesce(c.binding_label, 0)
                    END AS INTEGER
                ) AS binding_label,
                CAST(
                    CASE WHEN coalesce(c.measurement_scope, '') = 'Folding_Stability'
                         THEN coalesce(c.is_nonspecific, FALSE)
                         WHEN p._gmean_nm IS NOT NULL
                         THEN (CASE WHEN coalesce(c.binding_label, 0) != -1
                                    THEN (p._gmean_nm >= {BINDING_THRESHOLD_NM})
                                    ELSE coalesce(c.is_nonspecific, FALSE) END)
                         WHEN p._avg_dg IS NOT NULL
                         THEN coalesce(c.is_nonspecific, FALSE)
                         WHEN p._avg_enr IS NOT NULL AND (coalesce(p._peer_n1, 0) + coalesce(p._peer_n0, 0)) > 0
                         THEN (p._peer_ns_true > (p._peer_cnt / 2.0))
                         ELSE coalesce(c.is_nonspecific, FALSE)
                    END AS BOOLEAN
                ) AS is_nonspecific,
                CAST(coalesce(c.split, '') AS VARCHAR) AS split,
                CAST(coalesce(c.seq_or_smiles, '') AS VARCHAR) AS seq_or_smiles,
                CAST(coalesce(c.doi_or_pmid, '') AS VARCHAR) AS doi_or_pmid,
                {tcode_c} AS target_code,
                {scode_c} AS source_code,
                {ocode_c} AS origin_lab_code,
                CAST(c._total_merged AS INTEGER) AS n_merged_measurements,
                CAST(coalesce(c._methods_summary, '') AS VARCHAR) AS merged_methods_summary{multi_state_select}
            FROM chosen_rows c
            LEFT JOIN peer_agg p ON c._pair_digest = p._pair_digest
        )
        SELECT * FROM singletons
        UNION ALL
        SELECT * FROM multi_out
        """

        tbl = con.sql(sql).to_arrow_table()
        if tbl.schema != out_schema:
            tbl = tbl.select(out_cols).cast(out_schema)
        return tbl
    finally:
        for name in reg_temp_names:
            try:
                con.unregister(name)
            except Exception:
                pass
        if owns_con:
            con.close()


class PartitionDedupOperator:
    """
    Operator 4: Out-of-Core B-Bucket External BLAKE2b Hash-Partitioned Deduplicator.

    Configurable `num_buckets`, `batch_size`, `compression` (`zstd`/`snappy`/`gzip`/`none`),
    `bucket_backend` (`"pandas"` default or `"duckdb"` OmniBio-Hybrid vectorized Pass-2 SQL),
    pluggable `PrecedenceLattice`, and optional `CrossFamilyPatentDeduplicator` pre-filter.
    """

    def __init__(
        self,
        num_buckets: int = 16,
        batch_size: int = 250_000,
        compression: str = "zstd",
        lattice: Optional[PrecedenceLattice] = None,
        bucket_backend: str = "pandas",
        duckdb_memory_limit: str = "2GB",
    ) -> None:
        if num_buckets < 1:
            raise ValueError("num_buckets must be >= 1")
        if bucket_backend not in ("pandas", "duckdb"):
            raise ValueError(f"Unsupported bucket_backend '{bucket_backend}'; expected 'pandas' or 'duckdb'")
        self.num_buckets = int(num_buckets)
        self.batch_size = int(batch_size)
        self.compression = compression
        self.lattice = lattice or PrecedenceLattice()
        self.bucket_backend = bucket_backend
        self.duckdb_memory_limit = duckdb_memory_limit

    def dedup_dataframe(
        self,
        df: pd.DataFrame,
        frozen_srcs: Optional[Set[str]] = None,
        frozen_orgs: Optional[Set[str]] = None,
        frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
        cross_family_deduper: Optional[CrossFamilyPatentDeduplicator] = None,
    ) -> Tuple[pd.DataFrame, OperatorMetrics]:
        """In-memory single-pass equivalent of the 7-tuple pair-unique deduplicator."""
        t0 = time.perf_counter()
        work = enforce_unified_dataframe(df)
        rows_in = len(work)
        cross_fam_suppressed = 0
        if cross_family_deduper is not None and not work.empty:
            work, cross_fam_suppressed = cross_family_deduper.filter_incoming_batch(work)

        tkeys, pdigests, _ = _attach_pair_keys(work, max(1, self.num_buckets))
        work["_target_key"] = tkeys
        work["_pair_digest"] = pd.Series(pdigests, index=work.index, dtype=object)

        if self.bucket_backend == "duckdb":
            tbl_in = pa.Table.from_pandas(work, schema=BUCKET_ARROW_SCHEMA, preserve_index=False)
            out_tbl = _dedup_bucket_duckdb(
                tbl_in,
                lattice=self.lattice,
                frozen_srcs=frozen_srcs,
                frozen_orgs=frozen_orgs,
                frozen_winner_rid_hashes=frozen_winner_rid_hashes,
                memory_limit=self.duckdb_memory_limit,
            )
            out = out_tbl.to_pandas()
        else:
            out = _dedup_bucket_dataframe(
                work,
                lattice=self.lattice,
                frozen_srcs=frozen_srcs,
                frozen_orgs=frozen_orgs,
                frozen_winner_rid_hashes=frozen_winner_rid_hashes,
            )
            out.drop(columns=["_target_key", "_pair_digest"], inplace=True, errors="ignore")
            for c in ("target_code", "source_code", "origin_lab_code"):
                if c not in out.columns:
                    out[c] = ""
            out = out[PAIR_UNIQUE_COLUMNS]

        elapsed = time.perf_counter() - t0
        return out, OperatorMetrics(
            operator="PartitionDedupOperator",
            elapsed_sec=elapsed,
            rows_in=rows_in,
            rows_out=len(out),
            peak_rss_mb=get_rss_mb(),
            extra={
                "mode": "in_memory",
                "bucket_backend": self.bucket_backend,
                "num_buckets": self.num_buckets,
                "duplicates_collapsed": rows_in - len(out),
                "cross_family_suppressed": cross_fam_suppressed,
            },
        )

    def run_parquet(
        self,
        src_parquet: Union[str, Path],
        dst_parquet: Union[str, Path],
        work_dir: Optional[Union[str, Path]] = None,
        frozen_srcs: Optional[Set[str]] = None,
        frozen_orgs: Optional[Set[str]] = None,
        frozen_winner_rid_hashes: Optional[Set[bytes]] = None,
        max_rows: Optional[int] = None,
        cleanup_work_dir: bool = True,
        collect_target_info: bool = True,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], OperatorMetrics]:
        """
        Out-of-core two-pass external BLAKE2b hash-partitioned deduplication:
          Pass 1: Stream `src_parquet` -> partition into `B = num_buckets` Parquet files & index targets.
          Pass 2: Load 1 bucket at a time -> 7-tuple mergesort/SQL + log-space geometric mean -> stream-write `dst_parquet`.
        Returns `(target_info, dataset_counts, OperatorMetrics)`.
        """
        t0 = time.perf_counter()
        peak_rss = get_rss_mb()
        dst = Path(dst_parquet)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_suffix(".parquet.tmp")

        owns_work = work_dir is None
        wdir = Path(tempfile.mkdtemp(prefix="omnibio_buckets_")) if owns_work else Path(work_dir)
        buckets_dir = wdir / "buckets"
        if buckets_dir.exists():
            shutil.rmtree(buckets_dir)
        buckets_dir.mkdir(parents=True, exist_ok=True)

        codec = None if self.compression.lower() == "none" else self.compression
        bkt_writer_kwargs: Dict[str, Any] = {"compression": codec}
        if self.bucket_backend == "duckdb" and codec == "zstd":
            bkt_writer_kwargs["compression_level"] = 1
        writers = [
            pq.ParquetWriter(str(buckets_dir / f"bucket_{b:03d}.parquet"), BUCKET_ARROW_SCHEMA, **bkt_writer_kwargs)
            for b in range(self.num_buckets)
        ]

        target_info: Dict[str, Dict[str, Any]] = {}
        dataset_counts: Counter = Counter()
        rows_in = 0
        bucket_sizes = [0] * self.num_buckets

        pf_in = pq.ParquetFile(str(src_parquet))
        if self.bucket_backend == "duckdb":
            # OmniBio-Hybrid Pass 1: Arrow-native streaming into B ZSTD external BLAKE2b Parquet buckets
            b2b_prefix_cache: Dict[str, Any] = {}
            try:
                for batch in pf_in.iter_batches(batch_size=self.batch_size):
                    if max_rows is not None and rows_in + batch.num_rows > max_rows:
                        batch = batch.slice(0, max_rows - rows_in)
                    n = batch.num_rows
                    if n == 0:
                        break
                    rows_in += n

                    ds_vc = pc.value_counts(batch.column(batch.schema.get_field_index("dataset_id")))
                    for entry in ds_vc.to_pylist():
                        dataset_counts[str(entry["values"] or "")] += int(entry["counts"])

                    tkeys, pdigests, bucket_ids = _attach_pair_keys_arrow(batch, self.num_buckets, prefix_cache=b2b_prefix_cache)

                    if collect_target_info:
                        tseqs = batch.column(batch.schema.get_field_index("target_sequence")).to_pylist()
                        tids = batch.column(batch.schema.get_field_index("target_id")).to_pylist()
                        tnames = batch.column(batch.schema.get_field_index("target_name")).to_pylist()
                        tups = batch.column(batch.schema.get_field_index("target_uniprot_id")).to_pylist()
                        tpdbs = batch.column(batch.schema.get_field_index("target_pdb_id")).to_pylist()
                        mods = batch.column(batch.schema.get_field_index("modality")).to_pylist()
                        for i in range(n):
                            tkey = tkeys[i]
                            info = target_info.get(tkey)
                            if info is None:
                                info = {
                                    "raw_rows": 0,
                                    "modalities": set(),
                                    "names": Counter(),
                                    "ids": set(),
                                    "uniprots": set(),
                                    "pdbs": set(),
                                    "tseq": tseqs[i] or "",
                                }
                                target_info[tkey] = info
                            info["raw_rows"] += 1
                            info["modalities"].add(mods[i] or "")
                            if tnames[i]:
                                info["names"][tnames[i]] += 1
                            if tids[i]:
                                info["ids"].add(tids[i])
                            if tups[i]:
                                info["uniprots"].add(tups[i])
                            if tpdbs[i]:
                                info["pdbs"].add(tpdbs[i])

                    tbl_batch = pa.Table.from_batches([batch])
                    if tbl_batch.schema != UNIFIED_ARROW_SCHEMA:
                        tbl_batch = tbl_batch.select(UNIFIED_COLUMNS).cast(UNIFIED_ARROW_SCHEMA)
                    tbl_batch = tbl_batch.append_column("_target_key", pa.array(tkeys, type=pa.string()))
                    tbl_batch = tbl_batch.append_column("_pair_digest", pa.array(pdigests, type=pa.binary(16)))
                    for b in range(self.num_buckets):
                        idx = np.flatnonzero(bucket_ids == b)
                        if len(idx) > 0:
                            bucket_sizes[b] += int(len(idx))
                            writers[b].write_table(tbl_batch.take(idx))

                    del tbl_batch
                    peak_rss = max(peak_rss, get_rss_mb())
                    if max_rows is not None and rows_in >= max_rows:
                        break
            finally:
                for w in writers:
                    w.close()
            del pf_in
            gc.collect()
            t_pass1 = time.perf_counter() - t0

            # OmniBio-Hybrid Pass 2: Per-bucket vectorized DuckDB 2.0 SQL -> Arrow stream output
            import duckdb

            ddb_spill = wdir / "ddb_bucket_spill"
            ddb_spill.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect()
            con.execute("SET threads=6;")
            con.execute(f"SET memory_limit={_sql_quote_str(self.duckdb_memory_limit)};")
            con.execute(f"SET temp_directory={_sql_quote_str(ddb_spill.as_posix())};")
            con.execute("SET max_temp_directory_size='80GB';")
            con.execute("SET preserve_insertion_order=true;")

            has_reg_so = False
            if frozen_srcs and frozen_orgs:
                con.register("_omnibio_f_srcs", pa.table({"_k": pa.array(list(frozen_srcs), type=pa.string())}))
                con.register("_omnibio_f_orgs", pa.table({"_k": pa.array(list(frozen_orgs), type=pa.string())}))
                has_reg_so = True

            rows_out = 0
            out_writer = pq.ParquetWriter(str(tmp_dst), PAIR_UNIQUE_ARROW_SCHEMA, compression=codec)
            try:
                for b in range(self.num_buckets):
                    bp = buckets_dir / f"bucket_{b:03d}.parquet"
                    if bucket_sizes[b] == 0 or not bp.exists():
                        bp.unlink(missing_ok=True)
                        continue
                    out_tbl = _dedup_bucket_duckdb(
                        bp,
                        lattice=self.lattice,
                        frozen_srcs=frozen_srcs,
                        frozen_orgs=frozen_orgs,
                        frozen_winner_rid_hashes=frozen_winner_rid_hashes,
                        con=con,
                        memory_limit=self.duckdb_memory_limit,
                        has_registered_frozen_sets=has_reg_so,
                    )
                    out_writer.write_table(out_tbl)
                    rows_out += out_tbl.num_rows
                    peak_rss = max(peak_rss, get_rss_mb())
                    del out_tbl
                    bp.unlink(missing_ok=True)
                    gc.collect()
            finally:
                out_writer.close()
                con.close()
                shutil.rmtree(ddb_spill, ignore_errors=True)
        else:
            # Default Pandas backend (100% preserved reference implementation)
            try:
                for batch in pf_in.iter_batches(batch_size=self.batch_size):
                    df = batch.to_pandas()
                    if max_rows is not None and rows_in + len(df) > max_rows:
                        df = df.iloc[: max_rows - rows_in].reset_index(drop=True)
                    if df.empty:
                        break
                    n = len(df)
                    rows_in += n

                    for ds_val, cnt in df["dataset_id"].value_counts().items():
                        dataset_counts[str(ds_val)] += int(cnt)

                    tseqs = df["target_sequence"].fillna("").astype(str).tolist()
                    tids = df["target_id"].fillna("").astype(str).tolist()
                    tnames = df["target_name"].fillna("").astype(str).tolist()
                    tups = df["target_uniprot_id"].fillna("").astype(str).tolist()
                    tpdbs = df["target_pdb_id"].fillna("").astype(str).tolist()
                    mods = df["modality"].fillna("").astype(str).tolist()

                    tkeys, pdigests, bucket_ids = _attach_pair_keys(df, self.num_buckets)
                    if collect_target_info:
                        for i in range(n):
                            tkey = tkeys[i]
                            info = target_info.get(tkey)
                            if info is None:
                                info = {
                                    "raw_rows": 0,
                                    "modalities": set(),
                                    "names": Counter(),
                                    "ids": set(),
                                    "uniprots": set(),
                                    "pdbs": set(),
                                    "tseq": tseqs[i],
                                }
                                target_info[tkey] = info
                            info["raw_rows"] += 1
                            info["modalities"].add(mods[i])
                            if tnames[i]:
                                info["names"][tnames[i]] += 1
                            if tids[i]:
                                info["ids"].add(tids[i])
                            if tups[i]:
                                info["uniprots"].add(tups[i])
                            if tpdbs[i]:
                                info["pdbs"].add(tpdbs[i])

                    df["_target_key"] = tkeys
                    df["_pair_digest"] = pd.Series(pdigests, index=df.index, dtype=object)
                    for b in range(self.num_buckets):
                        mask = bucket_ids == b
                        if mask.any():
                            sub = df.loc[mask]
                            bucket_sizes[b] += len(sub)
                            writers[b].write_table(pa.Table.from_pandas(sub, schema=BUCKET_ARROW_SCHEMA, preserve_index=False))

                    peak_rss = max(peak_rss, get_rss_mb())
                    if max_rows is not None and rows_in >= max_rows:
                        break
            finally:
                for w in writers:
                    w.close()
            del pf_in
            gc.collect()
            t_pass1 = time.perf_counter() - t0

            # Pass 2: Dedup each bucket one-by-one in bounded memory (Pandas)
            rows_out = 0
            out_writer = pq.ParquetWriter(str(tmp_dst), PAIR_UNIQUE_ARROW_SCHEMA, compression=codec)
            try:
                for b in range(self.num_buckets):
                    bp = buckets_dir / f"bucket_{b:03d}.parquet"
                    if bucket_sizes[b] == 0 or not bp.exists():
                        bp.unlink(missing_ok=True)
                        continue
                    df_b = pq.read_table(str(bp)).to_pandas()
                    out_df = _dedup_bucket_dataframe(
                        df_b,
                        lattice=self.lattice,
                        frozen_srcs=frozen_srcs,
                        frozen_orgs=frozen_orgs,
                        frozen_winner_rid_hashes=frozen_winner_rid_hashes,
                    )
                    out_df.drop(columns=["_target_key", "_pair_digest"], inplace=True, errors="ignore")
                    for c in ("target_code", "source_code", "origin_lab_code"):
                        if c not in out_df.columns:
                            out_df[c] = ""
                    out_df["n_merged_measurements"] = (
                        pd.to_numeric(out_df["n_merged_measurements"], errors="coerce").fillna(1).astype(np.int32)
                    )
                    out_df["merged_methods_summary"] = out_df["merged_methods_summary"].fillna("").astype(str)
                    out_df = out_df[PAIR_UNIQUE_COLUMNS]
                    out_writer.write_table(pa.Table.from_pandas(out_df, schema=PAIR_UNIQUE_ARROW_SCHEMA, preserve_index=False))
                    rows_out += len(out_df)
                    peak_rss = max(peak_rss, get_rss_mb())
                    del df_b, out_df
                    bp.unlink(missing_ok=True)
                    gc.collect()
            finally:
                out_writer.close()

        os.replace(tmp_dst, dst)
        if cleanup_work_dir:
            if owns_work:
                shutil.rmtree(wdir, ignore_errors=True)
            elif buckets_dir.exists():
                shutil.rmtree(buckets_dir, ignore_errors=True)

        elapsed = time.perf_counter() - t0
        metrics = OperatorMetrics(
            operator="PartitionDedupOperator",
            elapsed_sec=elapsed,
            rows_in=rows_in,
            rows_out=rows_out,
            peak_rss_mb=peak_rss,
            extra={
                "mode": "out_of_core_bucketed_duckdb" if self.bucket_backend == "duckdb" else "out_of_core_bucketed",
                "bucket_backend": self.bucket_backend,
                "num_buckets": self.num_buckets,
                "compression": self.compression,
                "pass1_partition_sec": round(t_pass1, 4),
                "pass2_dedup_sec": round(elapsed - t_pass1, 4),
                "duplicates_collapsed": rows_in - rows_out,
                "unique_targets": len(target_info),
                "bucket_max_rows": max(bucket_sizes) if bucket_sizes else 0,
                "bucket_min_rows": min(bucket_sizes) if bucket_sizes else 0,
            },
        )
        return target_info, dict(dataset_counts), metrics


# ============================================================================
# OPERATOR 5: FreezeBlindOperator
# ============================================================================


class FrozenCodeDriftError(RuntimeError):
    """Raised when verify_zero_frozen_code_drift detects any missing or mutated frozen code."""


@dataclass
class FrozenCodeRegistry:
    """
    Append-only bijective code state across all 4 frozen entity namespaces:
      - TGT_XXXXXX (canonical target sequence or TID)
      - SRC_XXXXXX (normalized reference ID; SRC_000000 unresolved)
      - ORG_XXXXXX (origin lab/company; ORG_000000 unresolved)
      - DS_XXX     (dataset_id)
    Plus 12-byte BLAKE2b hashes of frozen baseline pair-winner `record_id`s.
    """

    tkey_to_code: Dict[str, str] = field(default_factory=dict)
    code_to_tkey: Dict[str, str] = field(default_factory=dict)
    max_tgt_num: int = 0

    src_to_code: Dict[str, str] = field(default_factory=dict)
    code_to_src: Dict[str, str] = field(default_factory=dict)
    max_src_num: int = 0

    org_to_code: Dict[str, str] = field(default_factory=dict)
    code_to_org: Dict[str, str] = field(default_factory=dict)
    max_org_num: int = 0

    ds_to_code: Dict[str, str] = field(default_factory=dict)
    code_to_ds: Dict[str, str] = field(default_factory=dict)
    max_ds_num: int = 0

    winner_rid_hashes: Set[bytes] = field(default_factory=set)

    @classmethod
    def from_directory(
        cls,
        mapping_dir: Union[str, Path],
        policy: BlindingPolicy = DEFAULT_BLINDING_POLICY,
        load_winner_rids: bool = True,
        full_pair_parquet: Optional[Union[str, Path]] = None,
    ) -> "FrozenCodeRegistry":
        d = Path(mapping_dir)
        reg = cls()

        tmap = d / "target_code_to_antigen_mapping.parquet"
        if tmap.exists():
            tdf = pd.read_parquet(tmap)
            for row in tdf.itertuples(index=False):
                tc = str(row.target_code).strip()
                tseq = str(row.target_sequence or "")
                tkey = tseq if tseq else f"TID:{str(getattr(row, 'target_ids', '') or '').strip()}"
                if tc and tkey:
                    reg.tkey_to_code[tkey] = tc
                    reg.code_to_tkey[tc] = tkey
                    reg.max_tgt_num = max(reg.max_tgt_num, policy.target_spec.parse_int(tc))

        smap = d / "source_code_to_provenance_mapping.parquet"
        if smap.exists():
            sdf = pd.read_parquet(smap, columns=["source_code", "normalized_ref_id"])
            for row in sdf.itertuples(index=False):
                sc = str(row.source_code).strip()
                nr = str(row.normalized_ref_id).strip()
                if sc == policy.source_spec.unresolved_code or nr in policy.unresolved_keys:
                    continue
                reg.src_to_code[nr] = sc
                reg.code_to_src[sc] = nr
                reg.max_src_num = max(reg.max_src_num, policy.source_spec.parse_int(sc))

        omap = d / "origin_lab_code_to_name_mapping.parquet"
        if omap.exists():
            odf = pd.read_parquet(omap, columns=["origin_lab_code", "experiment_origin_lab_or_company"])
            for row in odf.itertuples(index=False):
                oc = str(row.origin_lab_code).strip()
                onm = str(row.experiment_origin_lab_or_company).strip()
                if oc == policy.origin_spec.unresolved_code or onm in policy.unresolved_keys:
                    continue
                reg.org_to_code[onm] = oc
                reg.code_to_org[oc] = onm
                reg.max_org_num = max(reg.max_org_num, policy.origin_spec.parse_int(oc))

        dmap = d / "dataset_code_to_id_mapping.csv"
        if dmap.exists():
            ddf = pd.read_csv(dmap, dtype=str).fillna("")
            for row in ddf.itertuples(index=False):
                dc = str(row.dataset_code).strip()
                did = str(row.dataset_id).strip()
                if dc and did:
                    reg.ds_to_code[did] = dc
                    reg.code_to_ds[dc] = did
                    reg.max_ds_num = max(reg.max_ds_num, policy.dataset_spec.parse_int(dc))

        if load_winner_rids:
            fpq = Path(full_pair_parquet) if full_pair_parquet else (d / "omnibio_v2_pair_unique_full.parquet")
            if fpq.exists():
                pf = pq.ParquetFile(str(fpq))
                b2b = hashlib.blake2b
                for batch in pf.iter_batches(batch_size=400_000, columns=["record_id", "original_source_type"]):
                    wdf = batch.to_pandas()
                    prim = wdf.loc[wdf["original_source_type"] != "Unresolved_Secondary", "record_id"].astype(str).tolist()
                    reg.winner_rid_hashes.update(b2b(r.encode("utf-8"), digest_size=12).digest() for r in prim)
        return reg

    def clone(self) -> "FrozenCodeRegistry":
        return FrozenCodeRegistry(
            tkey_to_code=dict(self.tkey_to_code),
            code_to_tkey=dict(self.code_to_tkey),
            max_tgt_num=self.max_tgt_num,
            src_to_code=dict(self.src_to_code),
            code_to_src=dict(self.code_to_src),
            max_src_num=self.max_src_num,
            org_to_code=dict(self.org_to_code),
            code_to_org=dict(self.code_to_org),
            max_org_num=self.max_org_num,
            ds_to_code=dict(self.ds_to_code),
            code_to_ds=dict(self.code_to_ds),
            max_ds_num=self.max_ds_num,
            winner_rid_hashes=set(self.winner_rid_hashes),
        )


def verify_zero_frozen_code_drift(
    frozen: FrozenCodeRegistry,
    map_df: pd.DataFrame,
    src_map_df: pd.DataFrame,
    org_map_df: pd.DataFrame,
    ds_map_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Hard gate: assert 0 missing & 0 mutated frozen codes across TGT_, SRC_, ORG_, DS_
    before atomic promotion. Raises `FrozenCodeDriftError` on any violation.
    """
    errors: List[str] = []
    report: Dict[str, Any] = {}

    live_tgt: Dict[str, str] = {}
    for row in map_df.itertuples(index=False):
        tseq = str(row.target_sequence or "")
        live_tgt[str(row.target_code)] = tseq if tseq else f"TID:{str(row.target_ids or '').strip()}"
    miss_t = [c for c in frozen.code_to_tkey if c not in live_tgt]
    mut_t = [c for c, v in frozen.code_to_tkey.items() if c in live_tgt and live_tgt[c] != v]
    report["target_code"] = {
        "frozen_count": len(frozen.code_to_tkey),
        "live_count": len(map_df),
        "missing": len(miss_t),
        "mutated": len(mut_t),
    }
    if miss_t or mut_t:
        errors.append(f"TGT_ drift: missing={len(miss_t)} ({miss_t[:5]}), mutated={len(mut_t)} ({mut_t[:5]})")

    live_src = dict(zip(src_map_df["source_code"].astype(str), src_map_df["normalized_ref_id"].astype(str)))
    miss_s = [c for c in frozen.code_to_src if c not in live_src]
    mut_s = [c for c, v in frozen.code_to_src.items() if c in live_src and live_src[c] != v]
    report["source_code"] = {
        "frozen_resolved_count": len(frozen.code_to_src),
        "live_total_count": len(src_map_df),
        "missing": len(miss_s),
        "mutated": len(mut_s),
    }
    if miss_s or mut_s:
        errors.append(f"SRC_ drift: missing={len(miss_s)} ({miss_s[:5]}), mutated={len(mut_s)} ({mut_s[:5]})")

    live_org = dict(zip(org_map_df["origin_lab_code"].astype(str), org_map_df["experiment_origin_lab_or_company"].astype(str)))
    miss_o = [c for c in frozen.code_to_org if c not in live_org]
    mut_o = [c for c, v in frozen.code_to_org.items() if c in live_org and live_org[c] != v]
    report["origin_lab_code"] = {
        "frozen_resolved_count": len(frozen.code_to_org),
        "live_total_count": len(org_map_df),
        "missing": len(miss_o),
        "mutated": len(mut_o),
    }
    if miss_o or mut_o:
        errors.append(f"ORG_ drift: missing={len(miss_o)} ({miss_o[:5]}), mutated={len(mut_o)} ({mut_o[:5]})")

    live_ds = dict(zip(ds_map_df["dataset_code"].astype(str), ds_map_df["dataset_id"].astype(str)))
    miss_d = [c for c in frozen.code_to_ds if c not in live_ds]
    mut_d = [c for c, v in frozen.code_to_ds.items() if c in live_ds and live_ds[c] != v]
    report["dataset_code"] = {
        "frozen_count": len(frozen.code_to_ds),
        "live_count": len(ds_map_df),
        "missing": len(miss_d),
        "mutated": len(mut_d),
    }
    if miss_d or mut_d:
        errors.append(f"DS_ drift: missing={len(miss_d)} ({miss_d[:5]}), mutated={len(mut_d)} ({mut_d[:5]})")

    if errors:
        raise FrozenCodeDriftError(f"FROZEN CODE DRIFT GATE FAILED: {errors}")
    return report


def _atomic_promote(staged_src: Path, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    prom = dest_path.parent / f"{dest_path.name}.promoting"
    if prom.exists():
        prom.unlink()
    shutil.move(str(staged_src), str(prom))
    os.replace(prom, dest_path)


class FreezeBlindOperator:
    """
    Operator 5: Append-Only Bijective Frozen-Code Assigner & Zero-Leakage Blinder.

    Supports two benchmarkable execution modes:
      - `full_rebuild`: streams full unified Parquet -> B-bucket dedup -> code assignment ->
        drift gate -> atomic promotion of FULL + BLINDED + 4 mapping tables.
      - `incremental_delta_merge`: streams existing pair-unique FULL parquet, bypasses
        untouched pairs with zero re-aggregation/re-sorting, re-aggregates ONLY colliding
        pairs + new delta pairs under the 7-tuple code-safe lattice, assigns monotonic
        new frozen codes, runs `verify_zero_frozen_code_drift`, and atomically promotes!
    """

    def __init__(
        self,
        policy: BlindingPolicy = DEFAULT_BLINDING_POLICY,
        num_buckets: int = 16,
        batch_size: int = 250_000,
        compression: str = "zstd",
        lattice: Optional[PrecedenceLattice] = None,
        bucket_backend: str = "pandas",
        duckdb_memory_limit: str = "2GB",
    ) -> None:
        if bucket_backend not in ("pandas", "duckdb"):
            raise ValueError(f"Unsupported bucket_backend '{bucket_backend}'; expected 'pandas' or 'duckdb'")
        self.policy = policy
        self.num_buckets = int(num_buckets)
        self.batch_size = int(batch_size)
        self.compression = compression
        self.lattice = lattice or PrecedenceLattice()
        self.bucket_backend = bucket_backend
        self.duckdb_memory_limit = duckdb_memory_limit

    def blind_dataframe(self, df: pd.DataFrame, ds_to_code: Dict[str, str], start_idx: int = 0) -> pd.DataFrame:
        """Apply exact 9-column metadata erasure and opaque code substitution."""
        return self.policy.apply(df, ds_to_code=ds_to_code, start_idx=start_idx)

    def _finalize_codes_and_blind(
        self,
        dedup_full_stage: Path,
        out_dir: Path,
        frozen: FrozenCodeRegistry,
        raw_ds_counts: Dict[str, int],
        stage_dir: Path,
        mode_name: str,
        rows_in: int,
        t_start: float,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Path], Dict[str, Any], OperatorMetrics]:
        """
        Pass 3 shared by both `full_rebuild` and `incremental_delta_merge`:
        index active targets/sources/orgs/datasets -> preserve ALL frozen codes ->
        run `verify_zero_frozen_code_drift` hard gate -> write FULL + BLINDED + mapping
        tables atomically.
        """
        peak_rss = get_rss_mb()
        codec = None if self.compression.lower() == "none" else self.compression
        pf = pq.ParquetFile(str(dedup_full_stage))

        tgt_info: Dict[str, Dict[str, Any]] = {}
        src_counts: Counter = Counter()
        org_counts: Counter = Counter()
        ds_pair_counts: Counter = Counter()
        src_meta: Dict[str, Dict[str, Any]] = {}
        org_types: Dict[str, Set[str]] = defaultdict(set)
        org_refs: Dict[str, Set[str]] = defaultdict(set)
        total_pairs = 0

        scan_cols = [
            "dataset_id",
            "modality",
            "target_id",
            "target_name",
            "target_sequence",
            "target_pdb_id",
            "target_uniprot_id",
            "normalized_ref_id",
            "experiment_origin_lab_or_company",
            "original_source_type",
            "original_reference_id",
            "doi_or_pmid",
            "original_title_or_patent_title",
            "source_citation",
            "open_access_source_url",
            "n_merged_measurements",
        ]
        for batch in pf.iter_batches(batch_size=self.batch_size, columns=scan_cols):
            df = batch.to_pandas()
            total_pairs += len(df)

            for ds_val, cnt in df["dataset_id"].fillna("").astype(str).value_counts().items():
                ds_pair_counts[str(ds_val)] += int(cnt)

            tseqs = df["target_sequence"].fillna("").astype(str).tolist()
            tids = df["target_id"].fillna("").astype(str).tolist()
            tnames = df["target_name"].fillna("").astype(str).tolist()
            tups = df["target_uniprot_id"].fillna("").astype(str).tolist()
            tpdbs = df["target_pdb_id"].fillna("").astype(str).tolist()
            mods = df["modality"].fillna("").astype(str).tolist()
            n_m = pd.to_numeric(df["n_merged_measurements"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)

            for i in range(len(df)):
                tkey = compute_target_key(tseqs[i], tids[i])
                info = tgt_info.get(tkey)
                if info is None:
                    info = {
                        "raw_rows": 0,
                        "unique_pairs": 0,
                        "modalities": set(),
                        "names": Counter(),
                        "ids": set(),
                        "uniprots": set(),
                        "pdbs": set(),
                        "tseq": tseqs[i],
                    }
                    tgt_info[tkey] = info
                info["raw_rows"] += int(n_m[i])
                info["unique_pairs"] += 1
                info["modalities"].add(mods[i])
                if tnames[i]:
                    info["names"][tnames[i]] += 1
                if tids[i]:
                    info["ids"].add(tids[i])
                if tups[i]:
                    info["uniprots"].add(tups[i])
                if tpdbs[i]:
                    info["pdbs"].add(tpdbs[i])

            nref_s = df["normalized_ref_id"].fillna("").astype(str).replace("", "Unresolved_Secondary")
            org_s = df["experiment_origin_lab_or_company"].fillna("").astype(str).replace("", "Unresolved_Secondary")
            for k, cnt in nref_s.value_counts().items():
                src_counts[str(k)] += int(cnt)
            for k, cnt in org_s.value_counts().items():
                org_counts[str(k)] += int(cnt)

            df["nref_key"] = nref_s
            df["org_key"] = org_s
            for row in df.drop_duplicates(subset=["nref_key"], keep="first").itertuples(index=False):
                rk = row.nref_key
                sinfo = src_meta.get(rk)
                if sinfo is None:
                    src_meta[rk] = {
                        "org": row.org_key,
                        "source_type": str(row.original_source_type or ""),
                        "orig_ref": str(row.original_reference_id or ""),
                        "doi_or_pmid": str(row.doi_or_pmid or ""),
                        "title": str(row.original_title_or_patent_title or ""),
                        "citation": str(row.source_citation or ""),
                        "oa_url": str(row.open_access_source_url or ""),
                        "modalities": {str(row.modality or "")},
                    }
                else:
                    if not sinfo["title"] and row.original_title_or_patent_title:
                        sinfo["title"] = str(row.original_title_or_patent_title)
                    if not sinfo["oa_url"] and row.open_access_source_url:
                        sinfo["oa_url"] = str(row.open_access_source_url)
                    if not sinfo["citation"] and row.source_citation:
                        sinfo["citation"] = str(row.source_citation)

            for rk, mod in df[["nref_key", "modality"]].drop_duplicates().itertuples(index=False):
                if rk in src_meta:
                    src_meta[rk]["modalities"].add(str(mod or ""))
            for ok, stype in df[["org_key", "original_source_type"]].drop_duplicates().itertuples(index=False):
                if stype:
                    org_types[ok].add(str(stype))
            for ok, rk in df[["org_key", "nref_key"]].drop_duplicates().itertuples(index=False):
                org_refs[ok].add(rk)
            peak_rss = max(peak_rss, get_rss_mb())

        # Assign append-only frozen codes (TGT_, DS_, SRC_, ORG_)
        tkey_to_code: Dict[str, str] = {}
        next_tgt = frozen.max_tgt_num + 1
        new_tkeys: List[Tuple[str, Dict[str, Any]]] = []
        for tkey, info in tgt_info.items():
            if tkey in frozen.tkey_to_code:
                tkey_to_code[tkey] = frozen.tkey_to_code[tkey]
            else:
                new_tkeys.append((tkey, info))
        new_tkeys.sort(key=lambda kv: (-kv[1]["raw_rows"], kv[0]))
        for tkey, _ in new_tkeys:
            tkey_to_code[tkey] = self.policy.target_spec.format_code(next_tgt)
            next_tgt += 1

        all_ds_keys = sorted(set(raw_ds_counts.keys()) | set(ds_pair_counts.keys()) | set(frozen.ds_to_code.keys()))
        ds_to_code: Dict[str, str] = {}
        next_ds = frozen.max_ds_num + 1
        for ds in all_ds_keys:
            if ds in frozen.ds_to_code:
                ds_to_code[ds] = frozen.ds_to_code[ds]
            else:
                ds_to_code[ds] = self.policy.dataset_spec.format_code(next_ds)
                next_ds += 1

        unres_set = set(self.policy.unresolved_keys)
        org_to_code: Dict[str, str] = {}
        next_org = frozen.max_org_num + 1
        new_orgs: List[str] = []
        for k in org_counts:
            if k in unres_set:
                org_to_code[k] = self.policy.origin_spec.unresolved_code or "ORG_000000"
            elif k in frozen.org_to_code:
                org_to_code[k] = frozen.org_to_code[k]
            else:
                new_orgs.append(k)
        new_orgs.sort(key=lambda k: (-org_counts[k], k))
        for k in new_orgs:
            org_to_code[k] = self.policy.origin_spec.format_code(next_org)
            next_org += 1

        src_to_code: Dict[str, str] = {}
        next_src = frozen.max_src_num + 1
        new_srcs: List[str] = []
        for k in src_counts:
            if k in unres_set:
                src_to_code[k] = self.policy.source_spec.unresolved_code or "SRC_000000"
            elif k in frozen.src_to_code:
                src_to_code[k] = frozen.src_to_code[k]
            else:
                new_srcs.append(k)
        new_srcs.sort(key=lambda k: (-src_counts[k], k))
        for k in new_srcs:
            src_to_code[k] = self.policy.source_spec.format_code(next_src)
            next_src += 1

        # Build mapping tables
        map_rows = []
        for tkey, info in tgt_info.items():
            tcode = tkey_to_code[tkey]
            primary_name = choose_primary_target_name(info["names"], info["ids"], info["uniprots"], tkey)
            all_names_sorted = [nm for nm, _ in info["names"].most_common(12)]
            tseq = info["tseq"]
            map_rows.append({
                "target_code": tcode,
                "primary_target_name": primary_name,
                "all_target_names": " | ".join(all_names_sorted),
                "target_ids": " | ".join(sorted(info["ids"])[:12]),
                "target_uniprot_ids": " | ".join(sorted(info["uniprots"])[:12]),
                "target_pdb_ids": " | ".join(sorted(info["pdbs"])[:12]),
                "modalities": " | ".join(sorted(info["modalities"])),
                "target_key_type": "Sequence" if tseq else "NonSequence_ID",
                "target_sequence_len": int(len(tseq)),
                "target_sequence": tseq,
                "v2_raw_rows": int(info["raw_rows"]),
                "unique_pairs_count": int(info["unique_pairs"]),
            })
        map_df = pd.DataFrame(map_rows).sort_values("target_code").reset_index(drop=True)

        ds_map_df = pd.DataFrame([
            {
                "dataset_code": ds_to_code[ds],
                "dataset_id": ds,
                "v2_raw_rows": int(raw_ds_counts.get(ds, ds_pair_counts.get(ds, 0))),
            }
            for ds in sorted(all_ds_keys, key=lambda k: self.policy.dataset_spec.parse_int(ds_to_code[k]))
        ])

        resolved_srcs = sorted(
            [k for k in src_counts if k not in unres_set],
            key=lambda k: self.policy.source_spec.parse_int(src_to_code[k]),
        )
        ordered_srcs = resolved_srcs + [k for k in sorted(src_counts) if k in unres_set]
        src_map_df = pd.DataFrame([
            {
                "source_code": src_to_code[rk],
                "normalized_ref_id": rk,
                "original_reference_id": src_meta[rk]["orig_ref"],
                "doi_or_pmid": src_meta[rk]["doi_or_pmid"],
                "origin_lab_code": org_to_code.get(src_meta[rk]["org"], self.policy.origin_spec.unresolved_code or "ORG_000000"),
                "experiment_origin_lab_or_company": src_meta[rk]["org"],
                "original_source_type": src_meta[rk]["source_type"],
                "original_title_or_patent_title": src_meta[rk]["title"],
                "source_citation": src_meta[rk]["citation"],
                "open_access_source_url": src_meta[rk]["oa_url"],
                "modalities": " | ".join(sorted(m for m in src_meta[rk]["modalities"] if m)),
                "unique_pairs_count": int(src_counts[rk]),
            }
            for rk in ordered_srcs
        ])

        resolved_orgs = sorted(
            [k for k in org_counts if k not in unres_set],
            key=lambda k: self.policy.origin_spec.parse_int(org_to_code[k]),
        )
        ordered_orgs = resolved_orgs + [k for k in sorted(org_counts) if k in unres_set]
        org_map_df = pd.DataFrame([
            {
                "origin_lab_code": org_to_code[ok],
                "experiment_origin_lab_or_company": ok,
                "original_source_types": " | ".join(sorted(org_types.get(ok, set()))),
                "n_unique_sources": int(len(org_refs.get(ok, set()))),
                "unique_pairs_count": int(org_counts[ok]),
            }
            for ok in ordered_orgs
        ])

        # HARD GATE: Verify zero frozen-code drift BEFORE writing final outputs!
        drift_report = verify_zero_frozen_code_drift(frozen, map_df, src_map_df, org_map_df, ds_map_df)

        # Stage final FULL + BLINDED parquets and mapping files
        staged_full = stage_dir / "omnibio_v2_pair_unique_full.parquet"
        staged_blind = stage_dir / "omnibio_v2_pair_unique_antigen_blinded.parquet"
        full_writer = pq.ParquetWriter(str(staged_full), PAIR_UNIQUE_ARROW_SCHEMA, compression=codec)
        blind_writer = pq.ParquetWriter(str(staged_blind), PAIR_UNIQUE_ARROW_SCHEMA, compression=codec)
        written = 0
        try:
            for batch in pf.iter_batches(batch_size=self.batch_size):
                out_df = batch.to_pandas()
                tkeys = [
                    compute_target_key(ts, ti)
                    for ts, ti in zip(
                        out_df["target_sequence"].fillna("").astype(str).tolist(),
                        out_df["target_id"].fillna("").astype(str).tolist(),
                    )
                ]
                nref_s = out_df["normalized_ref_id"].fillna("").astype(str).replace("", "Unresolved_Secondary")
                org_s = out_df["experiment_origin_lab_or_company"].fillna("").astype(str).replace("", "Unresolved_Secondary")
                out_df["target_code"] = [tkey_to_code[tk] for tk in tkeys]
                out_df["source_code"] = nref_s.map(src_to_code).fillna(self.policy.source_spec.unresolved_code or "SRC_000000")
                out_df["origin_lab_code"] = org_s.map(org_to_code).fillna(self.policy.origin_spec.unresolved_code or "ORG_000000")
                out_df = out_df[PAIR_UNIQUE_COLUMNS]
                full_writer.write_table(pa.Table.from_pandas(out_df, schema=PAIR_UNIQUE_ARROW_SCHEMA, preserve_index=False))

                blind_df = self.blind_dataframe(out_df, ds_to_code=ds_to_code, start_idx=written)[PAIR_UNIQUE_COLUMNS]
                blind_writer.write_table(pa.Table.from_pandas(blind_df, schema=PAIR_UNIQUE_ARROW_SCHEMA, preserve_index=False))
                written += len(out_df)
                peak_rss = max(peak_rss, get_rss_mb())
        finally:
            full_writer.close()
            blind_writer.close()
        del pf
        gc.collect()

        staged_tmap_pq = stage_dir / "target_code_to_antigen_mapping.parquet"
        staged_smap_pq = stage_dir / "source_code_to_provenance_mapping.parquet"
        staged_omap_pq = stage_dir / "origin_lab_code_to_name_mapping.parquet"
        staged_dmap_csv = stage_dir / "dataset_code_to_id_mapping.csv"

        map_df.to_parquet(staged_tmap_pq, index=False, compression=codec)
        src_map_df.to_parquet(staged_smap_pq, index=False, compression=codec)
        org_map_df.to_parquet(staged_omap_pq, index=False, compression=codec)
        ds_map_df.to_csv(staged_dmap_csv, index=False, encoding="utf-8-sig")

        out_dir.mkdir(parents=True, exist_ok=True)
        outputs: Dict[str, Path] = {
            "pair_unique_full": out_dir / "omnibio_v2_pair_unique_full.parquet",
            "pair_unique_blinded": out_dir / "omnibio_v2_pair_unique_antigen_blinded.parquet",
            "target_mapping": out_dir / "target_code_to_antigen_mapping.parquet",
            "source_mapping": out_dir / "source_code_to_provenance_mapping.parquet",
            "origin_mapping": out_dir / "origin_lab_code_to_name_mapping.parquet",
            "dataset_mapping": out_dir / "dataset_code_to_id_mapping.csv",
        }
        _atomic_promote(staged_full, outputs["pair_unique_full"])
        _atomic_promote(staged_blind, outputs["pair_unique_blinded"])
        _atomic_promote(staged_tmap_pq, outputs["target_mapping"])
        _atomic_promote(staged_smap_pq, outputs["source_mapping"])
        _atomic_promote(staged_omap_pq, outputs["origin_mapping"])
        _atomic_promote(staged_dmap_csv, outputs["dataset_mapping"])

        elapsed = time.perf_counter() - t_start
        extra = {
            "mode": mode_name,
            "unique_targets": len(map_df),
            "unique_sources": len(src_map_df),
            "unique_origins": len(org_map_df),
            "unique_datasets": len(ds_map_df),
            "new_targets": len(new_tkeys),
            "new_sources": len(new_srcs),
            "new_origins": len(new_orgs),
            "drift_report": drift_report,
        }
        if extra_meta:
            extra.update(extra_meta)

        return outputs, drift_report, OperatorMetrics(
            operator="FreezeBlindOperator",
            elapsed_sec=elapsed,
            rows_in=rows_in,
            rows_out=written,
            peak_rss_mb=peak_rss,
            extra=extra,
        )

    def _finalize_codes_and_blind_duckdb(
        self,
        con: Any,
        source_view: str,
        out_dir: Path,
        frozen: FrozenCodeRegistry,
        raw_ds_counts: Dict[str, int],
        stage_dir: Path,
        mode_name: str,
        rows_in: int,
        t_start: float,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Path], Dict[str, Any], OperatorMetrics]:
        """
        DuckDB-accelerated Pass 3 for `OmniBio-Hybrid` (`bucket_backend="duckdb"`):
          1. Vectorized SQL aggregation of target/source/origin/dataset metadata over `source_view`.
          2. Exact append-only frozen-code assignment + `verify_zero_frozen_code_drift` hard gate.
          3. Bounded-memory streaming DuckDB COPY of FULL + BLINDED Parquet (exact 44-col schema)
             and atomic promotion of all 6 release artifacts.
        """
        peak_rss = get_rss_mb()
        codec = None if self.compression.lower() == "none" else self.compression
        ddb_comp = _duckdb_compression_sql(self.compression)

        # 1. Vectorized target, source, origin, and dataset metadata aggregation
        tkey_expr = (
            "CASE WHEN coalesce(target_sequence, '') != '' "
            "THEN target_sequence ELSE 'TID:' || coalesce(target_id, '') END"
        )
        nref_expr = (
            "CASE WHEN coalesce(normalized_ref_id, '') = '' "
            "THEN 'Unresolved_Secondary' ELSE normalized_ref_id END"
        )
        org_expr = (
            "CASE WHEN coalesce(experiment_origin_lab_or_company, '') = '' "
            "THEN 'Unresolved_Secondary' ELSE experiment_origin_lab_or_company END"
        )

        tgt_rows = con.execute(
            f"""
            SELECT
                {tkey_expr} AS _tkey,
                CAST(SUM(coalesce(n_merged_measurements, 1)) AS BIGINT) AS raw_rows,
                CAST(COUNT(*) AS BIGINT) AS unique_pairs,
                ANY_VALUE(coalesce(target_sequence, '')) AS tseq,
                LIST(DISTINCT coalesce(modality, '')) AS modalities,
                LIST(DISTINCT target_id) FILTER (WHERE coalesce(target_id, '') != '') AS ids,
                LIST(DISTINCT target_uniprot_id) FILTER (WHERE coalesce(target_uniprot_id, '') != '') AS uniprots,
                LIST(DISTINCT target_pdb_id) FILTER (WHERE coalesce(target_pdb_id, '') != '') AS pdbs
            FROM {source_view}
            GROUP BY 1
            """
        ).fetchall()

        tname_rows = con.execute(
            f"""
            SELECT
                {tkey_expr} AS _tkey,
                target_name AS tname,
                CAST(COUNT(*) AS BIGINT) AS cnt
            FROM {source_view}
            WHERE coalesce(target_name, '') != ''
            GROUP BY 1, 2
            """
        ).fetchall()

        tgt_info: Dict[str, Dict[str, Any]] = {}
        total_pairs = 0
        for tk, r_rows, u_pairs, tseq, mods, ids, ups, pdbs in tgt_rows:
            total_pairs += int(u_pairs)
            tgt_info[str(tk)] = {
                "raw_rows": int(r_rows),
                "unique_pairs": int(u_pairs),
                "modalities": set(mods or []),
                "names": Counter(),
                "ids": set(ids or []),
                "uniprots": set(ups or []),
                "pdbs": set(pdbs or []),
                "tseq": str(tseq or ""),
            }
        for tk, tnm, cnt in tname_rows:
            info = tgt_info.get(str(tk))
            if info is not None:
                info["names"][str(tnm)] += int(cnt)
        del tgt_rows, tname_rows

        src_rows = con.execute(
            f"""
            SELECT
                {nref_expr} AS _nref,
                CAST(COUNT(*) AS BIGINT) AS cnt,
                FIRST({org_expr}) AS org,
                FIRST(coalesce(original_source_type, '')) AS stype,
                FIRST(coalesce(original_reference_id, '')) AS orig_ref,
                FIRST(coalesce(doi_or_pmid, '')) AS doi_or_pmid,
                coalesce(FIRST(original_title_or_patent_title) FILTER (WHERE coalesce(original_title_or_patent_title, '') != ''), '') AS title,
                coalesce(FIRST(source_citation) FILTER (WHERE coalesce(source_citation, '') != ''), '') AS citation,
                coalesce(FIRST(open_access_source_url) FILTER (WHERE coalesce(open_access_source_url, '') != ''), '') AS oa_url,
                LIST(DISTINCT modality) FILTER (WHERE coalesce(modality, '') != '') AS mods
            FROM {source_view}
            GROUP BY 1
            """
        ).fetchall()
        src_counts: Counter = Counter()
        src_meta: Dict[str, Dict[str, Any]] = {}
        for rk, cnt, org, stype, orig_ref, doi, title, cit, oa, mods in src_rows:
            rks = str(rk)
            src_counts[rks] = int(cnt)
            src_meta[rks] = {
                "org": str(org or "Unresolved_Secondary"),
                "source_type": str(stype or ""),
                "orig_ref": str(orig_ref or ""),
                "doi_or_pmid": str(doi or ""),
                "title": str(title or ""),
                "citation": str(cit or ""),
                "oa_url": str(oa or ""),
                "modalities": set(mods or []),
            }
        del src_rows

        org_rows = con.execute(
            f"""
            SELECT
                {org_expr} AS _org,
                CAST(COUNT(*) AS BIGINT) AS cnt,
                LIST(DISTINCT original_source_type) FILTER (WHERE coalesce(original_source_type, '') != '') AS stypes,
                CAST(COUNT(DISTINCT {nref_expr}) AS BIGINT) AS n_refs
            FROM {source_view}
            GROUP BY 1
            """
        ).fetchall()
        org_counts: Counter = Counter()
        org_types: Dict[str, Set[str]] = {}
        org_nrefs: Dict[str, int] = {}
        for ok, cnt, stypes, n_refs in org_rows:
            oks = str(ok)
            org_counts[oks] = int(cnt)
            org_types[oks] = set(stypes or [])
            org_nrefs[oks] = int(n_refs)
        del org_rows

        ds_rows = con.execute(
            f"SELECT coalesce(dataset_id, '') AS ds, CAST(COUNT(*) AS BIGINT) AS cnt FROM {source_view} GROUP BY 1"
        ).fetchall()
        ds_pair_counts: Counter = Counter({str(ds): int(cnt) for ds, cnt in ds_rows})
        peak_rss = max(peak_rss, get_rss_mb())

        # 2. Assign strictly append-only frozen codes (TGT_, DS_, SRC_, ORG_)
        tkey_to_code: Dict[str, str] = {}
        next_tgt = frozen.max_tgt_num + 1
        new_tkeys: List[Tuple[str, Dict[str, Any]]] = []
        for tkey, info in tgt_info.items():
            if tkey in frozen.tkey_to_code:
                tkey_to_code[tkey] = frozen.tkey_to_code[tkey]
            else:
                new_tkeys.append((tkey, info))
        new_tkeys.sort(key=lambda kv: (-kv[1]["raw_rows"], kv[0]))
        for tkey, _ in new_tkeys:
            tkey_to_code[tkey] = self.policy.target_spec.format_code(next_tgt)
            next_tgt += 1

        all_ds_keys = sorted(set(raw_ds_counts.keys()) | set(ds_pair_counts.keys()) | set(frozen.ds_to_code.keys()))
        ds_to_code: Dict[str, str] = {}
        next_ds = frozen.max_ds_num + 1
        for ds in all_ds_keys:
            if ds in frozen.ds_to_code:
                ds_to_code[ds] = frozen.ds_to_code[ds]
            else:
                ds_to_code[ds] = self.policy.dataset_spec.format_code(next_ds)
                next_ds += 1

        unres_set = set(self.policy.unresolved_keys)
        org_to_code: Dict[str, str] = {}
        next_org = frozen.max_org_num + 1
        new_orgs: List[str] = []
        for k in org_counts:
            if k in unres_set:
                org_to_code[k] = self.policy.origin_spec.unresolved_code or "ORG_000000"
            elif k in frozen.org_to_code:
                org_to_code[k] = frozen.org_to_code[k]
            else:
                new_orgs.append(k)
        new_orgs.sort(key=lambda k: (-org_counts[k], k))
        for k in new_orgs:
            org_to_code[k] = self.policy.origin_spec.format_code(next_org)
            next_org += 1

        src_to_code: Dict[str, str] = {}
        next_src = frozen.max_src_num + 1
        new_srcs: List[str] = []
        for k in src_counts:
            if k in unres_set:
                src_to_code[k] = self.policy.source_spec.unresolved_code or "SRC_000000"
            elif k in frozen.src_to_code:
                src_to_code[k] = frozen.src_to_code[k]
            else:
                new_srcs.append(k)
        new_srcs.sort(key=lambda k: (-src_counts[k], k))
        for k in new_srcs:
            src_to_code[k] = self.policy.source_spec.format_code(next_src)
            next_src += 1

        # Build the 4 mapping DataFrames
        map_rows = []
        for tkey, info in tgt_info.items():
            tcode = tkey_to_code[tkey]
            primary_name = choose_primary_target_name(info["names"], info["ids"], info["uniprots"], tkey)
            all_names_sorted = [nm for nm, _ in info["names"].most_common(12)]
            tseq = info["tseq"]
            map_rows.append({
                "target_code": tcode,
                "primary_target_name": primary_name,
                "all_target_names": " | ".join(all_names_sorted),
                "target_ids": " | ".join(sorted(info["ids"])[:12]),
                "target_uniprot_ids": " | ".join(sorted(info["uniprots"])[:12]),
                "target_pdb_ids": " | ".join(sorted(info["pdbs"])[:12]),
                "modalities": " | ".join(sorted(info["modalities"])),
                "target_key_type": "Sequence" if tseq else "NonSequence_ID",
                "target_sequence_len": int(len(tseq)),
                "target_sequence": tseq,
                "v2_raw_rows": int(info["raw_rows"]),
                "unique_pairs_count": int(info["unique_pairs"]),
            })
        map_df = pd.DataFrame(map_rows).sort_values("target_code").reset_index(drop=True)

        ds_map_df = pd.DataFrame([
            {
                "dataset_code": ds_to_code[ds],
                "dataset_id": ds,
                "v2_raw_rows": int(raw_ds_counts.get(ds, ds_pair_counts.get(ds, 0))),
            }
            for ds in sorted(all_ds_keys, key=lambda k: self.policy.dataset_spec.parse_int(ds_to_code[k]))
        ])

        resolved_srcs = sorted(
            [k for k in src_counts if k not in unres_set],
            key=lambda k: self.policy.source_spec.parse_int(src_to_code[k]),
        )
        ordered_srcs = resolved_srcs + [k for k in sorted(src_counts) if k in unres_set]
        src_map_df = pd.DataFrame([
            {
                "source_code": src_to_code[rk],
                "normalized_ref_id": rk,
                "original_reference_id": src_meta[rk]["orig_ref"],
                "doi_or_pmid": src_meta[rk]["doi_or_pmid"],
                "origin_lab_code": org_to_code.get(src_meta[rk]["org"], self.policy.origin_spec.unresolved_code or "ORG_000000"),
                "experiment_origin_lab_or_company": src_meta[rk]["org"],
                "original_source_type": src_meta[rk]["source_type"],
                "original_title_or_patent_title": src_meta[rk]["title"],
                "source_citation": src_meta[rk]["citation"],
                "open_access_source_url": src_meta[rk]["oa_url"],
                "modalities": " | ".join(sorted(m for m in src_meta[rk]["modalities"] if m)),
                "unique_pairs_count": int(src_counts[rk]),
            }
            for rk in ordered_srcs
        ])

        resolved_orgs = sorted(
            [k for k in org_counts if k not in unres_set],
            key=lambda k: self.policy.origin_spec.parse_int(org_to_code[k]),
        )
        ordered_orgs = resolved_orgs + [k for k in sorted(org_counts) if k in unres_set]
        org_map_df = pd.DataFrame([
            {
                "origin_lab_code": org_to_code[ok],
                "experiment_origin_lab_or_company": ok,
                "original_source_types": " | ".join(sorted(org_types.get(ok, set()))),
                "n_unique_sources": int(org_nrefs.get(ok, 0)),
                "unique_pairs_count": int(org_counts[ok]),
            }
            for ok in ordered_orgs
        ])

        # HARD GATE: Verify zero frozen-code drift BEFORE writing final outputs!
        drift_report = verify_zero_frozen_code_drift(frozen, map_df, src_map_df, org_map_df, ds_map_df)

        # 3. Register compact lookup tables (~12 MB total) and stream-write FULL + BLINDED in DuckDB
        tkey_list = list(tkey_to_code.keys())
        tkey_md5s = [hashlib.md5(k.encode("utf-8")).hexdigest() for k in tkey_list]
        tcode_vals = [tkey_to_code[k] for k in tkey_list]
        use_tkey_md5 = len(set(tkey_md5s)) == len(tkey_list)
        if use_tkey_md5:
            t_lut = pa.table({
                "_tk_key": pa.array(tkey_md5s, type=pa.string()),
                "_tcode": pa.array(tcode_vals, type=pa.string()),
            })
            tjoin_lhs = f"md5({tkey_expr})"
        else:
            t_lut = pa.table({
                "_tk_key": pa.array(tkey_list, type=pa.string()),
                "_tcode": pa.array(tcode_vals, type=pa.string()),
            })
            tjoin_lhs = tkey_expr

        s_lut = pa.table({
            "_sk": pa.array(list(src_to_code.keys()), type=pa.string()),
            "_scode": pa.array(list(src_to_code.values()), type=pa.string()),
        })
        o_lut = pa.table({
            "_ok": pa.array(list(org_to_code.keys()), type=pa.string()),
            "_ocode": pa.array(list(org_to_code.values()), type=pa.string()),
        })
        d_lut = pa.table({
            "_dk": pa.array(list(ds_to_code.keys()), type=pa.string()),
            "_dcode": pa.array(list(ds_to_code.values()), type=pa.string()),
        })

        con.register("_omnibio_tlut", t_lut)
        con.register("_omnibio_slut", s_lut)
        con.register("_omnibio_olut", o_lut)
        con.register("_omnibio_dlut", d_lut)

        staged_full = stage_dir / "omnibio_v2_pair_unique_full.parquet"
        staged_blind = stage_dir / "omnibio_v2_pair_unique_antigen_blinded.parquet"
        unres_src = _sql_quote_str(self.policy.source_spec.unresolved_code or "SRC_000000")
        unres_org = _sql_quote_str(self.policy.origin_spec.unresolved_code or "ORG_000000")
        unres_ds = _sql_quote_str(self.policy.dataset_spec.unresolved_code or "DS_000")
        rec_fmt = _sql_quote_str(f"{self.policy.record_spec.prefix}%0{self.policy.record_spec.width}d")
        motif_re = _sql_quote_str(f"(?i){self.policy.motif_scrub_regex}")
        cleared_set = set(self.policy.cleared_columns)

        try:
            copy_rg_size = min(int(self.batch_size), 100_000)
            con.execute(
                f"""
                COPY (
                    SELECT
                        CAST(coalesce(s.record_id, '') AS VARCHAR) AS record_id,
                        CAST(coalesce(s.dataset_id, '') AS VARCHAR) AS dataset_id,
                        CAST(coalesce(s.modality, '') AS VARCHAR) AS modality,
                        CAST(coalesce(s.binder_format, '') AS VARCHAR) AS binder_format,
                        CAST(coalesce(s.ligand_or_binder_type, '') AS VARCHAR) AS ligand_or_binder_type,
                        CAST(coalesce(s.platform_or_assay, '') AS VARCHAR) AS platform_or_assay,
                        CAST(coalesce(s.experimental_method, '') AS VARCHAR) AS experimental_method,
                        CAST(coalesce(s.measurement_scope, '') AS VARCHAR) AS measurement_scope,
                        CAST(coalesce(s.affinity_metric_type, '') AS VARCHAR) AS affinity_metric_type,
                        CAST(s.affinity_value_nM AS DOUBLE) AS affinity_value_nM,
                        CAST(s.pAffinity AS DOUBLE) AS pAffinity,
                        CAST(s.delta_g_kcal_mol AS DOUBLE) AS delta_g_kcal_mol,
                        CAST(s.enrichment_score AS DOUBLE) AS enrichment_score,
                        CAST(s.assay_temperature_C AS DOUBLE) AS assay_temperature_C,
                        CAST(coalesce(s.assay_conditions_or_replicate, '') AS VARCHAR) AS assay_conditions_or_replicate,
                        CAST(coalesce(s.binder_seq_or_smiles, '') AS VARCHAR) AS binder_seq_or_smiles,
                        CAST(coalesce(s.binder_chain2_seq, '') AS VARCHAR) AS binder_chain2_seq,
                        CAST(coalesce(s.ligand_ccd, '') AS VARCHAR) AS ligand_ccd,
                        CAST(coalesce(s.binder_representation_format, '') AS VARCHAR) AS binder_representation_format,
                        CAST(coalesce(s.cdr_or_core_motif, '') AS VARCHAR) AS cdr_or_core_motif,
                        CAST(coalesce(s.target_id, '') AS VARCHAR) AS target_id,
                        CAST(coalesce(s.target_name, '') AS VARCHAR) AS target_name,
                        CAST(coalesce(s.target_sequence, '') AS VARCHAR) AS target_sequence,
                        CAST(coalesce(s.target_pdb_id, '') AS VARCHAR) AS target_pdb_id,
                        CAST(coalesce(s.target_uniprot_id, '') AS VARCHAR) AS target_uniprot_id,
                        CAST(coalesce(s.original_source_type, '') AS VARCHAR) AS original_source_type,
                        CAST(coalesce(s.original_reference_id, '') AS VARCHAR) AS original_reference_id,
                        CAST(coalesce(s.normalized_ref_id, '') AS VARCHAR) AS normalized_ref_id,
                        CAST(coalesce(s.experiment_origin_lab_or_company, '') AS VARCHAR) AS experiment_origin_lab_or_company,
                        CAST(coalesce(s.original_title_or_patent_title, '') AS VARCHAR) AS original_title_or_patent_title,
                        CAST(coalesce(s.open_access_source_url, '') AS VARCHAR) AS open_access_source_url,
                        CAST(coalesce(s.source_citation, '') AS VARCHAR) AS source_citation,
                        CAST(coalesce(s.source_location, '') AS VARCHAR) AS source_location,
                        CAST(coalesce(s.aggregator_source, '') AS VARCHAR) AS aggregator_source,
                        CAST(coalesce(s.binding_label, 0) AS INTEGER) AS binding_label,
                        CAST(coalesce(s.is_nonspecific, FALSE) AS BOOLEAN) AS is_nonspecific,
                        CAST(coalesce(s.split, '') AS VARCHAR) AS split,
                        CAST(coalesce(s.seq_or_smiles, '') AS VARCHAR) AS seq_or_smiles,
                        CAST(coalesce(s.doi_or_pmid, '') AS VARCHAR) AS doi_or_pmid,
                        CAST(tm._tcode AS VARCHAR) AS target_code,
                        CAST(coalesce(sm._scode, {unres_src}) AS VARCHAR) AS source_code,
                        CAST(coalesce(om._ocode, {unres_org}) AS VARCHAR) AS origin_lab_code,
                        CAST(coalesce(s.n_merged_measurements, 1) AS INTEGER) AS n_merged_measurements,
                        CAST(coalesce(s.merged_methods_summary, '') AS VARCHAR) AS merged_methods_summary
                    FROM {source_view} s
                    LEFT JOIN _omnibio_tlut tm ON {tjoin_lhs.replace('target_sequence', 's.target_sequence').replace('target_id', 's.target_id')} = tm._tk_key
                    LEFT JOIN _omnibio_slut sm ON (CASE WHEN coalesce(s.normalized_ref_id, '') = '' THEN 'Unresolved_Secondary' ELSE s.normalized_ref_id END) = sm._sk
                    LEFT JOIN _omnibio_olut om ON (CASE WHEN coalesce(s.experiment_origin_lab_or_company, '') = '' THEN 'Unresolved_Secondary' ELSE s.experiment_origin_lab_or_company END) = om._ok
                ) TO {_sql_quote_str(staged_full.as_posix())}
                (FORMAT PARQUET, COMPRESSION {ddb_comp}, ROW_GROUP_SIZE {copy_rg_size})
                """
            )
            peak_rss = max(peak_rss, get_rss_mb())

            # Stream-project BLINDED directly from staged_full using O(1)-memory `file_row_number`
            blind_exprs: List[str] = []
            for col in PAIR_UNIQUE_COLUMNS:
                if col == "record_id":
                    blind_exprs.append(f"CAST(printf({rec_fmt}, CAST(f.file_row_number AS BIGINT)) AS VARCHAR) AS record_id")
                elif col == "dataset_id":
                    blind_exprs.append(f"CAST(coalesce(dm._dcode, {unres_ds}) AS VARCHAR) AS dataset_id")
                elif col in ("target_id", "target_name"):
                    blind_exprs.append(f"CAST(f.target_code AS VARCHAR) AS {col}")
                elif col in ("normalized_ref_id", "original_reference_id", "doi_or_pmid"):
                    blind_exprs.append(f"CAST(f.source_code AS VARCHAR) AS {col}")
                elif col == "experiment_origin_lab_or_company":
                    blind_exprs.append(f"CAST(f.origin_lab_code AS VARCHAR) AS {col}")
                elif col in cleared_set:
                    blind_exprs.append(f"CAST('' AS VARCHAR) AS {col}")
                elif col == "cdr_or_core_motif":
                    blind_exprs.append(
                        f"CAST(CASE WHEN regexp_matches(coalesce(f.cdr_or_core_motif, ''), {motif_re}) "
                        f"THEN '' ELSE coalesce(f.cdr_or_core_motif, '') END AS VARCHAR) AS cdr_or_core_motif"
                    )
                else:
                    blind_exprs.append(f"f.{col}")

            con.execute(
                f"""
                COPY (
                    SELECT {", ".join(blind_exprs)}
                    FROM read_parquet({_sql_quote_str(staged_full.as_posix())}, file_row_number=true) f
                    LEFT JOIN _omnibio_dlut dm ON f.dataset_id = dm._dk
                ) TO {_sql_quote_str(staged_blind.as_posix())}
                (FORMAT PARQUET, COMPRESSION {ddb_comp}, ROW_GROUP_SIZE {copy_rg_size})
                """
            )
            peak_rss = max(peak_rss, get_rss_mb())
        finally:
            for nm in ("_omnibio_tlut", "_omnibio_slut", "_omnibio_olut", "_omnibio_dlut"):
                try:
                    con.unregister(nm)
                except Exception:
                    pass

        written = int(pq.ParquetFile(str(staged_full)).metadata.num_rows)

        staged_tmap_pq = stage_dir / "target_code_to_antigen_mapping.parquet"
        staged_smap_pq = stage_dir / "source_code_to_provenance_mapping.parquet"
        staged_omap_pq = stage_dir / "origin_lab_code_to_name_mapping.parquet"
        staged_dmap_csv = stage_dir / "dataset_code_to_id_mapping.csv"

        map_df.to_parquet(staged_tmap_pq, index=False, compression=codec)
        src_map_df.to_parquet(staged_smap_pq, index=False, compression=codec)
        org_map_df.to_parquet(staged_omap_pq, index=False, compression=codec)
        ds_map_df.to_csv(staged_dmap_csv, index=False, encoding="utf-8-sig")

        out_dir.mkdir(parents=True, exist_ok=True)
        outputs: Dict[str, Path] = {
            "pair_unique_full": out_dir / "omnibio_v2_pair_unique_full.parquet",
            "pair_unique_blinded": out_dir / "omnibio_v2_pair_unique_antigen_blinded.parquet",
            "target_mapping": out_dir / "target_code_to_antigen_mapping.parquet",
            "source_mapping": out_dir / "source_code_to_provenance_mapping.parquet",
            "origin_mapping": out_dir / "origin_lab_code_to_name_mapping.parquet",
            "dataset_mapping": out_dir / "dataset_code_to_id_mapping.csv",
        }
        _atomic_promote(staged_full, outputs["pair_unique_full"])
        _atomic_promote(staged_blind, outputs["pair_unique_blinded"])
        _atomic_promote(staged_tmap_pq, outputs["target_mapping"])
        _atomic_promote(staged_smap_pq, outputs["source_mapping"])
        _atomic_promote(staged_omap_pq, outputs["origin_mapping"])
        _atomic_promote(staged_dmap_csv, outputs["dataset_mapping"])

        elapsed = time.perf_counter() - t_start
        extra = {
            "mode": mode_name,
            "bucket_backend": self.bucket_backend,
            "unique_targets": len(map_df),
            "unique_sources": len(src_map_df),
            "unique_origins": len(org_map_df),
            "unique_datasets": len(ds_map_df),
            "new_targets": len(new_tkeys),
            "new_sources": len(new_srcs),
            "new_origins": len(new_orgs),
            "drift_report": drift_report,
        }
        if extra_meta:
            extra.update(extra_meta)

        return outputs, drift_report, OperatorMetrics(
            operator="FreezeBlindOperator",
            elapsed_sec=elapsed,
            rows_in=rows_in,
            rows_out=written,
            peak_rss_mb=peak_rss,
            extra=extra,
        )

    def full_rebuild(
        self,
        unified_parquet: Union[str, Path],
        out_dir: Union[str, Path],
        frozen_registry: Optional[FrozenCodeRegistry] = None,
        work_dir: Optional[Union[str, Path]] = None,
        max_rows: Optional[int] = None,
    ) -> Tuple[Dict[str, Path], Dict[str, Any], OperatorMetrics]:
        """Full out-of-core rebuild: unified Parquet -> B-bucket dedup -> freeze/blind -> atomic promote."""
        t0 = time.perf_counter()
        frozen = frozen_registry.clone() if frozen_registry is not None else FrozenCodeRegistry()
        owns_work = work_dir is None
        wdir = Path(tempfile.mkdtemp(prefix="omnibio_full_")) if owns_work else Path(work_dir)
        stage_dir = wdir / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)

        try:
            dedup_op = PartitionDedupOperator(
                num_buckets=self.num_buckets,
                batch_size=self.batch_size,
                compression=self.compression,
                lattice=self.lattice,
                bucket_backend=self.bucket_backend,
                duckdb_memory_limit=self.duckdb_memory_limit,
            )
            dedup_stage_pq = stage_dir / "dedup_unencoded.parquet"
            _tinfo, ds_counts, dedup_metrics = dedup_op.run_parquet(
                src_parquet=unified_parquet,
                dst_parquet=dedup_stage_pq,
                work_dir=wdir / "dedup_work",
                frozen_srcs=set(frozen.src_to_code.keys()),
                frozen_orgs=set(frozen.org_to_code.keys()),
                frozen_winner_rid_hashes=frozen.winner_rid_hashes,
                max_rows=max_rows,
                cleanup_work_dir=True,
                collect_target_info=False,
            )
            if self.bucket_backend == "duckdb":
                import duckdb

                ddb_spill = stage_dir / "ddb_pass3_spill"
                ddb_spill.mkdir(parents=True, exist_ok=True)
                con = duckdb.connect()
                try:
                    con.execute("SET threads=4;")
                    con.execute(f"SET memory_limit={_sql_quote_str(self.duckdb_memory_limit)};")
                    con.execute(f"SET temp_directory={_sql_quote_str(ddb_spill.as_posix())};")
                    con.execute("SET max_temp_directory_size='80GB';")
                    con.execute("SET preserve_insertion_order=false;")
                    con.execute(
                        f"CREATE OR REPLACE TEMP VIEW _omnibio_dedup_src AS "
                        f"SELECT * FROM read_parquet({_sql_quote_str(dedup_stage_pq.as_posix())})"
                    )
                    outputs, drift_report, metrics = self._finalize_codes_and_blind_duckdb(
                        con=con,
                        source_view="_omnibio_dedup_src",
                        out_dir=Path(out_dir),
                        frozen=frozen,
                        raw_ds_counts=ds_counts,
                        stage_dir=stage_dir,
                        mode_name="full_rebuild",
                        rows_in=dedup_metrics.rows_in,
                        t_start=t0,
                        extra_meta={"dedup_metrics": dedup_metrics.to_dict()},
                    )
                finally:
                    con.close()
                    shutil.rmtree(ddb_spill, ignore_errors=True)
            else:
                outputs, drift_report, metrics = self._finalize_codes_and_blind(
                    dedup_full_stage=dedup_stage_pq,
                    out_dir=Path(out_dir),
                    frozen=frozen,
                    raw_ds_counts=ds_counts,
                    stage_dir=stage_dir,
                    mode_name="full_rebuild",
                    rows_in=dedup_metrics.rows_in,
                    t_start=t0,
                    extra_meta={"dedup_metrics": dedup_metrics.to_dict()},
                )
            return outputs, drift_report, metrics
        finally:
            if owns_work:
                shutil.rmtree(wdir, ignore_errors=True)

    def _hydrate_colliding_multi_keys(
        self,
        col_df: pd.DataFrame,
        base_unified_parquet: Optional[Union[str, Path]],
        base_exclude_datasets: Optional[Sequence[str]],
        base_agg_state_parquet: Optional[Union[str, Path]],
        allow_lossy_summary_merge: bool,
        con: Optional[Any] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Resolve non-algebraic top-tier priority aggregation on colliding base rows:
          - Singleton base rows (`n_merged_measurements <= 1`) are already raw measurements.
          - Multi-row summary base rows (`n_merged_measurements > 1`) MUST be either:
              (1) Exact lineage-hydrated from `base_unified_parquet` (selective semi-join pushdown), OR
              (2) Enriched with exact sufficient statistics from `base_agg_state_parquet`, OR
              (3) Explicitly permitted via `allow_lossy_summary_merge=True`;
            otherwise fail closed by raising `NonAlgebraicMergeError`.
        """
        if col_df.empty:
            return col_df, {
                "hydration_mode": "no_collisions",
                "colliding_multi_keys": 0,
                "hydrated_raw_base_rows": 0,
                "hydration_elapsed_sec": 0.0,
            }

        prev_n = pd.to_numeric(col_df["n_merged_measurements"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
        multi_mask = prev_n > 1
        n_multi = int(multi_mask.sum())
        if n_multi == 0:
            return col_df, {
                "hydration_mode": "exact_singleton_only",
                "colliding_multi_keys": 0,
                "hydrated_raw_base_rows": 0,
                "hydration_elapsed_sec": 0.0,
            }

        if base_unified_parquet is not None:
            import duckdb

            t_h0 = time.perf_counter()
            col_single = col_df.loc[~multi_mask].reset_index(drop=True)
            col_multi = col_df.loc[multi_mask].reset_index(drop=True)

            m_tkeys = col_multi["_target_key"].astype(str).tolist()
            m_fmts = col_multi["binder_representation_format"].fillna("").astype(str).tolist()
            m_b1s = col_multi["binder_seq_or_smiles"].fillna("").astype(str).tolist()
            m_b2s = col_multi["binder_chain2_seq"].fillna("").astype(str).tolist()
            m_ccds = col_multi["ligand_ccd"].fillna("").astype(str).tolist()
            m_md5s = [
                hashlib.md5(f"{tk}\x1f{fm}\x1f{b1}\x1f{b2}\x1f{cc}".encode("utf-8")).hexdigest()
                for tk, fm, b1, b2, cc in zip(m_tkeys, m_fmts, m_b1s, m_b2s, m_ccds)
            ]
            hkeys_tbl = pa.table({
                "_pmd5": pa.array(m_md5s, type=pa.string()),
                "_tkey": pa.array(m_tkeys, type=pa.string()),
                "_fmt": pa.array(m_fmts, type=pa.string()),
                "_b1": pa.array(m_b1s, type=pa.string()),
                "_b2": pa.array(m_b2s, type=pa.string()),
                "_ccd": pa.array(m_ccds, type=pa.string()),
            })
            owns_hcon = con is None
            hcon = duckdb.connect() if owns_hcon else con
            try:
                if owns_hcon:
                    hcon.execute("SET threads=4;")
                    hcon.execute(f"SET memory_limit={_sql_quote_str(self.duckdb_memory_limit)};")
                hcon.register("_omnibio_hydrate_keys", hkeys_tbl)
                u_pos = Path(base_unified_parquet).as_posix()
                u_tkey_sql = (
                    "CASE WHEN coalesce(u.target_sequence, '') != '' "
                    "THEN u.target_sequence ELSE 'TID:' || coalesce(u.target_id, '') END"
                )
                u_pmd5_sql = (
                    f"md5(concat_ws(chr(31), {u_tkey_sql}, "
                    "coalesce(u.binder_representation_format, ''), "
                    "coalesce(u.binder_seq_or_smiles, ''), "
                    "coalesce(u.binder_chain2_seq, ''), "
                    "coalesce(u.ligand_ccd, '')))"
                )
                excl_clause = ""
                if base_exclude_datasets:
                    excl_in = ", ".join(_sql_quote_str(str(x)) for x in base_exclude_datasets)
                    excl_clause = f" AND coalesce(u.dataset_id, '') NOT IN ({excl_in})"
                u_cols = ", ".join(f"u.{c}" for c in UNIFIED_COLUMNS)
                hyd_df = hcon.sql(
                    f"""
                    SELECT {u_cols}
                    FROM read_parquet({_sql_quote_str(u_pos)}) u
                    INNER JOIN _omnibio_hydrate_keys hk
                      ON {u_pmd5_sql} = hk._pmd5
                     AND {u_tkey_sql} = hk._tkey
                     AND coalesce(u.binder_representation_format, '') = hk._fmt
                     AND coalesce(u.binder_seq_or_smiles, '') = hk._b1
                     AND coalesce(u.binder_chain2_seq, '') = hk._b2
                     AND coalesce(u.ligand_ccd, '') = hk._ccd
                    WHERE 1=1 {excl_clause}
                    """
                ).df()
                hcon.unregister("_omnibio_hydrate_keys")
            finally:
                if owns_hcon:
                    hcon.close()

            hyd_df = enforce_unified_dataframe(hyd_df)
            h_tkeys, h_digs, _ = _attach_pair_keys(hyd_df, 1)
            hyd_df["_target_key"] = h_tkeys
            hyd_df["_pair_digest"] = pd.Series(h_digs, index=hyd_df.index, dtype=object)
            hyd_df["target_code"] = ""
            hyd_df["source_code"] = ""
            hyd_df["origin_lab_code"] = ""
            hyd_df["n_merged_measurements"] = np.int32(1)
            hyd_df["merged_methods_summary"] = hyd_df["experimental_method"].fillna("").astype(str)

            # Verify every colliding multi-key hydrated at least 1 raw row
            expected_digs = set(col_multi["_pair_digest"].tolist())
            found_digs = set(h_digs)
            missing_digs = expected_digs - found_digs
            if missing_digs:
                raise NonAlgebraicMergeError(
                    f"Exact lineage hydration could not locate raw base rows in {base_unified_parquet} "
                    f"for {len(missing_digs)} colliding multi-row key(s)."
                )

            out_df = (
                pd.concat([col_single, hyd_df], ignore_index=True)
                if not col_single.empty
                else hyd_df
            )
            t_hyd = time.perf_counter() - t_h0
            return out_df, {
                "hydration_mode": "exact_lineage_hydration",
                "colliding_multi_keys": n_multi,
                "hydrated_raw_base_rows": int(len(hyd_df)),
                "hydration_elapsed_sec": round(t_hyd, 4),
            }

        if base_agg_state_parquet is not None:
            t_h0 = time.perf_counter()
            st_df = pq.read_table(str(base_agg_state_parquet)).to_pandas()
            merged = col_df.merge(
                st_df[["_pair_digest"] + list(AGG_STATE_COLUMNS)],
                on="_pair_digest",
                how="left",
            )
            missing_st = multi_mask & merged["_top_tier_nm_cnt"].isna().to_numpy()
            if bool(missing_st.any()):
                raise NonAlgebraicMergeError(
                    f"base_agg_state_parquet is missing sufficient statistics for {int(missing_st.sum())} colliding multi-row key(s)."
                )
            # Fill singleton rows cleanly with raw 1/0 counts
            s_nm = pd.to_numeric(merged["affinity_value_nM"], errors="coerce").to_numpy(dtype=np.float64)
            s_dg = pd.to_numeric(merged["delta_g_kcal_mol"], errors="coerce").to_numpy(dtype=np.float64)
            s_enr = pd.to_numeric(merged["enrichment_score"], errors="coerce").to_numpy(dtype=np.float64)
            s_lbl = pd.to_numeric(merged["binding_label"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
            s_ns = merged["is_nonspecific"].fillna(False).to_numpy(dtype=bool)
            s_met = merged["affinity_metric_type"].fillna("").astype(str)
            s_is_as = merged["experimental_method"].fillna("").astype(str).str.contains("AlphaSeq", na=False).to_numpy()
            s_nm_ok = np.isfinite(s_nm) & (s_nm > 0.0)
            s_defaults = {
                "_top_tier_nm_cnt": s_nm_ok.astype(np.int32),
                "_top_tier_dg_cnt": np.isfinite(s_dg).astype(np.int32),
                "_top_tier_enr_cnt": np.isfinite(s_enr).astype(np.int32),
                "_top_tier_lbl1_cnt": (s_lbl == 1).astype(np.int32),
                "_top_tier_lbl0_cnt": (s_lbl == 0).astype(np.int32),
                "_top_tier_ns_cnt": s_ns.astype(np.int32),
                "_top_tier_peer_cnt": np.ones(len(merged), dtype=np.int32),
                "_as_kd_cnt": (s_is_as & (s_met == "Kd").to_numpy() & s_nm_ok).astype(np.int32),
                "_as_neg_cnt": (s_is_as & (s_met == "AlphaSeq_Below_LOD").to_numpy()).astype(np.int32),
            }
            for c_st, d_arr in s_defaults.items():
                merged[c_st] = merged[c_st].fillna(pd.Series(d_arr, index=merged.index)).astype(np.int32)
            return merged, {
                "hydration_mode": "sufficient_stats_sidecar",
                "colliding_multi_keys": n_multi,
                "hydrated_raw_base_rows": 0,
                "hydration_elapsed_sec": round(time.perf_counter() - t_h0, 4),
            }

        if not allow_lossy_summary_merge:
            raise NonAlgebraicMergeError(
                f"Found {n_multi} colliding multi-row base summary key(s) (n_merged_measurements > 1) "
                "without exact lineage hydration (base_unified_parquet) or sufficient-statistics sidecar "
                "(base_agg_state_parquet). Supply base_unified_parquet for exact numerical equivalence, "
                "or pass allow_lossy_summary_merge=True explicitly."
            )

        return col_df, {
            "hydration_mode": "approximate_summary_opt_in",
            "colliding_multi_keys": n_multi,
            "hydrated_raw_base_rows": 0,
            "hydration_elapsed_sec": 0.0,
        }

    def incremental_delta_merge(
        self,
        base_pair_full_parquet: Union[str, Path],
        delta_unified_parquet: Union[str, Path],
        out_dir: Union[str, Path],
        frozen_registry: FrozenCodeRegistry,
        work_dir: Optional[Union[str, Path]] = None,
        base_unified_parquet: Optional[Union[str, Path]] = None,
        base_exclude_datasets: Optional[Sequence[str]] = None,
        base_agg_state_parquet: Optional[Union[str, Path]] = None,
        allow_lossy_summary_merge: bool = False,
    ) -> Tuple[Dict[str, Path], Dict[str, Any], OperatorMetrics]:
        """
        Exact incremental delta merge (e.g., V2->V3 +15.8K or V3->V4 +32.2K):
          1. Prepare incoming `delta_unified_parquet` & collect `delta_digests`.
          2. Stream `base_pair_full_parquet`: pass untouched pairs straight through with
             ZERO re-sorting/re-aggregation; collect ONLY pairs colliding with `delta_digests`.
          3. Resolve non-algebraic mixed-tier priority aggregation on colliding multi-row keys
             (`n_merged_measurements > 1`) via exact lineage-backed conflict hydration from
             `base_unified_parquet` (or exact sufficient-statistics sidecar `base_agg_state_parquet`);
             otherwise fail closed with `NonAlgebraicMergeError`.
          4. Re-aggregate ONLY colliding keys + net-new delta rows under the code-safe 7-tuple lattice.
          5. Assign strictly append-only new frozen codes, verify 0 drift, and atomically promote!
        """
        t0 = time.perf_counter()
        frozen = frozen_registry.clone()
        owns_work = work_dir is None
        wdir = Path(tempfile.mkdtemp(prefix="omnibio_inc_")) if owns_work else Path(work_dir)
        stage_dir = wdir / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        codec = None if self.compression.lower() == "none" else self.compression

        try:
            # 1. Load & prepare delta rows (typically 10K-100K vs 14.14M base)
            delta_df = pq.read_table(str(delta_unified_parquet)).to_pandas()
            delta_df = enforce_unified_dataframe(delta_df)
            delta_rows_in = len(delta_df)
            delta_ds_counts = Counter(delta_df["dataset_id"].fillna("").astype(str).tolist())

            d_tkeys, d_digests, _ = _attach_pair_keys(delta_df, 1)
            delta_df["_target_key"] = d_tkeys
            delta_df["_pair_digest"] = pd.Series(d_digests, index=delta_df.index, dtype=object)
            delta_df["target_code"] = ""
            delta_df["source_code"] = ""
            delta_df["origin_lab_code"] = ""
            delta_df["n_merged_measurements"] = np.int32(1)
            delta_df["merged_methods_summary"] = delta_df["experimental_method"].fillna("").astype(str)

            if self.bucket_backend == "duckdb":
                import duckdb

                ddb_spill = stage_dir / "ddb_inc_spill"
                ddb_spill.mkdir(parents=True, exist_ok=True)
                con = duckdb.connect()
                try:
                    con.execute("SET threads=4;")
                    con.execute(f"SET memory_limit={_sql_quote_str(self.duckdb_memory_limit)};")
                    con.execute(f"SET temp_directory={_sql_quote_str(ddb_spill.as_posix())};")
                    con.execute("SET max_temp_directory_size='80GB';")
                    con.execute("SET preserve_insertion_order=false;")

                    base_pos = Path(base_pair_full_parquet).as_posix()
                    base_stats = con.execute(
                        f"""
                        SELECT coalesce(dataset_id, '') AS ds,
                               CAST(COUNT(*) AS BIGINT) AS n_pairs,
                               CAST(SUM(coalesce(n_merged_measurements, 1)) AS BIGINT) AS n_raw
                        FROM read_parquet({_sql_quote_str(base_pos)})
                        GROUP BY 1
                        """
                    ).fetchall()
                    raw_ds_counts: Counter = Counter(delta_ds_counts)
                    base_rows_in = 0
                    for ds_val, n_pairs, n_raw in base_stats:
                        base_rows_in += int(n_pairs)
                        raw_ds_counts[str(ds_val)] += int(n_raw)

                    # Build deduplicated delta pair key lookup table (typically ~10K-30K keys)
                    d_fmts = delta_df["binder_representation_format"].fillna("").astype(str).tolist()
                    d_b1s = delta_df["binder_seq_or_smiles"].fillna("").astype(str).tolist()
                    d_b2s = delta_df["binder_chain2_seq"].fillna("").astype(str).tolist()
                    d_ccds = delta_df["ligand_ccd"].fillna("").astype(str).tolist()
                    uniq_dkeys: Dict[Tuple[str, str, str, str, str], str] = {}
                    for tk, fm, b1, b2, cc in zip(d_tkeys, d_fmts, d_b1s, d_b2s, d_ccds):
                        tup = (tk, fm, b1, b2, cc)
                        if tup not in uniq_dkeys:
                            uniq_dkeys[tup] = hashlib.md5(f"{tk}\x1f{fm}\x1f{b1}\x1f{b2}\x1f{cc}".encode("utf-8")).hexdigest()

                    dk_tuples = list(uniq_dkeys.keys())
                    delta_keys_tbl = pa.table({
                        "_pmd5": pa.array([uniq_dkeys[t] for t in dk_tuples], type=pa.string()),
                        "_tkey": pa.array([t[0] for t in dk_tuples], type=pa.string()),
                        "_fmt": pa.array([t[1] for t in dk_tuples], type=pa.string()),
                        "_b1": pa.array([t[2] for t in dk_tuples], type=pa.string()),
                        "_b2": pa.array([t[3] for t in dk_tuples], type=pa.string()),
                        "_ccd": pa.array([t[4] for t in dk_tuples], type=pa.string()),
                    })
                    con.register("_omnibio_delta_keys", delta_keys_tbl)

                    b_tkey_sql = (
                        "CASE WHEN coalesce(b.target_sequence, '') != '' "
                        "THEN b.target_sequence ELSE 'TID:' || coalesce(b.target_id, '') END"
                    )
                    b_pmd5_sql = (
                        f"md5(concat_ws(chr(31), {b_tkey_sql}, "
                        "coalesce(b.binder_representation_format, ''), "
                        "coalesce(b.binder_seq_or_smiles, ''), "
                        "coalesce(b.binder_chain2_seq, ''), "
                        "coalesce(b.ligand_ccd, '')))"
                    )
                    col_cols = ", ".join(f"b.{c}" for c in PAIR_UNIQUE_COLUMNS)
                    colliding_tbl = con.sql(
                        f"""
                        SELECT CAST(b.file_row_number AS BIGINT) AS _base_rn, {col_cols}
                        FROM read_parquet({_sql_quote_str(base_pos)}, file_row_number=true) b
                        INNER JOIN _omnibio_delta_keys dk
                          ON {b_pmd5_sql} = dk._pmd5
                         AND {b_tkey_sql} = dk._tkey
                         AND coalesce(b.binder_representation_format, '') = dk._fmt
                         AND coalesce(b.binder_seq_or_smiles, '') = dk._b1
                         AND coalesce(b.binder_chain2_seq, '') = dk._b2
                         AND coalesce(b.ligand_ccd, '') = dk._ccd
                        """
                    ).to_arrow_table()
                    n_colliding_base = colliding_tbl.num_rows
                    untouched_pairs = base_rows_in - n_colliding_base

                    if n_colliding_base > 0:
                        col_df = colliding_tbl.to_pandas()
                        collide_rns = col_df["_base_rn"].to_numpy(dtype=np.int64)
                        col_df = col_df.drop(columns=["_base_rn"])
                        c_tkeys, c_digests, _ = _attach_pair_keys(col_df, 1)
                        col_df["_target_key"] = c_tkeys
                        col_df["_pair_digest"] = pd.Series(c_digests, index=col_df.index, dtype=object)
                        col_resolved, hyd_meta = self._hydrate_colliding_multi_keys(
                            col_df=col_df,
                            base_unified_parquet=base_unified_parquet,
                            base_exclude_datasets=base_exclude_datasets,
                            base_agg_state_parquet=base_agg_state_parquet,
                            allow_lossy_summary_merge=allow_lossy_summary_merge,
                            con=con,
                        )
                        if "_top_tier_nm_cnt" in col_resolved.columns:
                            # Attach exact raw 1/0 sufficient-stat counts to delta_df too
                            d_nm = pd.to_numeric(delta_df["affinity_value_nM"], errors="coerce").to_numpy(dtype=np.float64)
                            d_dg = pd.to_numeric(delta_df["delta_g_kcal_mol"], errors="coerce").to_numpy(dtype=np.float64)
                            d_enr = pd.to_numeric(delta_df["enrichment_score"], errors="coerce").to_numpy(dtype=np.float64)
                            d_lbl = pd.to_numeric(delta_df["binding_label"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
                            d_ns = delta_df["is_nonspecific"].fillna(False).to_numpy(dtype=bool)
                            d_met = delta_df["affinity_metric_type"].fillna("").astype(str)
                            d_as = delta_df["experimental_method"].fillna("").astype(str).str.contains("AlphaSeq", na=False).to_numpy()
                            d_nm_ok = np.isfinite(d_nm) & (d_nm > 0.0)
                            delta_df["_top_tier_nm_cnt"] = d_nm_ok.astype(np.int32)
                            delta_df["_top_tier_dg_cnt"] = np.isfinite(d_dg).astype(np.int32)
                            delta_df["_top_tier_enr_cnt"] = np.isfinite(d_enr).astype(np.int32)
                            delta_df["_top_tier_lbl1_cnt"] = (d_lbl == 1).astype(np.int32)
                            delta_df["_top_tier_lbl0_cnt"] = (d_lbl == 0).astype(np.int32)
                            delta_df["_top_tier_ns_cnt"] = d_ns.astype(np.int32)
                            delta_df["_top_tier_peer_cnt"] = np.ones(len(delta_df), dtype=np.int32)
                            delta_df["_as_kd_cnt"] = (d_as & (d_met == "Kd").to_numpy() & d_nm_ok).astype(np.int32)
                            delta_df["_as_neg_cnt"] = (d_as & (d_met == "AlphaSeq_Below_LOD").to_numpy()).astype(np.int32)
                        combined_delta = pd.concat([col_resolved, delta_df], ignore_index=True)
                        collide_rns_tbl = pa.table({"_rn": pa.array(collide_rns, type=pa.int64())})
                    else:
                        hyd_meta = {
                            "hydration_mode": "no_collisions",
                            "colliding_multi_keys": 0,
                            "hydrated_raw_base_rows": 0,
                            "hydration_elapsed_sec": 0.0,
                        }
                        combined_delta = delta_df
                        collide_rns_tbl = None

                    reagg_pq = stage_dir / "reagg_delta.parquet"
                    if not combined_delta.empty:
                        extra_st_fields = [pa.field(c, pa.int32()) for c in AGG_STATE_COLUMNS] if "_top_tier_nm_cnt" in combined_delta.columns else []
                        extra_st_cols = list(AGG_STATE_COLUMNS) if extra_st_fields else []
                        comb_schema = pa.schema(
                            list(PAIR_UNIQUE_ARROW_SCHEMA)
                            + [pa.field("_target_key", pa.string()), pa.field("_pair_digest", pa.binary(16))]
                            + extra_st_fields
                        )
                        comb_cols = list(PAIR_UNIQUE_COLUMNS) + ["_target_key", "_pair_digest"] + extra_st_cols
                        comb_tbl = pa.Table.from_pandas(combined_delta[comb_cols], schema=comb_schema, preserve_index=False)
                        dedup_delta_tbl = _dedup_bucket_duckdb(
                            comb_tbl,
                            lattice=self.lattice,
                            frozen_srcs=set(frozen.src_to_code.keys()),
                            frozen_orgs=set(frozen.org_to_code.keys()),
                            frozen_winner_rid_hashes=frozen.winner_rid_hashes,
                            memory_limit=self.duckdb_memory_limit,
                            allow_lossy_summary_merge=allow_lossy_summary_merge,
                        )
                        pq.write_table(dedup_delta_tbl, str(reagg_pq), compression=codec)
                        reaggregated_out = dedup_delta_tbl.num_rows
                    else:
                        pq.write_table(pa.Table.from_pylist([], schema=PAIR_UNIQUE_ARROW_SCHEMA), str(reagg_pq), compression=codec)
                        reaggregated_out = 0

                    con.unregister("_omnibio_delta_keys")
                    if collide_rns_tbl is not None:
                        con.register("_omnibio_collide_rns", collide_rns_tbl)
                        con.execute(
                            f"""
                            CREATE OR REPLACE TEMP VIEW _omnibio_inc_merged AS
                            SELECT {col_cols}
                            FROM read_parquet({_sql_quote_str(base_pos)}, file_row_number=true) b
                            ANTI JOIN _omnibio_collide_rns ck
                              ON CAST(b.file_row_number AS BIGINT) = ck._rn
                            UNION ALL
                            SELECT {", ".join(PAIR_UNIQUE_COLUMNS)}
                            FROM read_parquet({_sql_quote_str(reagg_pq.as_posix())})
                            """
                        )
                    else:
                        con.execute(
                            f"""
                            CREATE OR REPLACE TEMP VIEW _omnibio_inc_merged AS
                            SELECT {", ".join(PAIR_UNIQUE_COLUMNS)}
                            FROM read_parquet({_sql_quote_str(base_pos)})
                            UNION ALL
                            SELECT {", ".join(PAIR_UNIQUE_COLUMNS)}
                            FROM read_parquet({_sql_quote_str(reagg_pq.as_posix())})
                            """
                        )

                    outputs, drift_report, metrics = self._finalize_codes_and_blind_duckdb(
                        con=con,
                        source_view="_omnibio_inc_merged",
                        out_dir=Path(out_dir),
                        frozen=frozen,
                        raw_ds_counts=dict(raw_ds_counts),
                        stage_dir=stage_dir,
                        mode_name="incremental_delta_merge",
                        rows_in=base_rows_in + delta_rows_in,
                        t_start=t0,
                        extra_meta={
                            "base_pairs_in": base_rows_in,
                            "delta_rows_in": delta_rows_in,
                            "untouched_pairs_bypassed": untouched_pairs,
                            "colliding_base_pairs": n_colliding_base,
                            "reaggregated_delta_pairs_out": reaggregated_out,
                            **hyd_meta,
                        },
                    )
                    return outputs, drift_report, metrics
                finally:
                    con.close()
                    shutil.rmtree(ddb_spill, ignore_errors=True)

            delta_digest_set: Set[bytes] = set(d_digests)

            # 2. Stream base_pair_full_parquet: copy untouched pairs directly, extract colliding subset
            merged_stage_pq = stage_dir / "incremental_merged_unencoded.parquet"
            writer = pq.ParquetWriter(str(merged_stage_pq), PAIR_UNIQUE_ARROW_SCHEMA, compression=codec)
            pf_base = pq.ParquetFile(str(base_pair_full_parquet))
            base_rows_in = 0
            untouched_pairs = 0
            colliding_base_chunks: List[pd.DataFrame] = []
            raw_ds_counts = Counter(delta_ds_counts)

            try:
                for batch in pf_base.iter_batches(batch_size=self.batch_size):
                    bdf = batch.to_pandas()
                    base_rows_in += len(bdf)
                    for ds_val, nm_sum in bdf.groupby("dataset_id", sort=False)["n_merged_measurements"].sum().items():
                        raw_ds_counts[str(ds_val)] += int(nm_sum)

                    b_tkeys, b_digests, _ = _attach_pair_keys(bdf, 1)
                    collide_mask = np.fromiter((d in delta_digest_set for d in b_digests), dtype=bool, count=len(bdf))

                    if (~collide_mask).any():
                        keep_df = bdf.loc[~collide_mask, PAIR_UNIQUE_COLUMNS]
                        writer.write_table(pa.Table.from_pandas(keep_df, schema=PAIR_UNIQUE_ARROW_SCHEMA, preserve_index=False))
                        untouched_pairs += len(keep_df)

                    if collide_mask.any():
                        col_idxs = np.flatnonzero(collide_mask)
                        col_df = bdf.loc[collide_mask].reset_index(drop=True)
                        col_df["_target_key"] = [b_tkeys[i] for i in col_idxs]
                        col_df["_pair_digest"] = pd.Series(
                            [b_digests[i] for i in col_idxs], index=col_df.index, dtype=object
                        )
                        colliding_base_chunks.append(col_df)

                # 3. Combine exact hydrated colliding base rows + all delta rows and deduplicate ONLY that small set
                if colliding_base_chunks:
                    col_all = pd.concat(colliding_base_chunks, ignore_index=True)
                    n_colliding_base = len(col_all)
                    col_resolved, hyd_meta = self._hydrate_colliding_multi_keys(
                        col_df=col_all,
                        base_unified_parquet=base_unified_parquet,
                        base_exclude_datasets=base_exclude_datasets,
                        base_agg_state_parquet=base_agg_state_parquet,
                        allow_lossy_summary_merge=allow_lossy_summary_merge,
                    )
                    if "_top_tier_nm_cnt" in col_resolved.columns:
                        d_nm = pd.to_numeric(delta_df["affinity_value_nM"], errors="coerce").to_numpy(dtype=np.float64)
                        d_dg = pd.to_numeric(delta_df["delta_g_kcal_mol"], errors="coerce").to_numpy(dtype=np.float64)
                        d_enr = pd.to_numeric(delta_df["enrichment_score"], errors="coerce").to_numpy(dtype=np.float64)
                        d_lbl = pd.to_numeric(delta_df["binding_label"], errors="coerce").fillna(0).to_numpy(dtype=np.int32)
                        d_ns = delta_df["is_nonspecific"].fillna(False).to_numpy(dtype=bool)
                        d_met = delta_df["affinity_metric_type"].fillna("").astype(str)
                        d_as = delta_df["experimental_method"].fillna("").astype(str).str.contains("AlphaSeq", na=False).to_numpy()
                        d_nm_ok = np.isfinite(d_nm) & (d_nm > 0.0)
                        delta_df["_top_tier_nm_cnt"] = d_nm_ok.astype(np.int32)
                        delta_df["_top_tier_dg_cnt"] = np.isfinite(d_dg).astype(np.int32)
                        delta_df["_top_tier_enr_cnt"] = np.isfinite(d_enr).astype(np.int32)
                        delta_df["_top_tier_lbl1_cnt"] = (d_lbl == 1).astype(np.int32)
                        delta_df["_top_tier_lbl0_cnt"] = (d_lbl == 0).astype(np.int32)
                        delta_df["_top_tier_ns_cnt"] = d_ns.astype(np.int32)
                        delta_df["_top_tier_peer_cnt"] = np.ones(len(delta_df), dtype=np.int32)
                        delta_df["_as_kd_cnt"] = (d_as & (d_met == "Kd").to_numpy() & d_nm_ok).astype(np.int32)
                        delta_df["_as_neg_cnt"] = (d_as & (d_met == "AlphaSeq_Below_LOD").to_numpy()).astype(np.int32)
                    combined_delta = pd.concat([col_resolved, delta_df], ignore_index=True)
                else:
                    hyd_meta = {
                        "hydration_mode": "no_collisions",
                        "colliding_multi_keys": 0,
                        "hydrated_raw_base_rows": 0,
                        "hydration_elapsed_sec": 0.0,
                    }
                    combined_delta = delta_df
                    n_colliding_base = 0

                if not combined_delta.empty:
                    dedup_delta = _dedup_bucket_dataframe(
                        combined_delta,
                        lattice=self.lattice,
                        frozen_srcs=set(frozen.src_to_code.keys()),
                        frozen_orgs=set(frozen.org_to_code.keys()),
                        frozen_winner_rid_hashes=frozen.winner_rid_hashes,
                        allow_lossy_summary_merge=allow_lossy_summary_merge,
                    )
                    dedup_delta.drop(columns=["_target_key", "_pair_digest"] + list(AGG_STATE_COLUMNS), inplace=True, errors="ignore")
                    dedup_delta["n_merged_measurements"] = (
                        pd.to_numeric(dedup_delta["n_merged_measurements"], errors="coerce").fillna(1).astype(np.int32)
                    )
                    dedup_delta["merged_methods_summary"] = dedup_delta["merged_methods_summary"].fillna("").astype(str)
                    dedup_delta = dedup_delta[PAIR_UNIQUE_COLUMNS]
                    writer.write_table(pa.Table.from_pandas(dedup_delta, schema=PAIR_UNIQUE_ARROW_SCHEMA, preserve_index=False))
                    reaggregated_out = len(dedup_delta)
                else:
                    reaggregated_out = 0
            finally:
                writer.close()
            del pf_base
            gc.collect()

            outputs, drift_report, metrics = self._finalize_codes_and_blind(
                dedup_full_stage=merged_stage_pq,
                out_dir=Path(out_dir),
                frozen=frozen,
                raw_ds_counts=dict(raw_ds_counts),
                stage_dir=stage_dir,
                mode_name="incremental_delta_merge",
                rows_in=base_rows_in + delta_rows_in,
                t_start=t0,
                extra_meta={
                    "base_pairs_in": base_rows_in,
                    "delta_rows_in": delta_rows_in,
                    "untouched_pairs_bypassed": untouched_pairs,
                    "colliding_base_pairs": n_colliding_base,
                    "reaggregated_delta_pairs_out": reaggregated_out,
                    **hyd_meta,
                },
            )
            return outputs, drift_report, metrics
        finally:
            if owns_work:
                shutil.rmtree(wdir, ignore_errors=True)
