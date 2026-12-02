# OmniBio PVLDB Vol. 20 `[Scalable Data Science]` — Independent Adversarial QA & Verification Report

**Verifier:** `frontier-verifier` (strictly read-only on `omnibio_sys/`, `benchmarks/`, `results/`, `scripts/`, `latex/`, `metadata/`, `README.md`, `REPRODUCIBILITY.md`, and `OmniBio_PVLDB2027_Artifact_Dashboard.html`)  
**Target Track:** PVLDB Vol. 20 (VLDB 2027), **`[Scalable Data Science]` Track (STRICT 8-page main body limit excluding references)**  
**Scope:** Full PVLDB Vol. 20 SDS artifact suite + **Exp 2C Strictly Blind Zero-Tool Frontier LLM (`Gemini 4 Neon`) Baseline** + **`2.39 GiB` Sequential Bucket Scratch Precision Upgrade**  
**Final Verdict:** **`PASS` (`30 / 30` automated hard-gate tests passed in `5.47 s`, `0` failures, `0` Overfull `\hbox`, exact `8.00`-page main body with `REFERENCES` starting at char `0` of Page 9, `11 / 11` live Croissant 1.0 SHA-256 bit-matches, full 10-page PDF & 4-figure visual audit signed off)**

---

## 1. Executive Summary & Hard-Gate Scorecard

| Hard Gate | Scope | Automated Tests | Final Verdict | Key Verified Evidence |
| :--- | :--- | :---: | :---: | :--- |
| **Gate 1** | `omnibio_sys` Operator Invariants & DuckDB Hybrid Parity | `8 / 8` | **PASS** | All 7 core operator/invariant tests PASS + DuckDB Hybrid parity test confirming `PartitionDedupOperator(bucket_backend="duckdb")` & `FreezeBlindOperator(bucket_backend="duckdb")` match `"pandas"` identically across all 44 cols, multi-replicate geometric mean, AlphaSeq majority/minority-LOD, Folding_Stability, DEL enrichment, `frozen_winner_rid_hashes`, `full_rebuild`, and `incremental_delta_merge` |
| **Gate 2** | All 12 Result Files Integrity (incl. Exp 2C Frontier LLM) & Live Disk Parity | `6 / 6` | **PASS** | `0` NaN/Inf/placeholder entries across all 9 JSONs + 3 JSONLs + `gpat_gold60_manifest.csv`; `E:\omnibio_tmp_steelman` cleaned; exact `11,647,306` pair parity across `OmniBio-Hybrid`, `DuckDB Steelman 6GB`, `OmniBio-Python`, and live disk Parquets; `GPAT-Recall-18` JSONL (`18` patents, exact `2,747` gold / `789` in-window rows, non-circular Stage-2 Recall `25.12% < 1.00`, P=`99.86%`, `1` candidly disclosed FP `US9592293B2`); `exp2b_llm_completions.jsonl` (`36` real `Qwen/Qwen2.5-1.5B-Instruct` calls); **`exp2c_frontier_llm_completions.jsonl` (`36` strictly blind zero-tool `Gemini 4 Neon` calls: `18` `F1_zeroshot` + `18` `F2_reflect`, `tool_calls_count == 0`, `100%` strict JSON verified via `json.loads`, non-empty `raw_output`, positive tokens & latencies, bit-exact telemetry & wall-time parity with `exp2c_frontier_llm_results.json`)**; `exp2c` invariants verified (`F3` Track A `P=1.00`, `DER=0.00%`, `0` TP lost; Track B `P=54.72%` [`2.22×` vs `F1` `24.65%`], `100%` ChemVal, `0` TP lost; `F2` loses `23` In-Window TPs at `2.32×` tokens); `Exp 3B` exact Exp 3 parity (`max_abs_diff=0.0`), `0` leaks, `ARI=NMI=1.0`, `L2b` `99.39%` ML retention & `+0.0273` Ab lift |
| **Gate 3** | Zero Hand-Copied Numbers, Frontier `F1/F2/F3` & `2.39 GiB` Scratch Parity | `6 / 6` | **PASS** | Programmatic cross-verification of all 5 auto-generated SDS tables (`tab1`..`tab5`) and every headline claim in `latex/main.tex` against all 9 result JSONs + live disk `omnibio_sys` core LOC (`6,623` = `989 + 4,960 + 674`): **`tab2`** transparently labels `OmniBio-Hybrid` Temp Disk as **`2.39G*`** sequential bucket scratch (`7.8×` smaller than DuckDB's `18.67G` sort spill, `0` misleading `0.00G` claims); **`tab3`** verifies all 11 pipelines (`B1..B3`, `L1..L3` `Qwen2.5-1.5B`, `F1..F3` `Gemini 4 Neon`, `B4..B5` `OmniBio`) across all 11 columns (`Tbl P`, `Tbl DER`, `InWin R`, `E2E P`, `Mic-R`, `Mac-R`, `ChmVal`, `E2E DER`, `s/pat`, `$/1K E2E`) plus all 7 Gold-60 rows; **`main.tex`** matches every `Gemini 4 Neon` & `2.39 GiB` scratch figure with `0` unqualified `"0 GiB spill"` claims, `0` mismatches |
| **Gate 4** | PVLDB Vol. 20 `[Scalable Data Science]` Format & Strict `<=8p` Body | `5 / 5` | **PASS** | Archived 12-page Regular Research draft preserved untouched in `latex/archive_research12p/` (`main.pdf` `950,230 B`, `REFERENCES` on P12); SDS `latex/main.tex` uses `acmart v2.19` + `pvldb.sty`, ends `\title` with `[Scalable Data Science]`, demotes `\begin{theorem}` (`0` occurrences) to `\begin{proposition}`, includes dedicated `§5 Operational Lessons Learned and Related Work`, and sets `\vldbavailabilityurl`; compiled `latex/main.pdf` (`864,462 B`, 10 pages total) has **`0` Overfull `\hbox` (total and `>10pt`)**, **`0` undefined refs/cites**, **`0` unstable labels**, **`0` `??`/`[?]`/`TBD`/`TODO`**, **exact `8.00`-page main body** (`REFERENCES` begins at char `0` of Page 9, `0` pre-reference chars on Page 9), clean Page 1 Col 1 `doi` fit, and all 4 vector `.pdf`/`.png` figures embedded |
| **Gate 5** | 100% Offline Dashboard & Croissant 1.0 Metadata (`11/11` Live SHA-256) | `2 / 2` | **PASS** | `OmniBio_PVLDB2027_Artifact_Dashboard.html` (`1,822,306 B`) has **`0` external `http(s)://` CDN links**, `4` embedded base64 figures (incl. updated `fig2`/`fig3`), `0` bad tokens, `0` misleading `"0 GiB spill"` claims, and embeds all `Gemini 4 Neon` (`F1/F2/F3`), `2.39 GiB` bucket scratch, Steelman/Hybrid, GPAT-Recall-18/Qwen2.5, and Exp 3B Pareto data; `metadata/omnibio_v4_croissant.json` (`82,099 B`) bit-matches **`11 / 11`** exact disk byte sizes + live streaming SHA-256 digests (all 5 core Parquet/CSV files + 4 SDS results + 2 new Exp 2C Frontier LLM files) and **`4 / 4`** live Parquet schemas |
| **Gate 6** | Zero-Overlap & Sibling Directory Integrity | `2 / 2` | **PASS** | Zero modifications after `2026-11-26 13:00` to `BioModal_EvoBridge_Benchmark_Package/` and `Complete_Antigen_Antibody_Peptide_Datasets/`; zero write calls to any sibling directory in any script; explicit zero-overlap statements, exact `6,623` core LOC, `Gemini 4 Neon`, `2.39 GiB` bucket scratch, and `exp2c_frontier_llm_baseline.py` verified in `README.md` & `REPRODUCIBILITY.md` |
| **Gate 7** | Visual Page-by-Page PDF (P1–P10) & Figure (Fig 1–4) Audit | `1 / 1` + Visual | **PASS** | All 4 PNG figures (`fig1_architecture_sds` through `fig4_exp3_exp4_blinding_and_ml`, including upgraded `fig2` `2.39G bucket scratch` and `fig3` 11-system `Qwen2.5-1.5B` + `Gemini 4 Neon` bands) and all 10 rendered PDF pages visually inspected via `read_file`: crisp table-to-figure spacing, zero label overlap/clipping, balanced Page 8 Col 1/2, clean Page 1 Col 1 `doi` fit, clean Page 9–10 references (`tests/_pdf_preview/` deleted & asserted absent) |

---

## 2. Frontier LLM (`Gemini 4 Neon`) & `2.39 GiB` Bucket Scratch Audit Highlights

- **Exp 2C Blind Frontier LLM (`Gemini 4 Neon`) Verification (`results/exp2c_frontier_llm_completions.jsonl` & `results/exp2c_frontier_llm_results.json`)**:
  - **Protocol & Integrity**: Exact `36` isolated zero-tool calls (`18` `F1_zeroshot` + `18` `F2_reflect`) across the exact `GPAT-Recall-18` roster (`2,747` raw-HTML gold / `789` in-window rows); `model_id == "Gemini 4 Neon"`, `tool_calls_count == 0`, `strict_json_ok == True` (`100%` valid JSON lists matching `parsed_record_count`: `353` F1, `329` F2), `0` NaN/Inf/placeholders, bit-exact token (`11,320 / 12,738` F1; `20,384 / 11,437` F2) and wall-time (`3,413.47 s` F1; `5,670.72 s` cumulative F2; `3,413.82 s` F3 = F1 + `0.3455 s` gate) parity.
  - **Key Verified Results**:
    - `F1` (`Gemini 4 Neon Zero-Shot`, `189.6 s/pat`, `$1.79/1K E2E`): Track A P=`99.15%`, Tbl DER=`0.85%`, In-Window R=`44.36%` (`350` vs `99` TPs = `3.54×` over `L1`), yet Track B E2E P=`24.65%`, R=`3.17%`, Mac-R=`9.76%`, ChemVal=`46.46%`, E2E DER=`75.35%`.
    - `F2` (`Gemini 4 Neon Reflect 2×`, `315.0 s/pat`, `$3.69/1K E2E`): `2.32×` total tokens (`55,879` vs `24,058`), cuts In-Window recall (`44.36% → 41.44%`, losing `23` TPs) while E2E DER remains `73.56%`.
    - `F3` (`Gemini 4 Neon + Read-Only AdversarialGate`, `+0.02 s/pat`, `$0` extra tokens): Quarantines `3/3` Track A errors & `194` E2E defects (`149` chem/seq, `30` LC-MS, `10` `2-SH`, `4` Fab/VL, `1` bounds), driving Track A **`P = 100.00%` / `DER = 0.00%`** (`0` TPs lost) and boosting Track B **`P = 54.72%` (`2.22×`), `ChemVal = 100.0%`, `DER = 45.28%` (`-30.1 pp`, `0` TPs lost)**.
    - `B5` (`OmniBio Stage-2 Live`, `0.16 s/pat`, `$0` API): `1,185×` faster than `F1` (`231×` vs `L1`), `7.93×` higher E2E recall (`25.12%` vs `3.17%`), `538×` lower E2E DER (`0.14%` vs `75.35%`).
- **`2.39 GiB` Sequential Bucket Scratch Precision Check**:
  - Cross-checked `exp1_steelman_and_hybrid.json`: `omnibio_hybrid_b16_duckdb` at `14,137,416` rows uses `peak_work_disk_mb = 2,447.74 MB` (`2.39 GiB` ZSTD sequential bucket scratch) vs `duckdb_steelman_hash_6gb`'s `peak_spill_disk_mb = 19,122.38 MB` (`18.67 GiB` external sort spill) = **`7.81×` smaller** (`7.8×`).
  - Audited `main.tex`, `tab2`, `fig2`, `Dashboard HTML`, `Croissant 1.0`, `README.md`, and `REPRODUCIBILITY.md`: **0** misleading unqualified `"0 GiB spill"` / `"zero-spill"` claims anywhere!
- **Stage 2 Closed-Loop QA Note**:
  - Zero manuscript, figure, table, dashboard, or metadata defects were detected in `@frontier-paper-updater`'s final pass (`#71`). All 30 hard-gate automated assertions (including full 11-column `tab3` parsing, unpacked Gold-60 `\multicolumn` rows, strict `0` total Overfull `\hbox`, and live `11/11` Croissant SHA-256 verification) pass cleanly on the live workspace.

---

## 3. Direct Disk, Cryptographic (`11 / 11` Live SHA-256) & Benchmark Parity Log

- **Live Parquet Disk Parity & Croissant 1.0 Live Streaming SHA-256 Verification (`11 / 11` EXACT BIT-MATCH)**:
  - `omnibio_multimillion_unified.parquet`: `14,137,416` rows, `39` cols, `539,558,409 B` — size & live SHA-256 **MATCH**
  - `omnibio_v2_pair_unique_full.parquet`: `11,647,306` rows, `44` cols, `1,147,676,030 B` — size & live SHA-256 **MATCH**
  - `omnibio_v2_pair_unique_antigen_blinded.parquet`: `11,647,306` rows, `44` cols, `968,578,527 B` — size & live SHA-256 **MATCH**
  - `reference_provenance_master.parquet`: `174,742` rows, `9` cols, `11,729,911 B` — size & live SHA-256 **MATCH**
  - `results/gpat_gold60_manifest.csv`: `60` rows, `17,621 B` — size & live SHA-256 **MATCH**
  - `results/gpat_recall18_independent_gold.jsonl`: `18` patents / `2,747` rows, `1,168,315 B` — size & live SHA-256 **MATCH**
  - `results/exp2b_independent_recall_and_llm.json`: `240,966 B` — size & live SHA-256 **MATCH**
  - `results/exp2c_frontier_llm_completions.jsonl`: `36` blind zero-tool calls, `67,365 B` — size & live SHA-256 **MATCH**
  - `results/exp2c_frontier_llm_results.json`: `91,499 B` — size & live SHA-256 **MATCH**
  - `results/exp3b_sidechannel_coarsening.json`: `155,217 B` — size & live SHA-256 **MATCH**
  - `results/exp1_steelman_and_hybrid.json`: `37,413 B` — size & live SHA-256 **MATCH**
- **Key Verified SDS Results Summary**:
  - **Exp 1 Steelman & Hybrid**: `OmniBio-Hybrid (B=16+DuckDB)` completes `14.14M` rows (`11,647,306` exact pairs) in **`265.72 s` / `3.96 GiB` RSS / `2.39 GiB` sequential bucket scratch** (`2.71×` faster and `7.8×` smaller temp disk than `DuckDB Steelman 6GB` `721.13 s / 6.52 GiB / 18.67 GiB` sort spill; `1.90×` faster than `OmniBio-Python` `505.27 s`); live `14.14M` V3→V4 incremental merge completes in **`45.18 s`** (`6.62×` vs Hybrid Full, `7.14×` vs Python Inc., `15.96×` vs DuckDB 6GB Full, **`0` frozen-code drift** vs **`100.0%`** `TGT_`/`SRC_`/`ORG_` mutation under stateless SQL `DENSE_RANK()`).
  - **Exp 2B/2C Non-Circular Recall + Local & Blind Frontier LLMs**: OmniBio Stage-2 achieves **`99.86%` P (`690/691`, `0.14%` DER, 1 candidly disclosed residual FP `US9592293B2 3H7`)**, **`25.12%` Micro / `40.46%` Macro / `60.25%` Clean-9 Recall** (`0.16 s/pat`, `$0`); local `Qwen2.5-1.5B` (`L1/L2/L3`) + blind frontier `Gemini 4 Neon` (`F1/F2/F3`) prove that scaling to frontier reasoning solves Table DER (`27.21% → 0.85%`) yet leaves `75.35%` E2E DER until wrapped by read-only `AdversarialGate` (`0.00%` Table DER, `54.72%` E2E P [`2.22×`], `100%` ChemVal, `0` TPs lost, `$0` extra tokens).
  - **Exp 3B Progressive Coarsening Pareto**: `L2b` cuts excess Top-50 Target/Lab Re-ID **`-78.3%` / `-65.1%`**, Peptide within-modality NMI **`-74.8%`**, Patent NMI **`-49.4%`**, while retaining **`99.39%`** 3-modality macro Spearman (`0.4967 → 0.4936`), **improving unseen-antigen Antibody Spearman by `+0.0273`** (`0.4680 → 0.4953`), and preserving exact cluster `ARI = NMI = 1.0000`.

---

## 4. Pre-CMT Submission Reminder (Non-Blocking) & Reproduction Command

- **Pre-CMT Submission Status:** **READY** — single-blind authors (`Gaoxing Guo`, `Siqi Sun*`, Research Institute of Intelligent Complex Systems, Fudan University), DBLP-verified 53-entry bibliography (`latex/references.bib`), public `gemini-4-neon` API documentation, and live public repository (`https://github.com/guogaoxing/omnibio-pvldb`) are all populated and verified (`30/30` `pytest` PASS).

```bash
python -m pytest -v OmniBio_PVLDB2027_Paper/tests/test_pvldb_artifact_integrity.py
# Expected: 30 passed in ~5.5s (includes live streaming SHA-256 on all 11 Croissant files)
```
