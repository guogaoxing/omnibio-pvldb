# Reproducibility Guide — OmniBio (PVLDB Vol. 20 `[Scalable Data Science]`)

This document provides exact hardware/software specs, commands, and verification steps to reproduce every table, figure, proposition check, and statistical claim in the 8-page PVLDB Vol. 20 `[Scalable Data Science]` paper.

## 1. Verified Hardware & Software Environment

- **Hardware:** Intel Core Ultra 9 285H (16 logical cores), 31.43 GB RAM, local NVMe SSD (`Windows-11`).
- **Python & Data Engines:** Python `3.13.5`, DuckDB `2.0.1`, Polars `2.2.0`, PyArrow `19.0.0`, Pandas `2.2.3`, NumPy `2.1.3`, SciPy `1.15.3`, scikit-learn `1.6.1`, RDKit `2026.03.6`, Matplotlib `3.10.0`, HuggingFace `transformers` (`Qwen/Qwen2.5-1.5B-Instruct`, deterministic greedy decoding), and strictly blind isolated zero-tool `Gemini 4 Neon` (`gemini-4-neon`, publicly released Nov 18, 2026; Table 3 reports the conservative standard frontier rate `$2.50/$10.00` per 1M in/out tokens for apples-to-apples parity [`$1.79/$3.69` per 1K E2E], whereas `gemini-4-neon`'s standard paid-tier pricing `$3.00/$15.00` per 1M in/out tokens yields `$2.59/$5.26` per 1K E2E) inference (Exp 2C, 36 completions, 100% strict JSON).
- **LaTeX Toolchain:** Official `vldbproceedings/VLDB-Template` Vol. 20 (`acmart.cls v2.19`, `pvldb.sty v1.0`, `ACM-Reference-Format.bst`) compiled with MiKTeX `pdflatex` + `bibtex`.

## 2. Step-by-Step Artifact Reproduction

### Step A: Operator, Hybrid DuckDB Parity & Invariant Self-Test
```bash
python -m omnibio_sys.selftest
```

### Step B: Re-Run All 9 Benchmark Suites (`benchmarks/`)
All benchmark scripts mount live OmniBio Parquets **strictly read-only** and write JSON/JSONL artifacts to `results/`:

1. **Exp 1 (Wide-Key Baselines & Microbenchmarks):** `python benchmarks/exp1_scalability_and_db_baselines.py` → `results/exp1_scalability_and_db_baselines.json`
2. **Exp 1-Steelman (Hash-Key DuckDB 6GB/3GB [18.67 GiB sort spill], Polars Stream & OmniBio-Hybrid `B=16+DuckDB` [2.39 GiB sequential bucket scratch]):** `python benchmarks/exp1_steelman_duckdb_and_hybrid.py` → `results/exp1_steelman_and_hybrid.json`
3. **Exp 2 (`GPAT-Gold-60` Gate Ablations & Swarm Telemetry):** `python benchmarks/exp2_patent_extraction_and_qa_ablation.py` → `results/gpat_gold60_manifest.csv`, `results/exp2_patent_extraction_ablation.json`
4. **Exp 2B (Non-Circular `GPAT-Recall-18` & Real Local `Qwen2.5-1.5B-Instruct` Baselines `L1/L2/L3`):** `python benchmarks/exp2b_independent_recall_and_llm_baseline.py` → `results/gpat_recall18_independent_gold.jsonl`, `results/exp2b_llm_completions.jsonl`, `results/exp2b_independent_recall_and_llm.json`
5. **Exp 2C (Strictly Blind Zero-Tool Frontier `Gemini 4 Neon` Baselines `F1/F2/F3` on Byte-Identical Prompts):** `python benchmarks/exp2c_frontier_llm_baseline.py` (`--export-f1-prompts`, `--export-f2-prompts`, `--evaluate`) → `results/exp2c_frontier_llm_completions.jsonl`, `results/exp2c_frontier_llm_results.json`
6. **Exp 3 (Longitudinal Provenance, Zero-Drift & 104.8M Zero-Leak Audit):** `python benchmarks/exp3_provenance_and_blinding_audit.py` → `results/exp3_provenance_and_blinding_audit.json`
7. **Exp 3B (Progressive Side-Channel Coarsening `L0..L3` Privacy–Utility Pareto):** `python benchmarks/exp3b_sidechannel_coarsening.py` → `results/exp3b_sidechannel_coarsening.json`
8. **Exp 4 (Controlled 4-Modality CPU Cleaning Ablations & Verified Public GPU Suites):** `python benchmarks/exp4_downstream_ml_cleaning_ablation.py` → `results/exp4_downstream_ml_results.json`
9. **Exp 5 (Interactive Lakehouse OLAP Workloads Q1–Q6):** `python benchmarks/exp5_lakehouse_query_workloads.py` → `results/exp5_lakehouse_query_workloads.json`

### Step C: Zero-Hand-Copy Paper Artifacts & 8-Page SDS PDF Build
```bash
python scripts/generate_pvldb_tables.py
python scripts/generate_pvldb_figures.py
python scripts/build_croissant_and_artifact_manifest.py
python scripts/build_pvldb_dashboard.py
cd latex && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
```

## 3. Data Access, Open-Access Boundary & Zero-Overlap Policy

- **Public Open-Access Release:** All `omnibio_sys/` code (6,623 core LOC), benchmark harnesses, `GPAT-Gold-60` & `GPAT-Recall-18` gold files, Exp 2B/2C completion logs, Croissant 1.0 metadata (11/11 SHA-256-verified distributions), and the open-access subset of `omnibio_v2_pair_unique_antigen_blinded.parquet` (excluding 4,128 proprietary `In_House_WetLab` rows) are packaged under `\vldbavailabilityurl`.
- **Zero-Overlap Verification:** Strictly disjoint from Metaffity (KDD '26 3D PDB benchmark) and EvoBridge-DPO model architecture research.
