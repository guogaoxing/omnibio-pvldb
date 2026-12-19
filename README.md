# OmniBio: Constraint-Driven Curation, Provenance Lineage, and Progressive Blinding for Scientific Pretraining Data [Scalable Data Science]

**Authors:** Gaoxing Guo (`22210700110@m.fudan.edu.cn`), Siqi Sun* (`siqisun@fudan.edu.cn`, Corresponding Author) — Research Institute of Intelligent Complex Systems, Fudan University, Shanghai, China  
**Target Venue:** Proceedings of the VLDB Endowment (PVLDB), Vol. 20 (VLDB 2027, **`[Scalable Data Science]` Track — strictly 8 pages excl. references**)  
**Artifact URL:** `https://github.com/guogaoxing/omnibio-pvldb` (Live 50K Open-Access Parquet Sample: Release [`v4.0`](https://github.com/guogaoxing/omnibio-pvldb/releases/tag/v4.0))

## Overview

**OmniBio** is a domain-agnostic, constraint-driven scientific pretraining data management system demonstrated across four production generations (V1→V4) on a **14,137,416-row (11,647,306 pair-unique)** multi-modal biomolecular lakehouse spanning 6 modalities, 114 datasets, and 16,357 US/EP/CN/WO patents with:
- **99.9551%** primary attribution & **87.8633%** open-access URL coverage;
- **Exact Lineage-Hydrated Incremental Maintenance**: **5.22×** same-system total-wall speedup (`62.3s` vs. `325.0s` incl. registry load) with **0 frozen-code drift** and **0 value mismatches** across all **11,647,306** live V3→V4 rows (max relative diff $\le 8.8\times 10^{-16}$), plus fail-closed `NonAlgebraicMergeError` protection against summary-only re-aggregation drift;
- **2.39 GiB** sequential bucket scratch (**7.8×** smaller than DuckDB Steelman 6GB's 18.67 GiB external sort spill) and **2.71×** faster full 14.14M builds (`265.7s` vs. `721.1s`);
- **Non-Circular, Zero-Exemption Patent Audit (`GPAT-Recall-18`, 2,747 raw-HTML gold rows / 789 same-window rows)**: `B5` achieves **99.86%** full-patent precision (`0.14%` DER, cold `0.38 s/pat`, `$0` API) and `1.55×` higher same-window E2E recall than blind `Gemini 4 Neon` (`26.74%` vs. `17.24%`), while wrapping `Gemini 4 Neon` with read-only `AdversarialGate` (`F3`, zero hardcoded patent IDs) cuts automated-gate E2E DER from `61.47%` to `0.00%` (`2.60×` precision lift, disclosing `3/136` rows from `US20260184687A1` needing external LC-MS spectra);
- **Progressive Side-Channel Blinding (`L1`→`L2b`)**: **0** direct-identifier leaks across 104.8M wiped cells (`0.0000 nats` MI) plus `L2b` coarsening cutting excess Target/Lab Re-ID by `-78.3%`/`-65.1%` at **99.39%** unseen-target ML Spearman retention;
- **Controlled Matched-$N$ ML Impact & Foundation-Model Utility**: strictly matched-$N$ `V2→V4` Antibody curation gain `+0.1043 ρ` (`N=3,470`, `p=8.04e-9`) and `15/15` published multi-modal FMs improved via fine-tuning on public `OmniDisplay-4M` (`+0.3418` mean $\rho$).

### Five Formal Streaming Operators (`omnibio_sys/`, 7,114 Core LOC)

| Operator | Implementation | Formal Contract |
| :--- | :--- | :--- |
| 1. `StreamIngestOperator` | `omnibio_sys/operators.py` | Bounded-memory Arrow `iter_batches`, parallel `SmilesCanonicalizerCache`, zero-unpack `.gz`/`.tar.gz` TSV & MySQL `.dmp` streaming |
| 2. `PhysicsExtractOperator` | `omnibio_sys/operators.py` | Pluggable $\Sigma_{\text{phys}}$ (`PhysicsConstraintRegistry`), 2D HTML/CALS colspan recovery, cross-table VH/VL join, SMARTS/isonitrile/2-SH quarantine, LC-MS `[M+H]+` exact-mass balance, thermodynamic parity |
| 3. `ResolveLineageOperator` | `omnibio_sys/operators.py` | Multi-hop primary provenance DAG ($G_{\text{prov}}$) & anti-aggregator/depositor/curator sanitizer |
| 4. `PartitionDedupOperator` | `omnibio_sys/operators.py` | Out-of-core $B{=}16$ BLAKE2b hash partitioning (`bucket_backend="pandas"` or **OmniBio-Hybrid** vectorized `"duckdb"`, 2.39 GiB sequential bucket scratch), 7-tuple `PrecedenceLattice`, cross-family patent dedup, log-space geometric mean, fail-closed `NonAlgebraicMergeError` + `AGG_STATE_COLUMNS` |
| 5. `FreezeBlindOperator` | `omnibio_sys/operators.py` | Append-only bijective `TGT_`/`SRC_`/`ORG_`/`DS_`/`OB2P_` codes (`Proposition 1`), `verify_zero_frozen_code_drift`, **exact lineage-backed incremental hydration**, `L1`/`L2a`/`L2b` progressive blinding |
| Gate: `AdversarialGate` | `omnibio_sys/adversarial_gate.py` | Strictly read-only 8-gate forensic verifier blocking commit unless 0 errors (also wraps local & frontier LLMs → `L3`/`F3`, driving automated-gate Table & E2E DER to 0.00% at $0 extra tokens) |

## One-Command Public Artifact Reproduction (No Private Data Required)

Reviewers can verify the entire engine, fail-closed non-algebraic merge protection, exact lineage-hydrated incremental equivalence (incl. mixed-tier counterexample & 4-wave split on the live 50,000-row 100%-OA sample downloaded automatically from GitHub Release `v4.0`), `L1`/`L2b` blinding zero-leak audit, DuckDB/Polars OLAP parity, and `AdversarialGate` in ~30 seconds on any laptop:

```bash
# 1. End-to-end public reproduction (downloads live 50K OA Parquets from GitHub Release v4.0)
python scripts/reproduce_public_artifact.py

# 2. Verify all 5 operators (incl. Hybrid DuckDB parity & NonAlgebraicMergeError) + AdversarialGate
python -m omnibio_sys.selftest

# 3. Regenerate all 5 SDS LaTeX tables, 4 vector figures, Croissant 1.0 manifest, and offline dashboard
python scripts/generate_pvldb_tables.py
python scripts/generate_pvldb_figures.py
python scripts/build_croissant_and_artifact_manifest.py
python scripts/build_pvldb_dashboard.py

# 4. Run full artifact integrity verification suite (pytest)
python -m pytest -v tests/test_pvldb_artifact_integrity.py

# 5. Compile official PVLDB Vol. 20 [Scalable Data Science] PDF (strictly 8 pp excl. references)
cd latex && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Public vs. External/Restricted Artifact Boundary

| Artifact / Benchmark | Publicly Runnable Out-of-the-Box? | Location / Notes |
| :--- | :--- | :--- |
| `omnibio_sys/` (7,114 core LOC + 923 selftest) | **Yes (100% standalone)** | Repo + `python -m omnibio_sys.selftest` |
| 50,000-row 100%-OA stratified Parquet sample (4 files, 18.1 MB) | **Yes (HTTP 200 live)** | GitHub Release [`v4.0`](https://github.com/guogaoxing/omnibio-pvldb/releases/tag/v4.0) & `metadata/omnibio_v4_croissant.json` |
| One-command engine + incremental + blinding + OLAP reproduction | **Yes (100% standalone)** | `python scripts/reproduce_public_artifact.py` |
| All 5 LaTeX tables, 4 vector figures, Croissant 1.0, offline HTML, `pytest` | **Yes (100% standalone)** | `results/*.json`, `scripts/*.py`, `tests/` |
| `GPAT-Gold-60` CSV, `GPAT-Recall-18` JSONL, Exp 2B/2C LLM logs | **Yes (included in repo)** | `results/gpat_*.{csv,jsonl}`, `results/exp2*_completions.jsonl` |
| Full 14.14M (2.67 GB) Parquets & raw patent HTML dumps | **External mount (`OMNIBIO_PKG_DIR`)** | Exceeds GitHub file limits; full OA SHA-256s in Croissant; 4,128 `In_House_WetLab` rows excluded |

## Explicit Architectural Scope & Zero-Overlap Statement

1. **Zero Overlap with Metaffity (KDD '26 D&B):** Metaffity is an independent 42,214-complex **3D RCSB PDB atomic-structure benchmark** (mmCIF 3D coordinates, 3D GNN scoring). OmniBio is a **14,137,416-row 1D sequence/SMILES scientific pretraining data curation and lakehouse system** (335× larger, disjoint code, figures, pipelines, and scope).
2. **Architectural Separation from EvoBridge-DPO:** EvoBridge-DPO studies neural preference-optimization architectures. This PVLDB `[Scalable Data Science]` paper focuses strictly on **data systems engineering, formal invariants ($G_{\text{prov}}$, $\mathcal{L}$, $\Sigma_{\text{phys}}$, Proposition 1), Steelman & Hybrid DuckDB scalability, exact lineage-hydrated incremental maintenance, non-circular patent extraction & local/frontier LLM baselines (`GPAT-Recall-18` / 2,747 rows + `GPAT-Gold-60` / 3,636 rows), progressive blinding Pareto (`L0..L3`), and downstream ML validation**.

## Repository Layout

```text
OmniBio_PVLDB2027_Paper/
├── omnibio_sys/                  # Domain-agnostic reference library (7,114 core LOC + 923 selftest)
├── benchmarks/                   # 9 reproducible benchmarks (Exp 1, 1-Steelman, 2, 2B, 2C, 3, 3B, 4, 5; env-configurable paths)
├── results/                      # Verified JSONs, GPAT-Gold-60 CSV, GPAT-Recall-18 JSONL, local & frontier LLM completions
├── scripts/                      # Public OA reproducer, zero-hand-copy LaTeX (5 tables), vector figs (4 figs), Croissant & HTML builders
├── metadata/                     # MLCommons Croissant 1.0 JSON-LD (11/11 live HTTP-200 / repo assets) + public_oa_sample_manifest.json
├── latex/                        # Official PVLDB Vol. 20 SDS source (strictly 8 pp main body + refs)
├── figma_exports/                # Editable vector SVG plots
├── tests/                        # Automated PVLDB SDS artifact integrity & fail-closed invariant suite (`pytest`)
├── OmniBio_PVLDB2027_Artifact_Dashboard.html  # 100% offline interactive exploration dashboard
├── CMT_SUBMISSION_CHECKLIST.md   # PVLDB Vol. 20 CMT submission metadata & COI checklist
├── README.md
└── REPRODUCIBILITY.md
```
