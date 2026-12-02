# OmniBio: Constraint-Driven Curation, Provenance Lineage, and Zero-Leakage Blinding for Scientific Pretraining Data [Scalable Data Science]

**Authors:** Gaoxing Guo (`22210700110@m.fudan.edu.cn`), Siqi Sun* (`siqisun@fudan.edu.cn`, Corresponding Author) — Research Institute of Intelligent Complex Systems, Fudan University, Shanghai, China  
**Target Venue:** Proceedings of the VLDB Endowment (PVLDB), Vol. 20 (VLDB 2027, **`[Scalable Data Science]` Track — strictly 8 pages excl. references**)  
**Artifact URL:** `https://github.com/guogaoxing/omnibio-pvldb`  
*(Note: The prior 12-page Regular Research draft is preserved untouched in `latex/archive_research12p/`.)*

## Overview

**OmniBio** is a domain-agnostic, constraint-driven scientific pretraining data management system demonstrated across four production generations (V1→V4) on a **14,137,416-row (11,647,306 pair-unique)** multi-modal biomolecular lakehouse spanning 6 modalities, 114 datasets, and 16,357 US/EP/CN/WO patents with **99.9551%** primary attribution, **87.8633%** open-access URL coverage, **0** frozen-code drift across V2→V3→V4, **0** leaks across 104.8M wiped cells, **2.39 GiB** sequential bucket scratch (**7.8×** smaller than DuckDB Steelman 6GB's 18.67 GiB external sort spill), **99.86%** non-circular patent precision on `GPAT-Recall-18` (2,747 raw-HTML gold rows; 1,185× faster and 538× lower E2E DER than blind frontier `Gemini 4 Neon`), and **99.39%** ML retention under `L2b` side-channel coarsening.

### Five Formal Streaming Operators (`omnibio_sys/`, 6,623 Core LOC)

| Operator | Implementation | Formal Contract |
| :--- | :--- | :--- |
| 1. `StreamIngestOperator` | `omnibio_sys/operators.py` | Bounded-memory Arrow `iter_batches`, parallel `SmilesCanonicalizerCache`, zero-unpack `.gz`/`.tar.gz` TSV & MySQL `.dmp` streaming |
| 2. `PhysicsExtractOperator` | `omnibio_sys/operators.py` | Pluggable $\Sigma_{\text{phys}}$ (`PhysicsConstraintRegistry`), 2D HTML/CALS colspan recovery, cross-table VH/VL join, SMARTS/isonitrile/2-SH quarantine, LC-MS `[M+H]+` exact-mass balance, thermodynamic parity |
| 3. `ResolveLineageOperator` | `omnibio_sys/operators.py` | Multi-hop primary provenance DAG ($G_{\text{prov}}$) & anti-aggregator/depositor/curator sanitizer |
| 4. `PartitionDedupOperator` | `omnibio_sys/operators.py` | Out-of-core $B{=}16$ BLAKE2b hash partitioning (`bucket_backend="pandas"` or **OmniBio-Hybrid** vectorized `"duckdb"`, 2.39 GiB sequential bucket scratch), 7-tuple `PrecedenceLattice`, cross-family patent dedup, log-space geometric mean |
| 5. `FreezeBlindOperator` | `omnibio_sys/operators.py` | Append-only bijective `TGT_`/`SRC_`/`ORG_`/`DS_`/`OB2P_` codes (`Proposition 1`), `verify_zero_frozen_code_drift`, incremental delta merge, `L1`/`L2a`/`L2b` progressive blinding |
| Gate: `AdversarialGate` | `omnibio_sys/adversarial_gate.py` | Strictly read-only 8-gate forensic verifier blocking commit unless 0 errors (also wraps local & frontier LLMs → `L3`/`F3`, driving frontier Table DER to 0.00% and lifting E2E precision 2.22×–2.83× at $0 extra tokens) |

## Explicit Architectural Scope & Zero-Overlap Statement

1. **Zero Overlap with Metaffity (KDD '26 D&B):** Metaffity is an independent 42,214-complex **3D RCSB PDB atomic-structure benchmark** (mmCIF 3D coordinates, 3D GNN scoring). OmniBio is a **14,137,416-row 1D sequence/SMILES scientific pretraining data curation and lakehouse system** (335× larger, disjoint code, figures, pipelines, and scope).
2. **Architectural Separation from EvoBridge-DPO:** EvoBridge-DPO studies neural preference-optimization architectures. This PVLDB `[Scalable Data Science]` paper focuses strictly on **data systems engineering, formal invariants ($G_{\text{prov}}$, $\mathcal{L}$, $\Sigma_{\text{phys}}$, Proposition 1), Steelman & Hybrid DuckDB scalability, non-circular patent extraction & local/frontier LLM baselines (`GPAT-Recall-18` / 2,747 rows + `GPAT-Gold-60` / 3,636 rows), progressive blinding Pareto (`L0..L3`), and downstream ML quality ablations**.

## Repository Layout

```text
OmniBio_PVLDB2027_Paper/
├── omnibio_sys/                  # Domain-agnostic reference library (6,623 core LOC + 921 selftest)
├── benchmarks/                   # 9 reproducible benchmarks (Exp 1, 1-Steelman, 2, 2B, 2C, 3, 3B, 4, 5)
├── results/                      # Verified JSONs, GPAT-Gold-60 CSV, GPAT-Recall-18 JSONL, local & frontier LLM completions
├── scripts/                      # Zero-hand-copy LaTeX (5 tables), vector figs (4 figs), Croissant & HTML builders
├── metadata/                     # MLCommons Croissant 1.0 JSON-LD (`omnibio_v4_croissant.json`, 11/11 distributions)
├── latex/                        # Official PVLDB Vol. 20 SDS source (strictly 8 pp main body + refs)
│   └── archive_research12p/      # Untouched archived 12-page Regular Research draft
├── figma_exports/                # 6 Figma-native editable vector SVG artboards & plots
├── tests/                        # 30-test automated PVLDB SDS artifact integrity suite (`pytest`)
├── OmniBio_PVLDB2027_Artifact_Dashboard.html  # 100% offline interactive exploration dashboard
├── CMT_SUBMISSION_CHECKLIST.md   # PVLDB Vol. 20 Round 10 CMT submission metadata & COI checklist
├── README.md
└── REPRODUCIBILITY.md
```

## Quick Start

```bash
# 1. Verify all 5 operators (incl. Hybrid DuckDB parity) + AdversarialGate
python -m omnibio_sys.selftest

# 2. Regenerate all 5 SDS LaTeX tables, 4 vector figures, Croissant 1.0 manifest, and offline dashboard
python scripts/generate_pvldb_tables.py
python scripts/generate_pvldb_figures.py
python scripts/build_croissant_and_artifact_manifest.py
python scripts/build_pvldb_dashboard.py

# 3. Compile official PVLDB Vol. 20 [Scalable Data Science] PDF (strictly 8 pp excl. references)
cd latex && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
