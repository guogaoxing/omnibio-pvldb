# PVLDB Vol. 20 (VLDB 2027) Round 10 CMT Submission Checklist

## 1. Key Dates (PVLDB Vol. 20, Round 10 — Single-Blind)
- **Window Opens:** December 2, 2026 (09:00 UTC+8 / after Dec 1, 2026 17:00 PT Round 9 cutoff)
- **Mandatory Abstract Registration Deadline:** **December 25, 2026 17:00 PT** (**December 26, 2026 09:00 UTC+8**)
- **Full Paper PDF Deadline:** **January 1, 2027 17:00 PT** (**January 2, 2027 09:00 UTC+8**)
- **Expected First-Round Notification:** February 15, 2027
- **VLDB 2027 Conference Inclusion Cutoff:** Accepted into Vol. 20 by July 1, 2027 (Athens, Greece, Aug 23–27, 2027)

---

## 2. Exact Copy-Paste CMT Metadata

- **Track / Paper Category:** `Research Track` → **`Scalable Data Science`**
- **Paper Title (must keep exact suffix in both CMT and PDF):**
  ```text
  OmniBio: Constraint-Driven Curation, Provenance Lineage, and Zero-Leakage Blinding for Scientific Pretraining Data [Scalable Data Science]
  ```
- **Authors & Affiliations (Single-Blind — matches `latex/main.pdf` verbatim):**
  1. **Gaoxing Guo** — Research Institute of Intelligent Complex Systems, Fudan University, Shanghai, China (`22210700110@m.fudan.edu.cn`) — *First Author*
  2. **Siqi Sun*** — Research Institute of Intelligent Complex Systems, Fudan University, Shanghai, China (`siqisun@fudan.edu.cn`) — *Corresponding Author*
- **Public Artifact Repository URL (`\vldbavailabilityurl`):**
  ```text
  https://github.com/guogaoxing/omnibio-pvldb
  ```
- **Plain-Text Abstract (for CMT Abstract Field):**
  > Scientific foundation models require multi-million-row quantitative corpora synthesized from relational dumps, literature, high-throughput screens, and multi-jurisdiction patents. Yet web-scale LLM curation engines and semantic document extractors fail systematically on scientific workloads: syntactic rules miss domain-physics corruption, secondary aggregators erase primary lineage, wide sequence keys trigger out-of-memory cliffs, and mutable identifiers or assay side-channels leak held-out targets.
  >
  > We present OmniBio, a domain-agnostic scientific pretraining curation system uniting five streaming operators with a pluggable physics-constraint registry (Sigma_phys), an out-of-core hybrid DuckDB bucket engine, progressive side-channel coarsening, and a strictly read-only forensic verifier (AdversarialGate). Deployed across V1->V4 on a 14.14M-row (11.65M pair-unique, 16,357-patent) biomolecular lakehouse, OmniBio-Hybrid completes 14.14M curation in 265.7 s at 3.96 GiB peak RSS and 2.39 GiB sequential bucket scratch (2.71x faster and 7.8x less temp disk than Steelman DuckDB 6GB's 18.67 GiB sort spill) and upgrades live V3->V4 in 45.2 s (15.96x faster, 0 drift). It achieves 99.9551% primary attribution, 0 leaks across 104.8M wiped cells, and 0.14% non-circular patent DER (99.86% precision, 231x faster than local Qwen2.5-1.5B and 1,185x faster / 538x lower E2E DER than blind frontier Gemini 4 Neon, whose 0.85% Table DER still leaves 75.35% E2E DER until wrapped by AdversarialGate). Progressive coarsening (L2b) cuts excess target/lab Re-ID by 78.3%/65.1% while retaining 99.39% ML rho, lifting 15/15 published multi-modal foundation models (+0.3418 rho, p = 6.10e-5).

---

## 3. Pre-Submission Technical & Ethics Audit Status

- [x] **Single-Blind Author Block:** Verified `Gaoxing Guo` & `Siqi Sun*` (`Research Institute of Intelligent Complex Systems, Fudan University`, Shanghai, China) on Page 1.
- [x] **Strict 8-Page SDS Limit:** Compiled `latex/main.pdf` strictly $\le 8.00$ pages main body (excl. references), `0` Overfull `\hbox`, `0` undefined references/citations, clean Page 1 PVLDB frontmatter block.
- [x] **Live Public GitHub Artifact Repo:** Pushed to `https://github.com/guogaoxing/omnibio-pvldb` (HTTP 200 verified; contains `omnibio_sys/`, `benchmarks/`, `results/`, `scripts/`, `metadata/omnibio_v4_croissant.json`, `tests/`, `latex/`, `figma_exports/`, offline HTML dashboard).
- [x] **DBLP-Verified Bibliography:** All 53 citations in `latex/references.bib` (including 2024–2026 PVLDB Vol. 17–19, PACMMOD/SIGMOD, NeurIPS, ICDE, CIDR) verified against official proceedings/DBLP (corrected `MoDora`, `RetClean`, `TWIX`, `GIDCL`, `LOTUS`, `DocETL`, `Magneto`, `Abacus`, `MOAR`, `OmniTable`, `Data-Juicer 2.0`, `Doc2DB`/`DataMosaic`, `MinPrep`, `LLM-CER`, `BLIP`, `ELEET`, `Lingua Manga`).
- [x] **Frontier LLM Baseline Verification:** `Gemini 4 Neon` (`gemini-4-neon`) confirmed publicly released Nov 18, 2026; 36 strictly blind zero-tool JSON completions archived in `results/exp2c_frontier_llm_completions.jsonl`; both standard frontier parity rate (`$2.50/$10.00` per 1M → `$1.79/$3.69` per 1K E2E) and `gemini-4-neon` standard paid rate (`$3.00/$15.00` per 1M → `$2.59/$5.26` per 1K E2E) documented in `REPRODUCIBILITY.md`.
- [x] **Automated Integrity Gate:** `python -m pytest -v tests/test_pvldb_artifact_integrity.py` → `30 / 30 PASSED`.
- [ ] **Author-Only Manual Checks on CMT Portal:**
  - Confirm **Conflicts of Interest (COI)** with Fudan University / collaborators (including Prof. Siqi Sun's recent co-authors).
  - Confirm co-author sign-off and institutional data-disclosure acknowledgments before hitting Final Submit.
  - Complete VLDB 2027 CMT AI-assistance / ethics disclosure checkboxes honestly.
