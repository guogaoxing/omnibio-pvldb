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
  OmniBio: Constraint-Driven Curation, Provenance Lineage, and Progressive Blinding for Scientific Pretraining Data [Scalable Data Science]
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
  > We present OmniBio, a domain-agnostic scientific pretraining curation system uniting five streaming operators with a pluggable physics registry (Sigma_phys), a hybrid DuckDB bucket engine, progressive side-channel coarsening, and a read-only verifier (AdversarialGate). Deployed across V1->V4 on a 14.14M-row (11.65M pair-unique, 16,357-patent) biomolecular lakehouse, OmniBio-Hybrid finishes 14.14M curation in 265.7 s at 3.96 GiB RSS and 2.39 GiB bucket scratch (2.71x faster and 7.8x less temp disk than Steelman DuckDB 6GB's 18.67 GiB sort spill), and upgrades live V3->V4 via exact lineage-backed conflict hydration in 62.3 s total (5.22x same-system speedup incl. registry load; 0 drift and 0/11.65M diffs <= 8.8e-16). It achieves 99.9551% primary attribution, 0 direct leaks across 104.8M wiped cells, and 0.14% non-circular full-patent DER (99.86% P, cold 0.38 s/pat, $0 API; 1.55x higher same-window E2E recall than blind frontier Gemini 4 Neon, whose 0.85% table DER leaves 61.47% E2E DER until wrapped by AdversarialGate). Progressive coarsening (L2b) cuts excess target/lab Re-ID by 78.3%/65.1% at 99.39% ML rho; matched-N curation lifts Antibody rho (+0.1043, p = 8.04e-9), and fine-tuning 15/15 published FMs lifts OmniDisplay-4M (+0.3418 rho, p = 6.10e-5).

---

## 3. Pre-Submission Technical & Ethics Audit Status

- [x] **Single-Blind Author Block:** Verified `Gaoxing Guo` & `Siqi Sun*` (`Research Institute of Intelligent Complex Systems, Fudan University`, Shanghai, China) on Page 1.
- [x] **Strict 8-Page SDS Limit:** Compiled `latex/main.pdf` strictly $\le 8.00$ pages main body (excl. references), `0` Overfull `\hbox`, `0` undefined references/citations, clean Page 1 PVLDB frontmatter block.
- [x] **Live Public GitHub Artifact Repo & Release `v4.0`:** Pushed to `https://github.com/guogaoxing/omnibio-pvldb` with live HTTP-200 50,000-row 100%-OA stratified Parquet sample attached to GitHub Release `v4.0` (0 404s in `metadata/omnibio_v4_croissant.json`; verified via `python scripts/reproduce_public_artifact.py`).
- [x] **DBLP-Verified Bibliography:** All 53 citations in `latex/references.bib` (including 2024–2026 PVLDB Vol. 17–19, PACMMOD/SIGMOD, NeurIPS, ICDE, CIDR) verified against official proceedings/DBLP (corrected `MoDora`, `RetClean`, `TWIX`, `GIDCL`, `LOTUS`, `DocETL`, `Magneto`, `Abacus`, `MOAR`, `OmniTable`, `Data-Juicer 2.0`, `Doc2DB`/`DataMosaic`, `MinPrep`, `LLM-CER`, `BLIP`, `ELEET`, `Lingua Manga`).
- [x] **Frontier LLM Baseline Verification:** `Gemini 4 Neon` (`gemini-4-neon`) confirmed publicly released Nov 18, 2026; 36 strictly blind zero-tool JSON completions archived in `results/exp2c_frontier_llm_completions.jsonl`; scored under identical zero-exemption, zero-blocklist physics rules as all other 10 pipelines (`$2.50/$10.00` parity rate → `$1.14/$2.36` per 1K E2E; `gemini-4-neon` paid rate `$3.00/$15.00` → `$1.65/$3.36` per 1K E2E).
- [x] **Automated Integrity & Fail-Closed Gate:** `python -m pytest -v tests/test_pvldb_artifact_integrity.py` → ALL PASSED (including `NonAlgebraicMergeError` fail-closed & 11.65M value-level exactness checks).
- [ ] **Author-Only Manual Checks on CMT Portal:**
  - Confirm **Conflicts of Interest (COI)** with Fudan University / collaborators (including Prof. Siqi Sun's recent co-authors).
  - Confirm co-author sign-off and institutional data-disclosure acknowledgments before hitting Final Submit.
  - Complete VLDB 2027 CMT AI-assistance / ethics disclosure checkboxes honestly.
