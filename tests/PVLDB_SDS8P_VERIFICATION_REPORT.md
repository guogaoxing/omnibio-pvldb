# OmniBio PVLDB Vol. 20 `[Scalable Data Science]` — Adversarial QA & Verification Report

**Target Venue:** PVLDB Vol. 20 (VLDB 2027), **`[Scalable Data Science]` Track (STRICT $\le 8$-page main body excluding references)**  
**Final Verdict:** **`PASS` (`31 / 31` automated tests passed in `5.09 s`, `0` failures, `0` Overfull `\hbox`, `< 8.00`-page main body with `REFERENCES` starting on Page 8, `0` undefined refs/cites, `0` Type3 fonts, `0` `pyflakes` undefined names, `0` hardcoded local paths)**

## Hard-Gate Scorecard

| Hard Gate | Scope | Tests | Status | Key Verified Evidence |
| :--- | :--- | :---: | :---: | :--- |
| **Gate 1** | `omnibio_sys` (7,114 core LOC), Hybrid DuckDB & Fail-Closed Incremental Exactness | `9 / 9` | **PASS** | DuckDB vs. Pandas 44-col parity + fail-closed `NonAlgebraicMergeError` on summary-only re-aggregation + exact `10.0000 nM` mixed-tier merge under lineage hydration (`base_unified_parquet`) on both DuckDB & Pandas |
| **Gate 2** | All 12 Result Files & Live Disk Parity | `6 / 6` | **PASS** | Live 14.14M V3→V4 exact lineage hydration (`62.3s` total vs. `325.0s` fresh full rebuild = `5.22×` same-system, `0/11.65M` value diffs $\le 8.8\times 10^{-16}$), 4-wave/OOO exactness, 1M conflict crossover (`6.18× → 1.09×`), zero-exemption/zero-blocklist Exp 2 (`B5` cold `0.38 s/pat`, `99.86%` full P, `1.55×` same-window E2E R over `F1/F3`; `F3` `0.00%` automated-gate E2E DER with `3/136` `US20260184687A1` LC-MS note), strictly matched-$N$ Exp 4A (`Antibody N=3,470`: `+0.1043 ρ`, `p=8.04e-9`) |
| **Gate 3** | Zero Hand-Copy Tables & Manuscript Parity | `6 / 6` | **PASS** | All 5 LaTeX tables + `latex/main.tex` dynamically verified against JSONs; `0` stale overclaimed figures (`1,185×`, `15.96×`, `45.2s`, `75.35%`, `Zero-Leakage Blinding`) |
| **Gate 4** | PVLDB Vol. 20 SDS Format & Strict $\le 8$p Limit | `5 / 5` | **PASS** | `Progressive Blinding` title ending with `[Scalable Data Science]`, `< 8.00`-page main body (`REFERENCES` starts on Page 8), `0` Overfull `\hbox`, `0` undefined refs/cites, clean Page 1 Col 1 fit |
| **Gate 5** | Offline Dashboard & Croissant 1.0 (Live HTTP-200 Release `v4.0`) | `2 / 2` | **PASS** | `0` external CDN links in dashboard; `11 / 11` SHA-256-verified Croissant distributions (4 live Release `v4.0` 50K OA sample Parquets + 7 repo files; `0` stale `/releases/v4/` 404 URLs) + full 2.67 GB corpus checksums archived under `omnibio:fullCorpusChecksums` |
| **Gate 6** | Zero-Overlap & Sibling Integrity | `2 / 2` | **PASS** | Zero modifications to sibling production directories; zero proprietary SJTU / 743-VHH / 16-Target tokens anywhere |
| **Gate 7** | Reviewer-Bar & Public Reproducibility | `1 / 1` | **PASS** | Standalone `scripts/reproduce_public_artifact.py`, `metadata/public_oa_sample_manifest.json`, zero `pyflakes` undefined names, zero hardcoded paths |

## Reproduction Command

```bash
python -m pytest -v OmniBio_PVLDB2027_Paper/tests/test_pvldb_artifact_integrity.py
python scripts/reproduce_public_artifact.py
```
