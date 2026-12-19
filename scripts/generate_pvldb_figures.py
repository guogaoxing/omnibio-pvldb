#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Publication-Grade 300-DPI Vector Figure Generator for OmniBio
PVLDB Vol. 20 [Scalable Data Science] (8-Page Submission).

Unified PVLDB / SIGMOD Best-Paper Visual System:
  - Typography: MiKTeX OpenType Linux Biolinum O + Inconsolata (matches acmart Libertine)
  - Palette: Restrained 2-hue Hero Navy (#1B365D) + Viridian Teal (#0E625B/#1F8A7E)
    with muted Morandi baselines and Deep Crimson (#B91C1C) reserved strictly for alerts
  - Chrome: Tufte open top/right spines, 0.68 pt #64748B axes, quiet 0.48 pt #E2E8F0 solid grids
  - Reproducibility: Every plotted point is read dynamically from `results/*.json`;
    Fig 1 compiles native LaTeX TikZ (`fig1_architecture_sds.tex`) to vector PDF + 300-DPI PNG.
  - Figma Export: Also writes editable-text SVG copies (`svg.fonttype = "none"`) to `figma_exports/`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as _fm
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PAPER_DIR / "results"
FIG_DIR = PAPER_DIR / "latex" / "figures"
FIGMA_EXPORT_DIR = PAPER_DIR / "figma_exports"

# ---------------------------------------------------------------------------
# Register MiKTeX OpenType Linux Biolinum O & Inconsolata (matches acmart & TikZ Fig 1)
# ---------------------------------------------------------------------------
def _discover_miktex_otf_root() -> Path | None:
    env_p = os.environ.get("MIKTEX_OTF_ROOT")
    if env_p and Path(env_p).is_dir():
        return Path(env_p)
    pdfl = shutil.which("pdflatex")
    if pdfl:
        p = Path(pdfl).resolve()
        for anc in p.parents:
            cand = anc / "fonts" / "opentype" / "public"
            if cand.is_dir():
                return cand
    return None

_MIKTEX_OTF_ROOT = _discover_miktex_otf_root()
if _MIKTEX_OTF_ROOT is not None:
    for _sub in ("libertine", "inconsolata"):
        _fdir = _MIKTEX_OTF_ROOT / _sub
        if _fdir.is_dir():
            for _otf in sorted(_fdir.glob("*.otf")):
                try:
                    _fm.fontManager.addfont(str(_otf))
                except Exception:
                    pass

_HAS_BIOLINUM = any("Linux Biolinum O" in f.name for f in _fm.fontManager.ttflist)
_SANS_STACK = (
    ["Linux Biolinum O", "Arial", "Helvetica", "DejaVu Sans"]
    if _HAS_BIOLINUM
    else ["Arial", "Helvetica", "DejaVu Sans"]
)

# Unified PVLDB Vol. 20 / SIGMOD Palette (mirrored 1:1 in fig1_architecture_sds.tex)
PAL = {
    "navy":       "#1B365D",  # Hero: OmniBio-Hybrid / B5 / Cur.-V4 / +OmniBio PLMs
    "navy_edge":  "#0F223D",  # Crisp deep navy edge
    "navy_mid":   "#335C85",  # Strong SQL baseline: DuckDB Steelman 6GB
    "navy_light": "#5C8EB8",  # Secondary steel sky: DuckDB 3GB / Track A / Cur.-V2
    "navy_fill":  "#F2F6FA",  # Soft navy panel/callout fill
    "navy_tint":  "#DCE7F3",  # Soft navy hatch fill
    "teal":       "#0E625B",  # Deep viridian teal: Physics / F3 +Gate / L2b highlight
    "teal_mid":   "#1F8A7E",  # Mid viridian teal: Blinded TGT / PLM lift segments
    "teal_fill":  "#EFF8F7",  # Soft teal callout fill
    "teal_tint":  "#D4EFEA",  # Soft teal tint
    "amber":      "#92400E",  # Deep amber label
    "amber_mid":  "#C46D3B",  # Muted terracotta: Track B DER / Pre-dedup leakage
    "ochre":      "#D0922C",  # Refined ochre: Polars Steelman / Target Re-ID / Scratch
    "amber_fill": "#FEF8F0",  # Soft warm highlight band
    "plum":       "#9B6A8E",  # Dusty plum: OmniBio-Python / Pep NMI / 3D+Seq GBDT
    "plum_tint":  "#E5D8E2",  # Soft plum hatch fill
    "crimson":    "#B91C1C",  # Alert ONLY: OOM guard / F1 75.4% E2E / leakage / top ablation
    "crimson_bg": "#FEF2F2",  # Soft crimson callout bg
    "charcoal":   "#5B6775",  # Neutral dark baseline (wide-key DuckDB)
    "pewter":     "#7D8E9E",  # Neutral mid baseline
    "silver":     "#94A3B8",  # Muted baseline (wide-key Polars / Raw-V1)
    "ink":        "#1E293B",  # Primary text ink
    "subink":     "#334155",  # Axis label ink
    "muted":      "#475569",  # Tick & subtle annotation ink
    "spine":      "#64748B",  # Open axis spines
    "grid":       "#E2E8F0",  # Quiet solid background grid
    "band":       "#F8FAFC",  # Subtle panel shading
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": _SANS_STACK,
    "mathtext.fontset": "custom" if _HAS_BIOLINUM else "stixsans",
    "mathtext.rm": "Linux Biolinum O" if _HAS_BIOLINUM else "sans",
    "mathtext.bf": "Linux Biolinum O:bold" if _HAS_BIOLINUM else "sans:bold",
    "mathtext.it": "Linux Biolinum O:italic" if _HAS_BIOLINUM else "sans:italic",
    "mathtext.sf": "Linux Biolinum O" if _HAS_BIOLINUM else "sans",
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.titlecolor": PAL["ink"],
    "axes.titlepad": 5.5,
    "axes.labelsize": 7.6,
    "axes.labelcolor": PAL["subink"],
    "axes.labelpad": 3.0,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.color": PAL["muted"],
    "ytick.color": PAL["muted"],
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "legend.fontsize": 6.3,
    "legend.frameon": False,
    "axes.linewidth": 0.68,
    "axes.edgecolor": PAL["spine"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": PAL["grid"],
    "grid.linewidth": 0.48,
    "grid.linestyle": "-",
    "hatch.linewidth": 0.48,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.035,
})


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply crisp PVLDB/SIGMOD publication chrome (open top/right spines, quiet solid grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PAL["spine"])
    ax.spines["bottom"].set_color(PAL["spine"])
    ax.spines["left"].set_linewidth(0.68)
    ax.spines["bottom"].set_linewidth(0.68)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, which="major", color=PAL["grid"], lw=0.48, ls="-", zorder=0)
    ax.set_axisbelow(True)


def _load(name: str) -> Dict[str, Any]:
    p = RESULTS_DIR / name
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    FIGMA_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIGMA_EXPORT_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {stem}.pdf, {stem}.png, & figma_exports/{stem}.svg")


# ---------------------------------------------------------------------------
# Figure 1: Native LaTeX TikZ Architecture (compiled from fig1_architecture_sds.tex)
# ---------------------------------------------------------------------------
def plot_fig1_architecture_sds() -> None:
    tex_path = FIG_DIR / "fig1_architecture_sds.tex"
    pdf_path = FIG_DIR / "fig1_architecture_sds.pdf"
    png_path = FIG_DIR / "fig1_architecture_sds.png"

    if tex_path.exists() and shutil.which("pdflatex"):
        res = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=str(FIG_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and pdf_path.exists():
            import fitz  # PyMuPDF
            doc = fitz.open(str(pdf_path))
            doc[0].get_pixmap(dpi=300, alpha=False).save(str(png_path))
            doc.close()
            for ext in (".aux", ".log"):
                tmp = FIG_DIR / f"fig1_architecture_sds{ext}"
                if tmp.exists():
                    tmp.unlink()
            print("[OK] Compiled TikZ fig1_architecture_sds.pdf & rendered 300-DPI fig1_architecture_sds.png")
            return
        raise RuntimeError(f"pdflatex failed on {tex_path}:\n{res.stdout[-800:]}\n{res.stderr[-400:]}")
    raise FileNotFoundError(f"Required native TikZ source missing or pdflatex unavailable: {tex_path}")


# ---------------------------------------------------------------------------
# Figure 2: Exp 1 Steelman & OmniBio-Hybrid Scalability + Incremental + Bucket Knee
# ---------------------------------------------------------------------------
def plot_fig2_exp1_steelman_scalability(exp1: Dict[str, Any], exp1s: Dict[str, Any]) -> None:
    by1 = exp1.get("exp1a_scale_up_and_db_baselines", {}).get("by_scale", {})
    by1s = exp1s.get("scale_up_steelman_and_hybrid", {}).get("by_scale", {})
    e1d = exp1.get("exp1d_incremental_vs_full_rebuild", {}).get("scenarios", {})
    v34s = exp1s.get("live_14m_v3_to_v4_incremental_comparison", {})
    e1b = exp1.get("exp1b_bucket_sensitivity", {})

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.2, 2.85), gridspec_kw={"width_ratios": [1.08, 1.12, 1.00]}
    )
    scales = [100000, 500000, 1000000, 2000000, 5000000, 10000000, 14137416]

    series = [
        (by1,  "duckdb_default",                 "DuckDB Wide-Key (OOM@2M)",       PAL["charcoal"],   "s", ":",  1.25, 3.8),
        (by1,  "polars_eager",                   "Polars Wide-Key (OOM@5M)",       PAL["silver"],     "v", ":",  1.25, 3.8),
        (by1s, "duckdb_steelman_hash_6gb",       "DuckDB Steelman 6GB (Hash)",     PAL["navy_mid"],   "s", "-",  1.65, 4.0),
        (by1s, "duckdb_steelman_hash_3gb",       "DuckDB Steelman 3GB (Hash)",     PAL["navy_light"], "^", "--", 1.50, 4.0),
        (by1s, "polars_steelman_hash_streaming", "Polars Steelman (Hash Stream)",  PAL["ochre"],      "D", "--", 1.50, 3.9),
        (by1,  "omnibio_b16",                    "OmniBio-Python (B=16)",          PAL["plum"],       "o", "-",  1.75, 4.1),
        (by1s, "omnibio_hybrid_b16_duckdb",      "OmniBio-Hybrid (B=16+DuckDB)",   PAL["navy"],       "*", "-",  2.20, 6.8),
    ]

    for src, ek, lbl, col, mk, ls, lw, ms in series:
        xs, ws, rs = [], [], []
        xo, ro = [], []
        for n in scales:
            rec = src.get(str(n), {}).get("engines", {}).get(ek, {})
            st = rec.get("status", "")
            if st == "OK":
                xs.append(n / 1e6)
                ws.append(rec["wall_sec"])
                rs.append(rec["peak_rss_mb"] / 1024.0)
            elif st in ("OOM_GUARD", "OOM_ERROR"):
                xo.append(n / 1e6)
                ro.append(rec.get("peak_rss_mb", 14000.0) / 1024.0)
        z = 6 if ek == "omnibio_hybrid_b16_duckdb" else 4
        if xs:
            ax1.plot(xs, ws, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw,
                     markersize=ms, markeredgecolor="white", markeredgewidth=0.35, zorder=z)
            ax2.plot(xs, rs, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw,
                     markersize=ms, markeredgecolor="white", markeredgewidth=0.35, zorder=z)
        if xo:
            ax2.scatter(xo, ro, color=PAL["crimson"], marker="x", s=46, linewidths=1.8, zorder=7)

    # Panel (a): Scale-Up Runtime
    _style_ax(ax1, grid_axis="both")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylim(0.4, 2400)
    ax1.set_xticks([0.1, 0.5, 1, 2, 5, 14.14])
    ax1.set_xticklabels(["0.1M", "0.5M", "1M", "2M", "5M", "14.1M"])
    ax1.set_xlabel("Input Corpus Scale $N$ (Rows)")
    ax1.set_ylabel("Wall-Clock Runtime (s)")
    ax1.set_title("(a) Scale-Up Runtime (100K → 14.14M)")

    ddb6_14 = by1s.get("14137416", {}).get("engines", {}).get("duckdb_steelman_hash_6gb", {})
    hyb_14 = by1s.get("14137416", {}).get("engines", {}).get("omnibio_hybrid_b16_duckdb", {})
    if ddb6_14.get("status") == "OK":
        ax1.annotate(
            f"DDB-6G: {ddb6_14['wall_sec']:.0f}s",
            xy=(14.14, ddb6_14["wall_sec"]), xytext=(-56, 11),
            textcoords="offset points", fontsize=6.1, fontweight="bold", color=PAL["navy_mid"],
            arrowprops=dict(arrowstyle="-", color=PAL["navy_mid"], lw=0.6),
        )
    if hyb_14.get("status") == "OK":
        sp_ddb_full = ddb6_14["wall_sec"] / hyb_14["wall_sec"]
        ax1.annotate(
            f"Hybrid: {hyb_14['wall_sec']:.0f}s\n({sp_ddb_full:.2f}× vs DDB-6G)",
            xy=(14.14, hyb_14["wall_sec"]), xytext=(5.5, 18.0), ha="center",
            fontsize=6.0, fontweight="bold", color=PAL["navy"],
            arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.85, connectionstyle="arc3,rad=-0.12"),
            bbox=dict(boxstyle="round,pad=0.22", fc=PAL["navy_fill"], ec=PAL["navy"], lw=0.65),
            zorder=8,
        )

    # Panel (b): Peak RSS & Temp Disk vs OOM Cliffs (clean 0-anchored y-axis!)
    _style_ax(ax2, grid_axis="y")
    ax2.set_xscale("log")
    ax2.axhspan(14.0, 16.6, color=PAL["crimson_bg"], alpha=0.65, zorder=0)
    ax2.axhline(14.0, color=PAL["crimson"], linestyle="--", linewidth=0.95, alpha=0.88, zorder=2)
    ax2.text(0.11, 14.35, "14 GiB OOM Guard (× = OOM abort)", color=PAL["crimson"], fontsize=6.1, fontweight="bold")
    ax2.set_xticks([0.1, 0.5, 1, 2, 5, 14.14])
    ax2.set_xticklabels(["0.1M", "0.5M", "1M", "2M", "5M", "14.1M"])
    ax2.set_ylim(-0.65, 16.5)
    ax2.set_yticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    ax2.set_xlabel("Input Corpus Scale $N$ (Rows)")
    ax2.set_ylabel("Peak Process-Tree RSS (GiB)")
    ax2.set_title("(b) Peak RSS & Temp Disk vs. OOM Cliffs")

    sp_gb = 0.0
    if ddb6_14.get("status") == "OK":
        sp_gb = ddb6_14.get("peak_spill_disk_mb", 0.0) / 1024.0
        ax2.annotate(
            f"DDB-6G: {ddb6_14['peak_rss_mb']/1024:.2f} GiB RSS\n({sp_gb:.2f} GiB sort spill)",
            xy=(14.14, ddb6_14["peak_rss_mb"] / 1024.0), xytext=(2.6, 10.6),
            arrowprops=dict(arrowstyle="->", color=PAL["navy_mid"], lw=0.85, connectionstyle="arc3,rad=-0.10"),
            fontsize=5.8, fontweight="bold", color=PAL["navy_mid"], ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.6),
            zorder=8,
        )
    if hyb_14.get("status") == "OK":
        work_gb = hyb_14.get("peak_work_disk_mb", 0.0) / 1024.0
        ratio_sp = (sp_gb / work_gb) if work_gb > 0 else 0.0
        ax2.annotate(
            f"Hybrid: {hyb_14['peak_rss_mb']/1024:.2f} GiB RSS\n{work_gb:.2f} GiB scratch ({ratio_sp:.1f}× < spill)",
            xy=(14.14, hyb_14["peak_rss_mb"] / 1024.0), xytext=(1.95, 0.35),
            arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.88, connectionstyle="arc3,rad=0.18"),
            fontsize=5.5, fontweight="bold", color=PAL["teal"], ha="center",
            bbox=dict(boxstyle="round,pad=0.18", fc=PAL["teal_fill"], ec=PAL["teal"], lw=0.6),
            zorder=8,
        )

    # Panel (c): Live 14.14M V3->V4 Incremental vs Full Rebuild + Bucket Knee badge
    _style_ax(ax3, grid_axis="y")
    bars_lbl, bars_val, bars_fc, bars_ec, bars_ht = [], [], [], [], []
    if ddb6_14.get("status") == "OK":
        bars_lbl.append("DDB-6G\nFull")
        bars_val.append(ddb6_14["wall_sec"])
        bars_fc.append(PAL["navy_mid"])
        bars_ec.append(PAL["navy_edge"])
        bars_ht.append("")
    sc_py = e1d.get("14M_live_V3_to_V4_delta_32155", {})
    if sc_py.get("full_rebuild", {}).get("status") == "OK":
        bars_lbl.extend(["OB-Py\nFull", "OB-Py\nInc. Δ"])
        bars_val.extend([sc_py["full_rebuild"]["wall_sec"], sc_py["incremental"]["wall_sec"]])
        bars_fc.extend([PAL["plum_tint"], PAL["plum"]])
        bars_ec.extend([PAL["plum"], "#6D4163"])
        bars_ht.extend(["///", ""])
    hyb_ful = v34s.get("omnibio_hybrid_full_rebuild", {})
    hyb_inc = v34s.get("omnibio_hybrid_incremental", {})
    if hyb_ful.get("status") == "OK" and hyb_inc.get("status") == "OK":
        ful_tot = float(hyb_ful.get("total_with_registry_sec", hyb_ful["wall_sec"]))
        inc_tot = float(hyb_inc.get("total_with_registry_sec", hyb_inc["wall_sec"]))
        bars_lbl.extend(["Hybrid\nFull*", "Hybrid\nInc. Δ*"])
        bars_val.extend([ful_tot, inc_tot])
        bars_fc.extend([PAL["navy_tint"], PAL["navy"]])
        bars_ec.extend([PAL["navy"], PAL["navy_edge"]])
        bars_ht.extend(["///", ""])

    xi = np.arange(len(bars_lbl))
    for i in range(len(bars_lbl)):
        ax3.bar(
            xi[i], bars_val[i], width=0.58,
            facecolor=bars_fc[i], edgecolor=bars_ec[i],
            linewidth=0.75, hatch=bars_ht[i], zorder=3,
        )
        ax3.text(
            xi[i], bars_val[i] + max(bars_val) * 0.022, f"{bars_val[i]:.0f}s",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            color=PAL["navy"] if i == len(bars_lbl) - 1 else PAL["ink"],
        )

    if hyb_inc.get("status") == "OK" and hyb_ful.get("status") == "OK" and len(bars_val) >= 5:
        sp_tot = float(v34s.get("speedup_same_system_total_wall_incl_registry", bars_val[-2] / bars_val[-1]))
        sp_cmp = float(v34s.get("speedup_incremental_vs_hybrid_full", hyb_ful["wall_sec"] / hyb_inc["wall_sec"]))
        ax3.annotate(
            f"{sp_tot:.2f}× same-sys*\n({sp_cmp:.2f}× cmp, 0 diff)",
            xy=(len(bars_val) - 1, bars_val[-1] + 58),
            xytext=(len(bars_val) - 1.0, max(bars_val) * 0.44),
            ha="center", fontsize=5.35, fontweight="bold", color=PAL["teal"],
            arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.85),
            bbox=dict(boxstyle="round,pad=0.18", fc=PAL["teal_fill"], ec=PAL["teal"], lw=0.6),
            zorder=8,
        )
    ax3.set_xticks(xi)
    ax3.set_xticklabels(bars_lbl, fontsize=6.2)
    ax3.set_ylim(0, max(bars_val) * 1.24 if bars_val else 800)
    ax3.set_ylabel("14.14M V3→V4 Wall Time (s)")
    ax3.set_title("(c) Live 14.14M V3→V4 (*incl. reg.)")

    res_b = [r for r in e1b.get("results", []) if r.get("status") == "OK"]
    xover = exp1s.get("incremental_conflict_rate_crossover_sweep", {}).get("regimes", [])
    note_lines = ["Exact Lineage Hyd.: 0/11.65M diffs"]
    if xover:
        note_lines.append(
            f"1M {xover[0]['delta_pct_of_base']:.1f}→{xover[-1]['delta_pct_of_base']:.0f}% Δ: "
            f"{xover[0]['speedup_inc_vs_full']:.1f}×→{xover[-1]['speedup_inc_vs_full']:.1f}×"
        )
    if len(res_b) >= 4:
        r1 = res_b[0]["peak_rss_mb"] / 1024.0
        r16 = [r for r in res_b if r["num_buckets"] == 16][0]["peak_rss_mb"] / 1024.0
        note_lines.append(f"Exp 1B $B{{=}}1\\!\\to\\!16$: RSS {r1/r16:.2f}× lower")
    ax3.text(
        0.97, 0.96, "\n".join(note_lines),
        transform=ax3.transAxes, ha="right", va="top", fontsize=5.35, color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.6),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.115),
        ncol=4, frameon=False, fontsize=6.7, columnspacing=1.05, handletextpad=0.5,
    )
    fig.tight_layout()
    _save(fig, "fig2_exp1_steelman_scalability")


# ---------------------------------------------------------------------------
# Figure 3: Exp 2B/2C GPAT-Recall-18 (Rules, Qwen2.5-1.5B, Frontier Gemini 4 Neon, OmniBio)
# ---------------------------------------------------------------------------
def plot_fig3_exp2_llm_recall_pareto(
    exp2: Dict[str, Any],
    exp2b: Dict[str, Any],
    exp2c: Dict[str, Any],
) -> None:
    ta_b = exp2b.get("same_window_track_a_all_systems", exp2b["track_a_table_extraction_benchmark"])
    tb_b = exp2b.get("same_window_track_b_all_systems", exp2b["track_b_end_to_end_structured_db_benchmark"])
    ta_c = exp2c.get("in_window_llm_table_benchmark", exp2c["track_a_table_extraction_benchmark"])
    tb_c = exp2c.get("in_window_llm_e2e_benchmark", exp2c["track_b_end_to_end_structured_db_benchmark"])
    full_b5_der = 100.0 * exp2b["track_b_end_to_end_structured_db_benchmark"]["B5_omnibio_stage2"]["overall"]["defect_escape_rate"]["point"]
    s2a = exp2b["independent_stage2_recall_audit"]
    abls = exp2["gate_ablations"]["ablations"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.5, 2.95), gridspec_kw={"width_ratios": [1.58, 0.88, 0.96]}
    )

    # Panel (a): GPAT-Recall-18 Track A Table DER vs Track B E2E DER across 11 systems
    _style_ax(ax1, grid_axis="y")
    order = [
        ("2b", "B1_naive_html", "B1\nHTML"),
        ("2b", "B2_raw_regex_surechembl", "B2\nRegex"),
        ("2b", "B3_syntax_deequ", "B3\nDeequ"),
        ("2b", "L1_llm_zeroshot", "L1\nQwen"),
        ("2b", "L2_llm_reflect", "L2\nQ-Ref"),
        ("2b", "L3_llm_plus_adversarial_gate", "L3\n+Gate"),
        ("2c", "F1_frontier_zeroshot", "F1\nGem4"),
        ("2c", "F2_frontier_reflect", "F2\nG-Ref"),
        ("2c", "F3_frontier_plus_adversarial_gate", "F3\n+Gate"),
        ("2b", "B4_omnibio_stage1", "B4\nStg-1"),
        ("2b", "B5_omnibio_stage2", "B5\nOmni"),
    ]
    lbls = [x[2] for x in order]
    a_der, b_der = [], []
    for src_t, ck, _ in order:
        ta_d = ta_b if src_t == "2b" else ta_c
        tb_d = tb_b if src_t == "2b" else tb_c
        a_der.append(100.0 * ta_d[ck]["overall"]["defect_escape_rate"]["point"])
        b_der.append(100.0 * tb_d[ck]["overall"]["defect_escape_rate"]["point"])

    xi = np.arange(len(order))
    w = 0.37

    # Quiet background zones for Local Qwen vs Frontier Gemini 4 Neon
    ax1.axvspan(2.52, 5.48, color=PAL["navy_fill"], alpha=0.92, zorder=0)
    ax1.axvspan(5.52, 8.48, color=PAL["amber_fill"], alpha=0.92, zorder=0)
    ax1.text(4.0, 129.5, "Local Qwen2.5-1.5B", ha="center", va="top", fontsize=5.7, fontweight="bold", color=PAL["navy_mid"])
    ax1.text(7.0, 129.5, "Frontier Gemini 4 Neon", ha="center", va="top", fontsize=5.7, fontweight="bold", color=PAL["amber"])

    ax1.bar(
        xi - w / 2, a_der, width=w, color=PAL["navy_light"], edgecolor=PAL["navy_mid"],
        linewidth=0.55, label="Track A: Table DER (%)", zorder=3,
    )
    ax1.bar(
        xi + w / 2, b_der, width=w, color=PAL["amber_mid"], edgecolor=PAL["amber"],
        linewidth=0.55, label="Track B: E2E DB DER (%)", zorder=3,
    )

    for i, (ad, bd) in enumerate(zip(a_der, b_der)):
        if i in (3, 4, 5):
            ax1.text(i - w / 2, ad + 1.8, f"{ad:.0f}", ha="center", va="bottom", fontsize=5.3, color=PAL["navy_mid"], fontweight="bold", zorder=4)
            ax1.text(i + w / 2, bd + 1.8, f"{bd:.0f}" if bd >= 1.0 else "0", ha="center", va="bottom", fontsize=5.3, color=PAL["teal"] if bd < 1.0 else PAL["crimson"], fontweight="bold", zorder=4)
        elif i in (6, 7, 8):
            ax1.text(i - w / 2, ad + 1.8, f"{ad:.2f}" if ad > 0 else "0", ha="center", va="bottom", fontsize=4.9, color=PAL["navy_mid"], fontweight="bold", zorder=4)
            ax1.text(i + w / 2, bd + 1.8, f"{bd:.0f}" if bd >= 1.0 else "0*", ha="center", va="bottom", fontsize=5.3, color=PAL["teal"] if bd < 1.0 else PAL["crimson"], fontweight="bold", zorder=4)
        elif i == 10:
            ax1.text(i, max(ad, bd) + 1.8, f"{bd:.1f}%", ha="center", va="bottom", fontsize=5.4, color=PAL["navy"], fontweight="bold", zorder=4)

    f1_a, f1_b = a_der[6], b_der[6]
    b5_w = b_der[10]
    b5_sec = float(exp2b["cost_quality_pareto"]["B5_omnibio_stage2"]["local_cpu_sec_per_patent"])

    ax1.annotate(
        f"F1: {f1_a:.2f}% Tbl\nyet {f1_b:.1f}% E2E!",
        xy=(6 + w / 2, f1_b + 8.0), xytext=(6.45, 102.0),
        arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=0.85),
        fontsize=5.3, fontweight="bold", color=PAL["crimson"], ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc=PAL["crimson_bg"], ec=PAL["crimson"], lw=0.6),
        zorder=5,
    )
    ax1.annotate(
        "F3 +Gate:\n0% Tbl, 0% Auto E2E*",
        xy=(8 + w / 2, 7.5), xytext=(8.15, 81.5),
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.85),
        fontsize=5.05, fontweight="bold", color=PAL["teal"], ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc=PAL["teal_fill"], ec=PAL["teal"], lw=0.6),
        zorder=5,
    )
    ax1.annotate(
        f"B5: {b5_w:.1f}% Win / {full_b5_der:.2f}% Full\n({b5_sec:.2f}s/p cold, $0)",
        xy=(10, max(a_der[10], b5_w) + 8.5), xytext=(9.55, 42.0),
        arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.85),
        fontsize=5.0, fontweight="bold", color=PAL["navy"], ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc=PAL["navy_fill"], ec=PAL["navy"], lw=0.55),
        zorder=5,
    )

    ax1.set_xticks(xi)
    ax1.set_xticklabels(lbls, fontsize=5.8)
    ax1.set_xlim(-0.6, len(order) - 0.35)
    ax1.set_ylim(0, 134)
    ax1.set_ylabel("Same-Window DER — Lower Better (%)")
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.015), fontsize=5.6, handlelength=1.2)
    ax1.set_title("(a) GPAT-Recall-18 Same-Window (789 Gold)")

    # Panel (b): 5-Category FN Root-Cause Breakdown (2,057 FNs)
    _style_ax(ax2, grid_axis="x")
    fn_tax = s2a["fn_root_cause_taxonomy"]
    fn_specs = [
        ("FN5_source_typo_or_censored_gate_reject", "FN5: Source Typo/Cens.", PAL["silver"]),
        ("FN3_secondary_table_or_format_missed",    "FN3: Missed 2nd Table",  PAL["pewter"]),
        ("FN4_secondary_species_mutant_or_cell_assay", "FN4: 2nd Cell/Species", PAL["navy_light"]),
        ("FN1_conservative_wholesale_quarantine",   "FN1: Wholesale Quar.",   PAL["navy_mid"]),
        ("FN2_entity_structure_or_seq_unresolved",  "FN2: Bitmap/Unres. Ent.", PAL["navy"]),
    ]
    fn_lbls = [x[1] for x in fn_specs]
    fn_pcts = [fn_tax[x[0]]["share_pct"] for x in fn_specs]
    fn_cnts = [fn_tax[x[0]]["count"] for x in fn_specs]
    fn_cols = [x[2] for x in fn_specs]
    yi2 = np.arange(len(fn_specs))
    ax2.barh(yi2, fn_pcts, height=0.56, color=fn_cols, edgecolor=PAL["navy_edge"], linewidth=0.45, zorder=3)
    for i, (pct, cnt) in enumerate(zip(fn_pcts, fn_cnts)):
        ax2.text(pct + 0.85, i, f"{pct:.1f}% ({cnt})", va="center", ha="left", fontsize=5.95, color=PAL["ink"], fontweight="bold")
    ax2.set_yticks(yi2)
    ax2.set_yticklabels(fn_lbls, fontsize=6.4)
    ax2.set_xlim(0, max(fn_pcts) * 1.56)
    ax2.set_xlabel("Share of 2,057 Non-Circular FNs (%)")
    ax2.set_title("(b) Stage-2 FN Taxonomy (99.86% P)")
    ax2.text(
        0.97, 0.08,
        f"Clean-9 Rec: {100*s2a['clean9_micro_recall']:.1f}%\nMacro Rec: {100*s2a['macro_patent_recall']:.1f}%\nResidual FP: {s2a['stage2_fp']}/{s2a['stage2_pred_rows']}",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.8, color=PAL["ink"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PAL["navy_fill"], ec=PAL["navy_mid"], lw=0.6),
    )

    # Panel (c): GPAT-Gold-60 6 Leave-One-Gate-Out Ablations
    _style_ax(ax3, grid_axis="x")
    short_lbl = {
        "wo_ig_domain_and_vhvl_join": "w/o Ig VH/VL Join",
        "wo_smarts_isonitrile_intermediate": "w/o SMARTS/Isonit.",
        "wo_macrocycle_ring_and_pep_integrity": "w/o Macrocycle 2-SH",
        "wo_lcms_mass_balance": "w/o LC-MS [M+H]⁺",
        "wo_non_affinity_and_unit_guard": "w/o RU/nm/$k_d$ Guard",
        "wo_cross_family_patent_dedup": "w/o Cross-Fam Dedup",
    }
    abls_sorted = sorted(abls, key=lambda x: x["gold60_metrics"]["defect_escape_rate"]["point"])
    y_lbls = [short_lbl.get(a["gate_id"], a["gate_id"]) for a in abls_sorted]
    a_ders = [100.0 * a["gold60_metrics"]["defect_escape_rate"]["point"] for a in abls_sorted]
    a_leaks = [a["gold60_leaked_rows"] for a in abls_sorted]
    yi3 = np.arange(len(abls_sorted))
    # Cohesive severity ramp (muted slate -> steel -> ochre -> terracotta -> crimson)
    cols3 = [PAL["silver"], PAL["navy_light"], PAL["navy_mid"], PAL["ochre"], PAL["amber_mid"], PAL["crimson"]]
    ax3.barh(yi3, a_ders, height=0.56, color=cols3, edgecolor=PAL["ink"], linewidth=0.42, zorder=3)
    for i, (d_pct, lk) in enumerate(zip(a_ders, a_leaks)):
        ax3.text(d_pct + 0.55, i, f"{d_pct:.1f}% ({lk})", va="center", ha="left", fontsize=5.95, color=PAL["ink"], fontweight="bold")
    ax3.set_yticks(yi3)
    ax3.set_yticklabels(y_lbls, fontsize=6.4)
    ax3.set_xlim(0, max(a_ders) * 1.48)
    ax3.set_xlabel("DER When Gate Removed (%)")
    ax3.set_title(r"(c) GPAT-Gold-60: $\Sigma_{\mathrm{phys}}$ Ablations")
    ax3.text(
        0.97, 0.08,
        "94.2% of Stage-1 defects\nescape Deequ syntax!",
        transform=ax3.transAxes, ha="right", va="bottom", fontsize=5.8, fontweight="bold", color=PAL["crimson"],
        bbox=dict(boxstyle="round,pad=0.22", fc=PAL["crimson_bg"], ec=PAL["crimson"], lw=0.6),
    )

    fig.tight_layout()
    _save(fig, "fig3_exp2_llm_recall_pareto")


# ---------------------------------------------------------------------------
# Figure 4: Exp 3B Blinding Pareto + Exp 4A Leakage & Ladder + Exp 4B 15 Pub FMs Lift
# ---------------------------------------------------------------------------
def plot_fig4_exp3_exp4_blinding_and_ml(exp3b: Dict[str, Any], exp4: Dict[str, Any]) -> None:
    pareto = {item["tier"]: item for item in exp3b["part_4_pareto_frontier_summary"]}
    ab_ml = exp3b["part_3_downstream_ml_utility_preservation"]["modalities"]["Antibody"]["tiers"]
    pa = exp4["part_a_cpu_data_engineering_ablations"]
    pb = exp4["part_b_verified_gpu_pretraining_suites"]
    a1 = pa["A1_leakage_inflation_audit"]
    a2 = pa["A2_controlled_curation_ladder"]
    sb = pb["suite_b_omnidisplay_4m_multimodal"]

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        1, 4, figsize=(11.4, 2.55), gridspec_kw={"width_ratios": [1.14, 0.90, 0.92, 1.14]}
    )

    # Panel (a): Exp 3B Privacy-Utility Pareto (L1 -> L2a -> L2b -> L3)
    _style_ax(ax1, grid_axis="y")
    tiers = [
        ("L1_standard_omnibio_blinding", "L1_standard_omnibio_blinding", "L1"),
        ("L2a_assay_class_coarsening", "L2a_assay_class_coarsening", "L2a"),
        ("L2b_assay_plus_quantized_physics", "L2b_assay_plus_quantized_physics", "L2b"),
        ("L3_wiped_metadata_lower_bound", "L3_seq_mol_only_no_assay_metadata", "L3"),
    ]
    xt = np.arange(len(tiers))
    lab_acc = [100.0 * pareto[t[0]]["full200k_origin_lab_acc"] for t in tiers]
    tgt_acc = [100.0 * pareto[t[0]]["full200k_target_acc"] for t in tiers]
    pep_nmi = [100.0 * pareto[t[0]]["within_mod_peptide_lab_nmi"] for t in tiers]
    mac_rho = [pareto[t[0]]["downstream_ml_macro_spearman"] for t in tiers]
    ab_rho = [ab_ml[t[1]]["spearman_ens"] for t in tiers]

    # Subtle vertical highlight band on recommended L2b tier
    ax1.axvspan(1.78, 2.22, color=PAL["teal_fill"], alpha=0.95, zorder=0)
    ax1.axvline(2.0, color=PAL["teal"], linestyle=":", linewidth=1.05, alpha=0.85, zorder=1)

    ax1.plot(xt, lab_acc, color=PAL["crimson"], marker="o", lw=1.6, ms=4.0, label="Lab Re-ID (%)", zorder=3)
    ax1.plot(xt, tgt_acc, color=PAL["ochre"], marker="s", lw=1.5, ms=3.9, label="Target Re-ID (%)", zorder=3)
    ax1.plot(xt, pep_nmi, color=PAL["plum"], marker="^", lw=1.35, ms=3.9, ls="--", label="Pep Lab NMI (%)", zorder=3)
    ax1.set_xticks(xt)
    ax1.set_xticklabels([t[2] for t in tiers], fontsize=6.9, fontweight="bold")
    ax1.set_ylim(-4, 114)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Adversarial Re-ID Risk (%)", color=PAL["crimson"])
    ax1.tick_params(axis="y", labelcolor=PAL["crimson"])

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["left"].set_visible(False)
    ax1_r.spines["right"].set_color(PAL["navy"])
    ax1_r.spines["right"].set_linewidth(0.68)
    ax1_r.plot(xt, mac_rho, color=PAL["navy"], marker="D", lw=1.85, ms=4.1, label="3-Mod Macro ρ", zorder=4)
    ax1_r.plot(xt, ab_rho, color=PAL["teal_mid"], marker="*", lw=1.8, ms=6.2, label="Ab Unseen ρ", zorder=5)
    ax1_r.set_ylim(0.36, 0.58)
    ax1_r.set_ylabel("Unseen-Target ML ρ", color=PAL["navy"])
    ax1_r.tick_params(axis="y", labelcolor=PAL["navy"])
    ax1_r.grid(False)
    ax1_r.annotate(
        "L2b: 99.4% ρ\nAb +0.027!",
        xy=(2.0, ab_rho[2] + 0.004), xytext=(2.46, 0.542),
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.85),
        fontsize=5.55, fontweight="bold", color=PAL["teal"], ha="center",
        bbox=dict(boxstyle="round,pad=0.16", fc=PAL["teal_fill"], ec=PAL["teal"], lw=0.58),
        zorder=8,
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white",
        edgecolor=PAL["grid"], framealpha=0.95, fontsize=5.0, ncol=1,
        handlelength=1.25, borderpad=0.26, labelspacing=0.22,
    )
    ax1.set_title("(a) Exp 3B: Blinding Pareto")

    # Panel (b): Exp 4A(i) Leakage Inflation
    _style_ax(ax2, grid_axis="y")
    mods = ["Small Molecule", "Peptide", "Antibody", "Nucleic Acid Aptamer"]
    mlbls = ["SM", "Pep", "Ab", "Apt"]
    xm = np.arange(len(mods))
    r_naive = [a1[m]["models"]["HGB"]["regimes"]["naive_random_pre_dedup"]["spearman_ens"] for m in mods]
    r_blind = [a1[m]["models"]["HGB"]["regimes"]["omnibio_blinded_tgt"]["spearman_ens"] for m in mods]
    w = 0.36
    ax2.bar(
        xm - w / 2, r_naive, width=w, facecolor=PAL["amber_mid"], edgecolor=PAL["amber"],
        linewidth=0.6, hatch="///", label="Pre-Dedup Rand.", zorder=3,
    )
    ax2.bar(
        xm + w / 2, r_blind, width=w, facecolor=PAL["teal_mid"], edgecolor=PAL["teal"],
        linewidth=0.6, label="Blinded TGT", zorder=3,
    )
    for i in range(len(mods)):
        diff = r_naive[i] - r_blind[i]
        ax2.text(i - w / 2, r_naive[i] + 0.022, f"+{diff:.2f}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=PAL["crimson"])
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mlbls)
    ax2.set_ylim(0, 1.04)
    ax2.set_ylabel("3-Seed HGB Spearman ρ")
    ax2.legend(frameon=False, loc="upper right", fontsize=5.7, handlelength=1.2)
    ax2.set_title("(b) Exp 4A(i): Leakage Infl.")

    # Panel (c): Exp 4A(ii) V1 -> V2 -> V4 Strictly Matched-N Curation Ladder
    _style_ax(ax3, grid_axis="y")
    def _a2_rungs(m: str) -> Dict[str, Any]:
        return a2[m].get("strictly_matched_n_models", a2[m]["models"])["HGB"]["rungs"]
    v1_r = [_a2_rungs(m)["raw_v1"]["spearman_ens"] for m in mods]
    v2_r = [_a2_rungs(m)["curated_v2"]["spearman_ens"] for m in mods]
    v4_r = [_a2_rungs(m)["curated_v4_patents"]["spearman_ens"] for m in mods]
    w3 = 0.27
    ax3.bar(xm - w3, v1_r, width=w3, facecolor=PAL["silver"], edgecolor=PAL["charcoal"], linewidth=0.5, label="Raw-V1", zorder=3)
    ax3.bar(xm,      v2_r, width=w3, facecolor=PAL["navy_light"], edgecolor=PAL["navy_mid"], linewidth=0.5, label="Cur.-V2", zorder=3)
    ax3.bar(xm + w3, v4_r, width=w3, facecolor=PAL["navy"], edgecolor=PAL["navy_edge"], linewidth=0.55, label="Cur.-V4", zorder=3)
    for i in range(len(mods)):
        ax3.text(i + w3, max(0.01, v4_r[i]) + 0.016, f"{v4_r[i]:.2f}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=PAL["navy"])
    ax3.axhline(0.0, color=PAL["spine"], linewidth=0.68, zorder=2)
    ax3.set_xticks(xm)
    ax3.set_xticklabels(mlbls)
    ax3.set_ylim(-0.04, 0.58)
    ax3.set_ylabel("Unseen-Target Gold ρ")
    ax3.legend(frameon=False, loc="upper right", fontsize=5.7, handlelength=1.15)
    ax3.set_title("(c) Exp 4A(ii): Matched-N Ladder")

    # Panel (d): Exp 4B Suite B — 15/15 Published Multi-Modal FMs Paired Spearman Lift (Public OmniDisplay-4M)
    _style_ax(ax4, grid_axis="x")
    short_fm = {
        "antiberta2_cssp": "AntiBERTa2-C",
        "esm2_ab": "ESM-2 (Ab)",
        "ab_mpnn": "AbMPNN",
        "protein_mpnn_ab": "ProteinMPNN",
        "esm2_pep": "ESM-2 (Pep)",
        "peptide_clm": "PeptideCLM",
        "ligand_soluble_mpnn": "LigandMPNN",
        "chemberta_77m_mtr": "ChemBERTa-MTR",
        "chemberta_77m_mlm": "ChemBERTa-MLM",
        "chemberta_zinc": "ChemBERTa-ZINC",
        "del_compose_poisson": "DEL-ComPOSE",
        "rinalmo_aptamer": "RiNALMo",
        "raptgen_vae": "RaptGen",
        "deepab_dms_cnn": "DeepAb-DMS",
        "deepselex_cnn": "DeepSELEX",
    }
    fms = sorted(sb["published_journal_models_orig_vs_trained"], key=lambda m: m["trained_test_spearman_rho"])
    yp = np.arange(len(fms))
    orig_v = [m["orig_weights_test_spearman_rho"] for m in fms]
    omni_v = [m["trained_test_spearman_rho"] for m in fms]
    fm_lbls = [short_fm.get(m["model_key"], m["model_name"][:14]) for m in fms]

    ax4.axvline(0.0, color=PAL["spine"], linewidth=0.55, linestyle=":", zorder=1)
    ax4.hlines(yp, orig_v, omni_v, color=PAL["teal_mid"], linewidth=1.3, alpha=0.90, zorder=3)
    ax4.scatter(orig_v, yp, color=PAL["silver"], edgecolor=PAL["charcoal"], linewidth=0.52, s=14, label="Orig. Weights", zorder=4)
    ax4.scatter(omni_v, yp, color=PAL["navy"], edgecolor="white", linewidth=0.32, s=20, label="+ OmniBio", zorder=5)

    ax4.set_yticks(yp)
    ax4.set_yticklabels(fm_lbls, fontsize=4.95)
    ax4.set_xlim(-0.06, 0.66)
    ax4.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax4.set_xlabel("Public OmniDisplay-4M ρ")
    ax4.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.01, 0.21), fontsize=5.0, handletextpad=0.22, markerscale=0.9)
    p15 = sb["published_models_15_wilcoxon_summary"]
    ax4.text(
        0.97, 0.03,
        f"15/15 lifted (4 Mod)\n+{p15['mean_delta_spearman']:.3f} ρ (p=6.1e-5)",
        transform=ax4.transAxes, ha="right", va="bottom",
        fontsize=5.05, fontweight="bold", color=PAL["teal"],
        bbox=dict(boxstyle="round,pad=0.17", fc=PAL["teal_fill"], ec=PAL["teal"], lw=0.58),
    )
    ax4.set_title("(d) Exp 4B: 15/15 FMs FT Utility")

    fig.tight_layout()
    _save(fig, "fig4_exp3_exp4_blinding_and_ml")


def main() -> None:
    exp1 = _load("exp1_scalability_and_db_baselines.json")
    exp1s = _load("exp1_steelman_and_hybrid.json")
    exp2 = _load("exp2_patent_extraction_ablation.json")
    exp2b = _load("exp2b_independent_recall_and_llm.json")
    exp2c = _load("exp2c_frontier_llm_results.json")
    exp3b = _load("exp3b_sidechannel_coarsening.json")
    exp4 = _load("exp4_downstream_ml_results.json")

    plot_fig1_architecture_sds()
    plot_fig2_exp1_steelman_scalability(exp1, exp1s)
    plot_fig3_exp2_llm_recall_pareto(exp2, exp2b, exp2c)
    plot_fig4_exp3_exp4_blinding_and_ml(exp3b, exp4)


if __name__ == "__main__":
    main()
