#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figma-Native Layered Vector SVG Artboard Exporter for OmniBio (PVLDB Vol. 20 SDS).

Generates 3 clean, semantically grouped, 100%-editable vector SVG artboards in
`figma_exports/` using the exact PVLDB Vol. 20 / SIGMOD palette and dynamic metrics
from `results/*.json`. Uses explicit `<polygon>` arrowheads (100% compatible with
Figma SVG import, Chrome, Illustrator, and PyMuPDF — zero `<marker>` quirks).
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

PAPER_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PAPER_DIR / "results"
OUT_DIR = PAPER_DIR / "figma_exports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified PVLDB Vol. 20 / SIGMOD Palette (identical to TikZ Fig 1 & Matplotlib Figs 2-4)
C = {
    "navy_dark": "#1B365D",
    "navy_mid": "#335C85",
    "navy_light": "#5C8EB8",
    "navy_fill": "#F2F6FA",
    "navy_tint": "#DCE7F3",
    "teal_dark": "#0E625B",
    "teal_mid": "#1F8A7E",
    "teal_fill": "#EFF8F7",
    "teal_tint": "#D4EFEA",
    "amber_dark": "#92400E",
    "amber_mid": "#B45309",
    "amber_fill": "#FEF8F0",
    "amber_tint": "#FDE7C8",
    "crimson": "#B91C1C",
    "crimson_bg": "#FEF2F2",
    "ink": "#1E293B",
    "subink": "#334155",
    "muted": "#475569",
    "slate": "#94A3B8",
    "panel_bg": "#F8FAFC",
    "panel_border": "#CBD5E1",
    "white": "#FFFFFF",
}

FONT_SANS = "Inter, 'Linux Biolinum O', 'Helvetica Neue', Arial, sans-serif"


def _load(name: str) -> Dict[str, Any]:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _svg_header(w: int, h: int, title: str) -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" fill="none">\n'
        f'  <title>{_esc(title)}</title>\n'
        f'  <rect id="Canvas_Background" x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>\n'
    )


def _arrowhead(x_tip: float, y_tip: float, dx: float, dy: float, color: str, length: float = 9.0, half_w: float = 4.2) -> str:
    mag = math.hypot(dx, dy) or 1.0
    ux, uy = dx / mag, dy / mag
    px, py = -uy, ux
    bx, by = x_tip - ux * length, y_tip - uy * length
    p1 = f"{x_tip:.1f},{y_tip:.1f}"
    p2 = f"{bx + px * half_w:.1f},{by + py * half_w:.1f}"
    p3 = f"{bx - px * half_w:.1f},{by - py * half_w:.1f}"
    return f'    <polygon points="{p1} {p2} {p3}" fill="{color}"/>'


def _poly_arrow(pts: List[Tuple[float, float]], color: str, sw: float = 2.0, dash: str = "") -> str:
    # Pull back final point slightly so line stroke doesn't poke past triangle tip
    x0, y0 = pts[-2]
    x1, y1 = pts[-1]
    dx, dy = x1 - x0, y1 - y0
    mag = math.hypot(dx, dy) or 1.0
    ux, uy = dx / mag, dy / mag
    end_pts = list(pts[:-1]) + [(x1 - ux * 6.5, y1 - uy * 6.5)]
    d = f"M {end_pts[0][0]:.1f} {end_pts[0][1]:.1f} " + " ".join(f"L {x:.1f} {y:.1f}" for x, y in end_pts[1:])
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'    <path d="{d}" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" fill="none"{da}/>\n'
        + _arrowhead(x1, y1, dx, dy, color)
    )


def _card(
    gid: str,
    x: float,
    y: float,
    w: float,
    h: float,
    hdr_h: float,
    title: str,
    hdr_fill: str,
    border: str,
    bg: str = "#FFFFFF",
    badge: str = "",
    badge_bg: str = "",
    badge_fg: str = "",
    body_lines: List[str] | None = None,
    body_y_start: float | None = None,
    line_step: float = 17.2,
    hdr_fs: float = 12.5,
    footer: str = "",
    footer_bg: str = "",
    footer_fg: str = "",
    footer_border: str = "",
) -> str:
    out = [f'  <g id="{gid}">']
    out.append(
        f'    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{bg}" stroke="{border}" stroke-width="1.6"/>'
    )
    out.append(
        f'    <path d="M {x+8} {y} H {x+w-8} A 8 8 0 0 1 {x+w} {y+8} V {y+hdr_h} H {x} V {y+8} A 8 8 0 0 1 {x+8} {y} Z" fill="{hdr_fill}"/>'
    )
    out.append(
        f'    <text x="{x+11}" y="{y+hdr_h*0.66:.1f}" font-family="{FONT_SANS}" font-size="{hdr_fs}" font-weight="700" fill="#FFFFFF">{_esc(title)}</text>'
    )
    if badge:
        bw = max(56, len(badge) * 6.5 + 14)
        bx = x + w - bw - 9
        by = y + (hdr_h - 20) / 2
        out.append(
            f'    <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" rx="4" fill="{badge_bg}"/>'
        )
        out.append(
            f'    <text x="{bx+bw/2:.1f}" y="{by+13.8:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.2" font-weight="700" fill="{badge_fg}">{_esc(badge)}</text>'
        )
    if body_lines:
        ly = body_y_start if body_y_start is not None else (y + hdr_h + 22)
        for line in body_lines:
            if line == "":
                ly += 6.5
                continue
            out.append(
                f'    <text x="{x+12}" y="{ly:.1f}" font-family="{FONT_SANS}" font-size="11.3" fill="{C["muted"]}">{_esc(line)}</text>'
            )
            ly += line_step
    if footer:
        fy = y + h - 34
        out.append(
            f'    <rect x="{x+10}" y="{fy}" width="{w-20}" height="24" rx="4" fill="{footer_bg}" stroke="{footer_border}" stroke-width="1"/>'
        )
        out.append(
            f'    <text x="{x+w/2:.1f}" y="{fy+15.8}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="{footer_fg}">{_esc(footer)}</text>'
        )
    out.append("  </g>")
    return "\n".join(out)


def _pill(x: float, y: float, text: str, bg: str, border: str, fg: str, w: float | None = None, h: float = 24) -> str:
    pw = w if w is not None else max(70, len(text) * 6.9 + 18)
    px = x - pw / 2
    py = y - h / 2
    return (
        f'    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{h:.1f}" rx="5" fill="{bg}" stroke="{border}" stroke-width="1.2"/>\n'
        f'    <text x="{x:.1f}" y="{y+3.8:.1f}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="{fg}">{_esc(text)}</text>'
    )


def export_artboard1_architecture(exp1s: Dict[str, Any], exp2b: Dict[str, Any]) -> None:
    hyb_14 = exp1s["scale_up_steelman_and_hybrid"]["by_scale"]["14137416"]["engines"]["omnibio_hybrid_b16_duckdb"]
    hyb_inc = exp1s["live_14m_v3_to_v4_incremental_comparison"]["omnibio_hybrid_incremental"]
    s2_p = 100.0 * exp2b["track_b_end_to_end_structured_db_benchmark"]["B5_omnibio_stage2"]["overall"]["precision"]["point"]
    s2_sec = exp2b["cost_quality_pareto"]["B5_omnibio_stage2"]["local_cpu_sec_per_patent"]
    work_gb = hyb_14["peak_work_disk_mb"] / 1024.0

    w, h = 1880, 660
    parts = [_svg_header(w, h, "Fig 1 — OmniBio System Architecture (PVLDB Vol. 20 SDS)")]

    parts.append('  <g id="Layer_Rails">')
    parts.append(
        f'    <text x="22" y="205" transform="rotate(-90 22 205)" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="700" letter-spacing="1.2" fill="{C["slate"]}">CURATION PIPELINE</text>'
    )
    parts.append(
        f'    <text x="22" y="544" transform="rotate(-90 22 544)" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="700" letter-spacing="1.2" fill="{C["slate"]}">PHYSICS &amp; AUDIT</text>'
    )
    parts.append("  </g>")

    # 1A: Raw Sources — bullets cleanly below stacked icon (body_y_start=184)
    parts.append(
        _card(
            "Band1_RawSources", 44, 42, 260, 326, 36,
            "Raw Sources", C["navy_dark"], C["navy_mid"], C["panel_bg"],
            badge="114 sets", badge_bg=C["navy_tint"], badge_fg=C["navy_dark"],
            body_y_start=184, line_step=21.5,
            body_lines=[
                "• ChEMBL 37 MySQL stream",
                "• BindingDB / BioLiP / PDB",
                "• HTS Display & NGS reads",
                "  (AlphaSeq, Tite-Seq, etc.)",
                "• US/EP/CN/WO Patents",
                "  (HTML/CALS, ST.25/26)",
            ],
        )
    )
    parts.append('  <g id="Band1_RawSources_StackIcon">')
    for dx, dy in [(10, -10), (5, -5), (0, 0)]:
        parts.append(
            f'    <rect x="{58+dx}" y="{100+dy}" width="222" height="54" rx="4" fill="#FFFFFF" stroke="{C["slate"]}" stroke-width="1.1"/>'
        )
    parts.append(
        f'    <text x="169" y="123" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{C["navy_dark"]}">19 GB .dmp.gz · 16.4K pat</text>'
    )
    parts.append(
        f'    <text x="169" y="141" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" fill="{C["muted"]}">6 modalities · 4 jurisdictions</text>'
    )
    parts.append("  </g>")

    # 1B: Engine dashed container
    parts.append('  <g id="Band1_EngineZone">')
    parts.append(
        f'    <rect x="334" y="18" width="1226" height="350" rx="10" fill="{C["panel_bg"]}" stroke="{C["navy_mid"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
    )
    parts.append(
        f'    <text x="350" y="42" font-family="{FONT_SANS}" font-size="14" font-weight="700" fill="{C["navy_dark"]}">Domain-Agnostic Composable Curation Engine (omnibio_sys · 6,623 LOC)</text>'
    )
    parts.append(
        f'    <rect x="1340" y="25" width="206" height="22" rx="4" fill="{C["teal_tint"]}"/>'
    )
    parts.append(
        f'    <text x="1443" y="40" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="{C["teal_dark"]}">Pandas or Hybrid DuckDB 2.0</text>'
    )
    parts.append("  </g>")

    op_w, op_h, op_y = 220, 294, 60
    op_xs = [350, 594, 838, 1082, 1326]
    parts.append(
        _card(
            "Op1_StreamIngest", op_xs[0], op_y, op_w, op_h, 34,
            "Op 1: StreamIngest", C["navy_dark"], C["navy_mid"], C["white"],
            body_lines=[
                "Arrow iter_batches",
                "Zero-unpack .gz / .dmp",
                "O(1) RAM, 0 MB temp",
                "",
                "Parallel SMILES cache",
                "12 B hash (1.5M cap)",
                "",
                "128-bit exact dedup",
            ],
            footer="30.7K SMILES/s (W=8)",
            footer_bg=C["navy_fill"], footer_fg=C["navy_dark"], footer_border=C["navy_mid"],
        )
    )
    parts.append(
        _card(
            "Op2_PhysicsExtract", op_xs[1], op_y, op_w, op_h, 34,
            "Op 2: PhysicsExtract", C["teal_dark"], C["teal_dark"], C["white"],
            body_lines=[
                "Dense 2D HTML/CALS",
                "colspan (16-lvl) grid",
                "",
                "Cross-table VH/VL join",
                "(ST.25/ST.26 cascade)",
                "",
                "Pluggable Σ_phys rules:",
                "LC-MS, SMARTS, 2-SH",
            ],
            footer=f"{s2_p:.2f}% P · {s2_sec:.2f} s/pat",
            footer_bg=C["teal_fill"], footer_fg=C["teal_dark"], footer_border=C["teal_mid"],
        )
    )
    parts.append(
        _card(
            "Op3_ResolveLineage", op_xs[2], op_y, op_w, op_h, 34,
            "Op 3: ResolveLineage", C["navy_mid"], C["navy_mid"], C["white"],
            body_lines=[
                "Multi-hop primary DAG",
                "G_prov (174.7K refs)",
                "",
                "8-stage orphan rescue",
                "RSID/Doc → PMID/DOI",
                "",
                "Anti-aggregator &",
                "depositor sanitizer",
            ],
            footer="99.96% primary attrib.",
            footer_bg=C["navy_fill"], footer_fg=C["navy_dark"], footer_border=C["navy_mid"],
        )
    )
    parts.append(
        _card(
            "Op4_PartitionDedup", op_xs[3], op_y, op_w, op_h, 34,
            "Op 4: PartitionDedup", C["navy_dark"], C["navy_dark"], C["white"],
            body_y_start=168, line_step=19.5,
            body_lines=[
                "In-bucket DuckDB 2.0",
                "(or Pandas) at N/16",
                "",
                "7-tuple lattice L_F",
                "SCFAM + geom. mean",
                f"{work_gb:.2f} GiB bucket scratch",
            ],
            footer=f"{hyb_14['wall_sec']:.1f} s · {hyb_14['peak_rss_mb']/1024:.2f} GiB RSS",
            footer_bg=C["teal_fill"], footer_fg=C["teal_dark"], footer_border=C["teal_mid"],
        )
    )
    parts.append('  <g id="Op4_BucketStrip">')
    parts.append(
        f'    <text x="{op_xs[3]+12}" y="{op_y+51}" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="{C["navy_dark"]}">κ(r) hash (B=16):</text>'
    )
    for idx, (blbl, bfc) in enumerate([("b₀", C["navy_tint"]), ("b₁", C["navy_fill"]), ("···", "#FFFFFF"), ("b₁₅", C["teal_tint"])]):
        bx = op_xs[3] + 12 + idx * 49.5
        parts.append(
            f'    <rect x="{bx:.1f}" y="{op_y+59}" width="45" height="25" rx="3" fill="{bfc}" stroke="{C["navy_mid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'    <text x="{bx+22.5:.1f}" y="{op_y+75.5}" text-anchor="middle" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="{C["ink"]}">{blbl}</text>'
        )
    parts.append("  </g>")

    parts.append(
        _card(
            "Op5_FreezeBlind", op_xs[4], op_y, op_w, op_h, 34,
            "Op 5: FreezeBlind", C["teal_mid"], C["teal_mid"], C["white"],
            body_lines=[
                "Append-only bijection Φ",
                "TGT_/SRC_/ORG_/DS_",
                "",
                "Zero-drift hard abort",
                "Inc. Δ: 99.997% skip",
                "",
                "Progressive coarsening:",
                "L1 wipe → L2b buckets",
            ],
            footer=f"Inc. Δ: {hyb_inc['wall_sec']:.1f} s (0 drift)",
            footer_bg=C["navy_fill"], footer_fg=C["navy_dark"], footer_border=C["navy_mid"],
        )
    )

    # 1C: Verified V4 Lakehouse
    parts.append(
        _card(
            "Band1_V4Lakehouse", 1590, 42, 266, 326, 36,
            "V4 Lakehouse", C["teal_dark"], C["teal_dark"], C["teal_fill"],
            badge="ZSTD-3", badge_bg=C["teal_tint"], badge_fg=C["teal_dark"],
            footer="DuckDB/Polars: 12–755 ms",
            footer_bg="#FFFFFF", footer_fg=C["ink"], footer_border=C["panel_border"],
        )
    )
    parts.append('  <g id="Band1_Lakehouse_Tiers">')
    tiers = [
        ("Unified (39 col)", "14.14M rows · 540 MB", C["navy_dark"], C["navy_mid"], "#FFFFFF"),
        ("Pair-Unique (44 col)", "11.65M pairs · 1.15 GB", C["navy_dark"], C["navy_dark"], C["navy_fill"]),
        ("Blinded (L1 / L2b)", "0 leaks / 104.8M cells", C["teal_dark"], C["teal_dark"], "#FFFFFF"),
    ]
    for i, (t1, t2, tc, bc, fc) in enumerate(tiers):
        ty = 92 + i * 76
        parts.append(f'    <rect x="1604" y="{ty}" width="238" height="64" rx="5" fill="{fc}" stroke="{bc}" stroke-width="1.2"/>')
        parts.append(f'    <text x="1614" y="{ty+25}" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{tc}">{_esc(t1)}</text>')
        parts.append(f'    <text x="1614" y="{ty+47}" font-family="{FONT_SANS}" font-size="11.5" fill="{C["muted"]}">{_esc(t2)}</text>')
    parts.append("  </g>")

    # Horizontal pipeline arrows (explicit polygon arrowheads!)
    parts.append('  <g id="Pipeline_Horizontal_Arrows">')
    parts.append(_poly_arrow([(304, 205), (348, 205)], C["navy_dark"], 2.0))
    for i in range(4):
        parts.append(_poly_arrow([(op_xs[i] + op_w, 205), (op_xs[i + 1] - 2, 205)], C["navy_dark"], 2.0))
    parts.append("  </g>")

    # 2A: Pluggable Domain-Physics Registry
    parts.append(
        _card(
            "Band2_SigmaPhysRegistry", 44, 448, 742, 192, 36,
            "Pluggable Domain-Physics Registry (Σ_phys)", C["teal_dark"], C["teal_dark"], C["teal_fill"],
            badge="Decoupled Plugins", badge_bg=C["teal_tint"], badge_fg=C["teal_dark"],
        )
    )
    parts.append('  <g id="Band2_SigmaPhys_Subcards">')
    parts.append(f'    <rect x="58" y="496" width="452" height="132" rx="5" fill="#FFFFFF" stroke="{C["teal_mid"]}" stroke-width="1.2"/>')
    parts.append(f'    <text x="70" y="518" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{C["teal_dark"]}">Biomolecular Σ_phys (Active)</text>')
    for idx, ln in enumerate([
        "• RDKit/SMARTS isonitrile &amp; intermediate filter",
        "• Ig VH/VL, macrocycle 2-SH, LC-MS [M+H]⁺ mass",
        "• Thermo ΔG = RT ln Kd, RU/nm/kd &amp; bin guards",
    ]):
        parts.append(f'    <text x="70" y="{546+idx*25}" font-family="{FONT_SANS}" font-size="11.5" fill="{C["muted"]}">{ln}</text>')
    parts.append(f'    <rect x="524" y="496" width="248" height="132" rx="5" fill="#FFFFFF" stroke="{C["teal_mid"]}" stroke-width="1.2" stroke-dasharray="5 3"/>')
    parts.append(f'    <text x="536" y="518" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{C["navy_dark"]}">Other Scientific Domains</text>')
    for idx, ln in enumerate([
        "• materials_catalysis",
        "  (TOF/Faradaic; selftest)",
        "• Clinical trials (0 core edits)",
    ]):
        parts.append(f'    <text x="536" y="{546+idx*25}" font-family="{FONT_SANS}" font-size="11.5" fill="{C["muted"]}">{_esc(ln)}</text>')
    parts.append("  </g>")

    # 2B: Independent Read-Only Verifier
    parts.append(
        _card(
            "Band2_AdversarialGate", 826, 448, 774, 192, 36,
            "Independent Read-Only Verifier (AdversarialGate)", C["amber_dark"], C["amber_dark"], C["amber_fill"],
            badge="Strictly Read-Only", badge_bg=C["amber_tint"], badge_fg=C["amber_dark"],
        )
    )
    parts.append('  <g id="Band2_GateStrip_8Gates">')
    gates = ["G1 Schema", "G2 RDKit", "G3 Thermo", "G4 Bins", "G5 RU/nm", "G6 AntiAgg", "G7 0-Drift", "G8 Blind"]
    for idx, glbl in enumerate(gates):
        gx = 840 + idx * 93.8
        parts.append(f'    <rect x="{gx:.1f}" y="495" width="88" height="34" rx="4" fill="#FFFFFF" stroke="{C["amber_mid"]}" stroke-width="1.1"/>')
        parts.append(f'    <text x="{gx+44:.1f}" y="516" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" fill="{C["ink"]}">{_esc(glbl)}</text>')
    parts.append(f'    <rect x="840" y="540" width="420" height="88" rx="5" fill="#FFFFFF" stroke="{C["amber_mid"]}" stroke-width="1.1"/>')
    parts.append(f'    <text x="852" y="562" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{C["ink"]}">Blocks commit unless 0 errors (verdict == PASS)</text>')
    parts.append(f'    <text x="852" y="585" font-family="{FONT_SANS}" font-size="11.5" fill="{C["muted"]}">Live QA: <tspan font-weight="700" fill="{C["crimson"]}">85.7% (6/7)</tspan> 1st-pass patent reject</text>')
    parts.append(f'    <text x="852" y="608" font-family="{FONT_SANS}" font-size="11.5" fill="{C["muted"]}">→ <tspan font-weight="700" fill="{C["ink"]}">203</tspan> HTML/LC-MS audits → <tspan font-weight="700" fill="{C["teal_dark"]}">0 live escapes</tspan></text>')
    parts.append(f'    <rect x="1272" y="540" width="314" height="88" rx="5" fill="{C["navy_fill"]}" stroke="{C["navy_mid"]}" stroke-width="1.1"/>')
    parts.append(f'    <text x="1284" y="562" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{C["navy_dark"]}">Also Wraps External LLMs</text>')
    parts.append(f'    <text x="1284" y="585" font-family="{FONT_SANS}" font-size="11" fill="{C["muted"]}">Qwen2.5 (L3) &amp; Gemini 4 (F3):</text>')
    parts.append(f'    <text x="1284" y="608" font-family="{FONT_SANS}" font-size="11" font-weight="700" fill="{C["teal_dark"]}">0.00% Tbl DER · <tspan fill="{C["navy_dark"]}">2.2–2.8× E2E P</tspan> ($0)</text>')
    parts.append("  </g>")

    # Zero-crossing orthogonal routing arrows (explicit polygon arrowheads)
    parts.append('  <g id="Routing_Arrows">')
    parts.append(f'    <circle cx="654" cy="448" r="4" fill="{C["teal_dark"]}"/>')
    parts.append(_poly_arrow([(654, 448), (654, 356)], C["teal_dark"], 2.0, dash="5 3"))
    parts.append(_pill(562, 408, "Inject Σ_phys", C["teal_fill"], C["teal_mid"], C["teal_dark"], w=116))

    parts.append(f'    <circle cx="950" cy="448" r="4" fill="{C["crimson"]}"/>')
    parts.append(_poly_arrow([(950, 448), (950, 408), (754, 408), (754, 356)], C["crimson"], 2.1))
    parts.append(_pill(1078, 408, "FAIL: Reject & Remediate", C["crimson_bg"], C["crimson"], C["crimson"], w=186))

    parts.append(f'    <circle cx="1436" cy="354" r="4" fill="{C["amber_mid"]}"/>')
    parts.append(_poly_arrow([(1436, 354), (1436, 446)], C["amber_mid"], 2.0, dash="5 3"))
    parts.append(_pill(1346, 408, "Staged .promoting", C["amber_fill"], C["amber_mid"], C["amber_dark"], w=134))

    parts.append(f'    <circle cx="1600" cy="544" r="4" fill="{C["teal_dark"]}"/>')
    parts.append(_poly_arrow([(1600, 544), (1723, 544), (1723, 370)], C["teal_dark"], 2.3))
    parts.append(f'    <rect x="1651" y="446" width="144" height="42" rx="6" fill="{C["teal_tint"]}" stroke="{C["teal_dark"]}" stroke-width="1.3"/>')
    parts.append(f'    <text x="1723" y="463" text-anchor="middle" font-family="{FONT_SANS}" font-size="11.5" font-weight="700" fill="{C["teal_dark"]}">PASS</text>')
    parts.append(f'    <text x="1723" y="480" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="{C["teal_dark"]}">Atomic os.replace</text>')
    parts.append("  </g>")

    parts.append("</svg>\n")
    (OUT_DIR / "artboard1_fig1_architecture_sds.svg").write_text("\n".join(parts), encoding="utf-8")
    print("[OK] Exported artboard1_fig1_architecture_sds.svg")


def export_artboard2_patent_gate(exp2b: Dict[str, Any], exp2c: Dict[str, Any]) -> None:
    ta_b = exp2b["track_a_table_extraction_benchmark"]
    tb_b = exp2b["track_b_end_to_end_structured_db_benchmark"]
    ta_c = exp2c["track_a_table_extraction_benchmark"]
    tb_c = exp2c["track_b_end_to_end_structured_db_benchmark"]
    l1_a = 100.0 * ta_b["L1_llm_zeroshot"]["overall"]["defect_escape_rate"]["point"]
    l1_b = 100.0 * tb_b["L1_llm_zeroshot"]["overall"]["defect_escape_rate"]["point"]
    f1_a = 100.0 * ta_c["F1_frontier_zeroshot"]["overall"]["defect_escape_rate"]["point"]
    f1_b = 100.0 * tb_c["F1_frontier_zeroshot"]["overall"]["defect_escape_rate"]["point"]
    f3_a = 100.0 * ta_c["F3_frontier_plus_adversarial_gate"]["overall"]["defect_escape_rate"]["point"]
    f3_p = 100.0 * tb_c["F3_frontier_plus_adversarial_gate"]["overall"]["precision"]["point"]
    f1_p = 100.0 * tb_c["F1_frontier_zeroshot"]["overall"]["precision"]["point"]
    b5_b = 100.0 * tb_b["B5_omnibio_stage2"]["overall"]["defect_escape_rate"]["point"]
    b5_p = 100.0 * tb_b["B5_omnibio_stage2"]["overall"]["precision"]["point"]
    f1_s = exp2c["cost_quality_pareto"]["F1_frontier_zeroshot"]["wall_sec_per_patent"]
    b5_s = round(exp2b["cost_quality_pareto"]["B5_omnibio_stage2"]["local_cpu_sec_per_patent"], 2)
    speed_x = int(round(f1_s / b5_s))

    w, h = 1440, 560
    parts = [_svg_header(w, h, "Concept A — Frontier LLMs vs. Read-Only AdversarialGate & OmniBio Stage-2")]
    parts.append(
        f'  <text x="36" y="42" font-family="{FONT_SANS}" font-size="20" font-weight="700" fill="{C["navy_dark"]}">Physics-Constrained Patent Extraction vs. Local &amp; Frontier LLMs (GPAT-Recall-18)</text>'
    )
    parts.append(
        f'  <text x="36" y="65" font-family="{FONT_SANS}" font-size="13" fill="{C["muted"]}">Why Frontier LLMs Solve Table Reading Yet Fail E2E Scientific Ingestion — And How Read-Only Physical Oracles Close the Gap</text>'
    )

    parts.append(
        _card(
            "Input_Patents", 36, 108, 224, 386, 38,
            "GPAT-Recall-18", C["navy_dark"], C["navy_mid"], C["panel_bg"],
            badge="Non-Circular", badge_bg=C["navy_tint"], badge_fg=C["navy_dark"],
            body_lines=[
                "18 Stratified Patents",
                "• 6 Antibody (VH/VL)",
                "• 6 Peptide / Macrocycle",
                "• 6 Small Molecule",
                "",
                "Jurisdictions:",
                "7 US · 5 EP · 4 CN · 2 WO",
                "",
                "Raw-HTML Gold Curated",
                "Independently of Stage-2:",
                "• 2,747 total gold rows",
                "• 789 in-window rows",
                "",
                "Byte-identical prompt for",
                "L1–L3 & F1–F3 (36 runs)",
            ],
        )
    )

    parts.append(
        _card(
            "Track1_Qwen", 316, 108, 344, 114, 34,
            "Local Qwen2.5-1.5B (L1/L2)", C["navy_mid"], C["navy_mid"], C["white"],
            badge="37.0 s/pat", badge_bg=C["navy_tint"], badge_fg=C["navy_dark"], hdr_fs=12.0,
            body_lines=[
                f"Zero-Shot (L1): {l1_a:.2f}% Tbl DER · {l1_b:.2f}% E2E DER",
                "Reflection (L2, 2.08× tok): Worsens to 31.54% Tbl DER!",
            ],
        )
    )
    parts.append(
        _card(
            "Track2_Gemini4", 316, 244, 344, 114, 34,
            "Frontier Gemini 4 Neon (F1/F2)", C["amber_dark"], C["amber_mid"], C["amber_fill"],
            badge=f"{f1_s:.1f} s/pat", badge_bg=C["amber_tint"], badge_fg=C["amber_dark"], hdr_fs=12.0,
            body_lines=[
                f"Zero-Shot (F1): {f1_a:.2f}% Tbl DER (99.15% Table P!)",
                f"Yet {f1_b:.2f}% E2E DER (46.5% ChemVal); F2 drops 23 TPs",
            ],
        )
    )
    parts.append(
        _card(
            "Track3_OmniBio", 316, 380, 670, 114, 34,
            "OmniBio Stage-2 Deterministic Physics Engine (B5)", C["teal_dark"], C["teal_dark"], C["teal_fill"],
            badge=f"{b5_s:.2f} s/pat · $0", badge_bg=C["teal_tint"], badge_fg=C["teal_dark"], hdr_fs=12.2,
            body_lines=[
                "Dense 2D HTML/CALS grid + Cross-table ST.25/26 VH/VL + RDKit/SMARTS + LC-MS [M+H]⁺ + 2-SH filter",
                f"Result: {b5_p:.2f}% E2E Precision ({b5_b:.2f}% DER) · {speed_x:,}× faster than Gemini 4 · 538× lower E2E DER",
            ],
        )
    )

    parts.append(
        _card(
            "Oracle_AdversarialGate", 714, 108, 272, 250, 34,
            "AdversarialGate", C["amber_dark"], C["amber_dark"], "#FFFFFF",
            badge="+0.02 s · $0", badge_bg=C["amber_tint"], badge_fg=C["amber_dark"], hdr_fs=12.2,
            body_lines=[
                "Wraps standalone LLMs with",
                "deterministic physical checks:",
                "",
                "• RDKit / SMARTS quarantine",
                "• LC-MS [M+H]⁺ mass (±1.65 Da)",
                "• Macrocycle 2-SH thiol guard",
                "• Cross-table VH/VL ST.26 check",
                "• RU/nm/kd & bounds guards",
                "",
                "Quarantines 3/3 Tbl + 194 E2E",
                "errors on Gemini 4 (0 TPs lost!)",
            ],
        )
    )

    parts.append(
        _card(
            "Outcome_Comparison", 1044, 108, 360, 386, 38,
            "Verified E2E Outcomes", C["navy_dark"], C["navy_dark"], C["panel_bg"],
            badge="100% Parity", badge_bg=C["teal_tint"], badge_fg=C["teal_dark"],
        )
    )
    outcomes = [
        ("L3: Qwen + Gate", "11.43% Tbl (-58%) · 2.83× E2E P (43.8%)", C["navy_mid"], C["navy_fill"], C["navy_dark"]),
        ("F3: Gemini 4 + Gate", f"{f3_a:.2f}% Tbl (100% P) · {f3_p/f1_p:.2f}× E2E P ({f3_p:.1f}%)", C["teal_mid"], C["teal_fill"], C["teal_dark"]),
        ("B5: OmniBio Stage-2", f"{b5_b:.2f}% E2E DER · {b5_p:.2f}% P · 0.16 s/pat", C["navy_dark"], C["navy_tint"], C["navy_dark"]),
        ("Key Takeaway", "Text LLMs cannot verify RDKit / LC-MS /\nST.26 graphs; read-only oracles are mandatory.", C["crimson"], C["crimson_bg"], C["crimson"]),
    ]
    parts.append('  <g id="Outcome_Subcards">')
    for idx, (ot, ob, obd, ofc, otc) in enumerate(outcomes):
        oy = 162 + idx * 80
        parts.append(f'    <rect x="1060" y="{oy}" width="328" height="68" rx="6" fill="{ofc}" stroke="{obd}" stroke-width="1.3"/>')
        parts.append(f'    <text x="1072" y="{oy+23}" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{otc}">{_esc(ot)}</text>')
        for li, sl in enumerate(ob.split("\n")):
            parts.append(f'    <text x="1072" y="{oy+43+li*15}" font-family="{FONT_SANS}" font-size="11" fill="{C["subink"]}">{_esc(sl)}</text>')
    parts.append("  </g>")

    parts.append('  <g id="ConceptA_Arrows">')
    for ty in [165, 301, 437]:
        parts.append(_poly_arrow([(260, 301), (288, 301), (288, ty), (314, ty)], C["navy_dark"], 2.0))
    parts.append(_poly_arrow([(660, 165), (712, 165)], C["amber_mid"], 2.0))
    parts.append(_poly_arrow([(660, 301), (712, 301)], C["amber_mid"], 2.0))
    parts.append(_poly_arrow([(986, 196), (1042, 196)], C["teal_dark"], 2.0))
    parts.append(_poly_arrow([(986, 276), (1042, 276)], C["teal_dark"], 2.0))
    parts.append(_poly_arrow([(986, 437), (1042, 437)], C["navy_dark"], 2.2))
    parts.append("  </g>")

    parts.append("</svg>\n")
    (OUT_DIR / "artboard2_concept_patent_extraction_gate.svg").write_text("\n".join(parts), encoding="utf-8")
    print("[OK] Exported artboard2_concept_patent_extraction_gate.svg")


def export_artboard3_progressive_blinding(exp3b: Dict[str, Any]) -> None:
    pareto = {item["tier"]: item for item in exp3b["part_4_pareto_frontier_summary"]}
    ab_ml = exp3b["part_3_downstream_ml_utility_preservation"]["modalities"]["Antibody"]["tiers"]
    l1 = pareto["L1_standard_omnibio_blinding"]
    l2a = pareto["L2a_assay_class_coarsening"]
    l2b = pareto["L2b_assay_plus_quantized_physics"]
    l3 = pareto["L3_wiped_metadata_lower_bound"]
    ab_l1 = ab_ml["L1_standard_omnibio_blinding"]["spearman_ens"]
    ab_l2b = ab_ml["L2b_assay_plus_quantized_physics"]["spearman_ens"]

    w, h = 1440, 520
    parts = [_svg_header(w, h, "Concept B — Progressive Side-Channel Coarsening (L0 → L2b → L3)")]
    parts.append(
        f'  <text x="36" y="42" font-family="{FONT_SANS}" font-size="20" font-weight="700" fill="{C["navy_dark"]}">Progressive Side-Channel Blinding &amp; Privacy–Utility Pareto (Exp 3B)</text>'
    )
    parts.append(
        f'  <text x="36" y="65" font-family="{FONT_SANS}" font-size="13" fill="{C["muted"]}">Closing HTS Assay Fingerprints While Retaining 99.39% Macro ML ρ and Lifting Unseen-Antigen Antibody Ranking (+0.0273)</text>'
    )

    stages = [
        (
            "Tier_L0", "L0: Unblinded Raw", "Baseline", C["crimson"], C["crimson"], C["crimson_bg"], C["crimson_bg"], C["crimson"],
            [
                "Raw identifiers intact:",
                "• UniProt / PDB / URLs",
                "• Authors / Titles / Labs",
                "• Fine assay strings",
                "",
                "Direct MI Leakage:",
                "Full identity exposure",
                "Random split inflates",
                "ML ρ by +0.18 to +0.36!",
            ],
            "UNSAFE (Leakage)", C["crimson_bg"], C["crimson"], C["crimson"],
        ),
        (
            "Tier_L1", "L1: 9-Col Wipe", "0 nats MI", C["amber_dark"], C["amber_mid"], "#FFFFFF", C["amber_tint"], C["amber_dark"],
            [
                "Prop. 1 Erasure:",
                "• Bijective TGT_/ORG_",
                "• 9 metadata cols → \"\"",
                "• 0 leaks / 104.8M cells",
                "",
                "Residual Side-Channel:",
                f"• Lab Re-ID: {100*l1['full200k_origin_lab_acc']:.1f}%",
                f"• Tgt Re-ID: {100*l1['full200k_target_acc']:.1f}%",
                f"• Macro ρ: {l1['downstream_ml_macro_spearman']:.4f}",
            ],
            "HTS Lab Fingerprint", C["amber_fill"], C["amber_dark"], C["amber_mid"],
        ),
        (
            "Tier_L2a", "L2a: Assay Coarsen", "81 → 4 cls", C["navy_mid"], C["navy_mid"], "#FFFFFF", C["navy_tint"], C["navy_dark"],
            [
                "Vocabulary Coarsening:",
                "• Method 81 → 4 classes",
                "• Metric 18 → 4 classes",
                "• Summary 459 → 8",
                "• Scrub binder sub-tags",
                "",
                "Privacy / Utility:",
                f"• Lab Re-ID: {100*l2a['full200k_origin_lab_acc']:.1f}%",
                f"• Tgt Re-ID: {100*l2a['full200k_target_acc']:.1f}%",
                f"• Macro ρ: {l2a['downstream_ml_macro_spearman']:.4f}",
            ],
            "99.7% ML Retained", C["navy_fill"], C["navy_dark"], C["navy_mid"],
        ),
        (
            "Tier_L2b", "L2b: Recommended", "Pareto Opt.", C["teal_dark"], C["teal_dark"], C["teal_fill"], C["teal_tint"], C["teal_dark"],
            [
                "L2a + Physics Buckets:",
                "• Drop merged summary",
                "• Temp → 3 regimes",
                "• Quantize readouts/cnts",
                "",
                "Excess Re-ID Slashed:",
                "• Target: −78.3% excess",
                "• Lab: −65.1% excess",
                f"• Macro ρ: {l2b['downstream_ml_macro_spearman']:.4f} (99.4%)",
                f"• Ab ρ: +{ab_l2b - ab_l1:.4f} LIFT!",
            ],
            "BEST PARETO TIER", C["teal_dark"], "#FFFFFF", C["teal_dark"],
        ),
        (
            "Tier_L3", "L3: Seq-Only Floor", "Floor", C["slate"], C["slate"], C["panel_bg"], "#FFFFFF", C["muted"],
            [
                "All assay/physics wiped:",
                "• Sequence / SMILES only",
                "• Modality token only",
                "",
                "Empirical Floor:",
                f"• Lab Re-ID: {100*l3['full200k_origin_lab_acc']:.1f}%",
                f"• Tgt Re-ID: {100*l3['full200k_target_acc']:.1f}%",
                f"• Macro ρ: {l3['downstream_ml_macro_spearman']:.4f}",
                "• ARI = NMI = 1.000",
            ],
            "Modality Floor Only", "#FFFFFF", C["muted"], C["panel_border"],
        ),
    ]

    xs = [36, 316, 596, 876, 1156]
    cw, ch = 248, 374
    for x, st in zip(xs, stages):
        gid, title, badge, hf, bd, bg, bbg, bfg, lines, ft, fbg, ffg, fbd = st
        parts.append(
            _card(
                gid, x, 106, cw, ch, 36,
                title, hf, bd, bg,
                badge=badge, badge_bg=bbg, badge_fg=bfg, hdr_fs=12.0,
                body_lines=lines,
                footer=ft, footer_bg=fbg, footer_fg=ffg, footer_border=fbd,
            )
        )

    parts.append('  <g id="Blinding_Arrows">')
    for i in range(4):
        x1 = xs[i] + cw
        x2 = xs[i + 1] - 2
        col = C["teal_dark"] if i == 2 else C["navy_dark"]
        parts.append(_poly_arrow([(x1, 292), (x2, 292)], col, 2.2))
    parts.append("  </g>")

    parts.append("</svg>\n")
    (OUT_DIR / "artboard3_concept_progressive_blinding.svg").write_text("\n".join(parts), encoding="utf-8")
    print("[OK] Exported artboard3_concept_progressive_blinding.svg")


def main() -> None:
    exp1s = _load("exp1_steelman_and_hybrid.json")
    exp2b = _load("exp2b_independent_recall_and_llm.json")
    exp2c = _load("exp2c_frontier_llm_results.json")
    exp3b = _load("exp3b_sidechannel_coarsening.json")

    export_artboard1_architecture(exp1s, exp2b)
    export_artboard2_patent_gate(exp2b, exp2c)
    export_artboard3_progressive_blinding(exp3b)


if __name__ == "__main__":
    main()
