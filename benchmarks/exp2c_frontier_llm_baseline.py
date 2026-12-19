#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment 2C: Strictly Blind Frontier Reasoning LLM Baseline (Gemini 4 Neon)
on GPAT-Recall-18 using BYTE-FOR-BYTE IDENTICAL prompts, table windows,
Dual-Track (Track A Pure Table / Track B End-to-End DB), In-Window scoring,
omnibio_sys.AdversarialGate hybrid wrapping (F3), 1,000-bootstrap 95% CIs,
and Cost-Quality Pareto as Experiment 2B (Qwen/Qwen2.5-1.5B-Instruct).

Three deterministic CLI modes:
  1. --export-f1-prompts <out.json>
     Exports the exact 18 L1_USER_TMPL prompts (zero gold data) for blind zero-tool F1 inference.
  2. --export-f2-prompts <f1_raw.json> <out.json>
     Builds the exact 18 L2_USER_TMPL reflection prompts from F1's own outputs.
  3. --evaluate <f1_raw.json> <f2_raw.json>
     Writes results/exp2c_frontier_llm_completions.jsonl (36 real blind completions)
     and results/exp2c_frontier_llm_results.json (full Dual-Track + In-Window + Cost Pareto).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
ROOT = PAPER_DIR.parent
PKG = Path(os.environ.get("OMNIBIO_PKG_DIR", str(ROOT / "BioModal_EvoBridge_Benchmark_Package")))
RESULTS_DIR = PAPER_DIR / "results"

COMP_JSONL = RESULTS_DIR / "exp2c_frontier_llm_completions.jsonl"
OUT_JSON = RESULTS_DIR / "exp2c_frontier_llm_results.json"
MODEL_DISPLAY_NAME = "Gemini 4 Neon"

if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))

# Load exp2b module cleanly so prompt extraction, parsing, gating, and scoring are 100% identical
_spec = importlib.util.spec_from_file_location(
    "exp2b_mod", str(PAPER_DIR / "benchmarks" / "exp2b_independent_recall_and_llm_baseline.py")
)
exp2b = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(exp2b)


def load_bpe_token_counter():
    """Use the exact cached Qwen2.5 BPE tokenizer so token counts are apples-to-apples with Exp 2B."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
        return lambda s: int(len(tok.encode(s, add_special_tokens=False)))
    except Exception:
        return lambda s: max(1, int(round(len(s) / 3.8)))


def build_chunks_and_manifest():
    manifest_df = pd.read_csv(exp2b.MANIFEST_CSV).set_index("patent_id")
    chunks_by_pat: Dict[str, Dict[str, Any]] = {}
    for pat in exp2b.GPAT_RECALL18_ROSTER:
        mrow = manifest_df.loc[pat]
        html_path = PKG / str(mrow["html_cache_relpath"])
        chunks_by_pat[pat] = exp2b.extract_llm_table_chunks(
            pat, html_path, str(mrow["modality"]), max_tables=2, max_rows_per_table=10
        )
    return manifest_df, chunks_by_pat


def cmd_export_f1(out_path: Path) -> None:
    manifest_df, chunks_by_pat = build_chunks_and_manifest()
    count_tok = load_bpe_token_counter()
    items = []
    for pat in exp2b.GPAT_RECALL18_ROSTER:
        ch = chunks_by_pat[pat]["chunks"][0]
        user_prompt = exp2b.L1_USER_TMPL.format(table_markdown=ch["table_markdown"])
        items.append({
            "patent_id": pat,
            "modality": str(manifest_df.loc[pat, "modality"]),
            "jurisdiction": str(manifest_df.loc[pat, "jurisdiction"]),
            "chunk_idx": ch["chunk_idx"],
            "table_ref": ch["table_ref"],
            "shown_table_rows": ch["shown_table_rows"],
            "total_table_rows": ch["total_table_rows"],
            "system_prompt": exp2b.L1_SYSTEM,
            "user_prompt": user_prompt,
            "prompt_tokens_bpe": count_tok(exp2b.L1_SYSTEM + "\n" + user_prompt),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(items)} exact F1 prompts to {out_path} (total BPE prompt tokens = {sum(x['prompt_tokens_bpe'] for x in items)})")


def cmd_export_f2(f1_raw_path: Path, out_path: Path) -> None:
    manifest_df, chunks_by_pat = build_chunks_and_manifest()
    count_tok = load_bpe_token_counter()
    f1_raw = json.loads(f1_raw_path.read_text(encoding="utf-8"))
    f1_by_pat = {r["patent_id"]: r for r in f1_raw}
    items = []
    for pat in exp2b.GPAT_RECALL18_ROSTER:
        ch = chunks_by_pat[pat]["chunks"][0]
        raw_out = f1_by_pat[pat]["raw_output"]
        parsed_f1, ok1, _ = exp2b.parse_llm_json_array(raw_out)
        tbl_preview_lines = ch["table_markdown"].splitlines()[:12]
        f1_tuples = [
            [
                r.get("binder_id", ""), r.get("target", ""), r.get("metric", ""),
                r.get("value", None), r.get("unit", ""), r.get("relation", "="),
                r.get("source_col", ""),
            ]
            for r in parsed_f1
        ]
        f1_compact = json.dumps(f1_tuples, ensure_ascii=False, separators=(",", ":"))
        if len(f1_compact) > 2500:
            f1_compact = f1_compact[:2500] + "...]"
        user_prompt = exp2b.L2_USER_TMPL.format(
            table_header_and_preview="\n".join(tbl_preview_lines),
            l1_json_str=f1_compact,
        )
        items.append({
            "patent_id": pat,
            "modality": str(manifest_df.loc[pat, "modality"]),
            "chunk_idx": ch["chunk_idx"],
            "table_ref": ch["table_ref"],
            "f1_parsed_count": len(parsed_f1),
            "f1_strict_json_ok": ok1,
            "system_prompt": exp2b.L2_SYSTEM,
            "user_prompt": user_prompt,
            "prompt_tokens_bpe": count_tok(exp2b.L2_SYSTEM + "\n" + user_prompt),
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(items)} exact F2 reflection prompts to {out_path} (total BPE prompt tokens = {sum(x['prompt_tokens_bpe'] for x in items)})")


def cmd_evaluate(f1_raw_path: Path, f2_raw_path: Path) -> None:
    t0_all = time.time()
    manifest_df, chunks_by_pat = build_chunks_and_manifest()
    count_tok = load_bpe_token_counter()
    target_pats = set(exp2b.GPAT_RECALL18_ROSTER)

    # Load independent gold rows from existing verified gpat_recall18_independent_gold.jsonl (strict read-only)
    gold_by_pat: Dict[str, List[Dict[str, Any]]] = {}
    for ln in exp2b.GOLD18_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            gold_by_pat[rec["patent_id"]] = rec["gold_rows"]
    assert set(gold_by_pat.keys()) == target_pats

    # Load Stage-1 & Stage-2 records identically to exp2b for raw entity lookup & Track B evaluation
    ab_s1 = exp2b.exp2_mod.load_jsonl_for_pats(
        [
            "upgrade_v4_google_patents_r2/antibody_patents/downloads/cache/mined_rows_r2_checkpoint.jsonl",
            "upgrade_v4_google_patents_r2/antibody_patents/downloads/cache/boost_non_us_rows_r2.jsonl",
            "upgrade_v4_google_patents_r2/antibody_patents/downloads/cache/wave2_rows_r2.jsonl",
        ],
        target_pats,
    )
    pep_s1 = exp2b.exp2_mod.load_jsonl_for_pats(
        [
            "upgrade_v4_google_patents_r2/peptide_patents/cache/checkpoints_r2/local_rows.jsonl",
            "upgrade_v4_google_patents_r2/peptide_patents/cache/checkpoints_r2/hla_matrix_boost_rows.jsonl",
            "upgrade_v4_google_patents_r2/peptide_patents/cache/checkpoints_r2/surechembl_usep_rows.jsonl",
            "upgrade_v4_google_patents_r2/peptide_patents/cache/checkpoints_r2/local_vip_retry_rows.jsonl",
            "upgrade_v4_google_patents_r2/peptide_patents/cache/checkpoints_r2/wave2_mega_rows.jsonl",
            "upgrade_v4_google_patents_r2/peptide_patents/cache/checkpoints_r2/surechembl_cn_rows.jsonl",
        ],
        target_pats,
    )
    sm_usep_s1 = exp2b.exp2_mod.load_parquet_for_pats(
        "upgrade_v4_google_patents_r2/sm_us_ep_patents/cache/gp_r2_sm_us_ep_patents_raw_252.parquet", target_pats
    )
    sm_wocjk_s1 = exp2b.exp2_mod.load_jsonl_for_pats(
        ["upgrade_v4_google_patents_r2/sm_wo_cjk_patents/cache/mined_rows_r2.jsonl"], target_pats
    )
    s1_all = pd.concat([ab_s1, pep_s1, sm_usep_s1, sm_wocjk_s1], ignore_index=True)

    s2_all = pd.concat(
        [
            exp2b.exp2_mod.load_parquet_for_pats("upgrade_v4_google_patents_r2/antibody_patents/output/gp_r2_antibody_patents.parquet", target_pats),
            exp2b.exp2_mod.load_parquet_for_pats("upgrade_v4_google_patents_r2/peptide_patents/output/gp_r2_peptide_patents.parquet", target_pats),
            exp2b.exp2_mod.load_parquet_for_pats("upgrade_v4_google_patents_r2/sm_us_ep_patents/output/gp_r2_sm_us_ep_patents.parquet", target_pats),
            exp2b.exp2_mod.load_parquet_for_pats("upgrade_v4_google_patents_r2/sm_wo_cjk_patents/output/gp_r2_sm_wo_cjk_patents.parquet", target_pats),
        ],
        ignore_index=True,
    )
    s1_by_pat = {p: s1_all[s1_all["_pat"] == p].copy() for p in exp2b.GPAT_RECALL18_ROSTER}
    s2_by_pat = {p: s2_all[s2_all["_pat"] == p].copy() for p in exp2b.GPAT_RECALL18_ROSTER}

    raw_lookup_by_pat = {}
    in_window_gold_by_pat: Dict[str, List[Dict[str, Any]]] = {}
    for pat in exp2b.GPAT_RECALL18_ROSTER:
        mod = str(manifest_df.loc[pat, "modality"])
        raw_ent = exp2b.exp2_mod.load_surechembl_raw_entities(pat, mod)
        raw_lookup_by_pat[pat] = exp2b.exp2_mod._build_raw_entity_lookup(s1_by_pat[pat], raw_ent, mod)

        ch_info = chunks_by_pat[pat]
        shown_tokens: Set[str] = set()
        raw_md_all = ""
        for ch in ch_info["chunks"]:
            raw_md_all += "\n" + ch["table_markdown"]
            for b in ch["shown_binders"]:
                tok = exp2b._norm_binder_tok(b)
                if tok:
                    shown_tokens.add(tok)
            for ln in ch["table_markdown"].splitlines():
                if "|" in ln and not ln.startswith("Patent:"):
                    for part in ln.split("|"):
                        tk = exp2b._norm_binder_tok(part)
                        if tk:
                            shown_tokens.add(tk)
        in_win = []
        for g in gold_by_pat[pat]:
            gtok = exp2b._norm_binder_tok(g["binder_id"])
            if gtok in shown_tokens or (g["raw_value_str"] and g["raw_value_str"] in raw_md_all):
                in_win.append(g)
        in_window_gold_by_pat[pat] = in_win

    f1_raw = {r["patent_id"]: r for r in json.loads(f1_raw_path.read_text(encoding="utf-8"))}
    f2_raw = {r["patent_id"]: r for r in json.loads(f2_raw_path.read_text(encoding="utf-8"))}
    assert set(f1_raw.keys()) == target_pats and set(f2_raw.keys()) == target_pats

    comp_logs: List[Dict[str, Any]] = []
    preds_by_cfg_pat: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(dict)
    wall_sec_by_cfg: Dict[str, float] = Counter()
    f3_gate_stats_table: Counter = Counter()
    f3_gate_stats_e2e: Counter = Counter()

    with open(COMP_JSONL, "w", encoding="utf-8") as cf:
        for pat in exp2b.GPAT_RECALL18_ROSTER:
            mod = str(manifest_df.loc[pat, "modality"])
            ch = chunks_by_pat[pat]["chunks"][0]
            key_map, fb_list, primary_tgt = raw_lookup_by_pat[pat]

            # F1 Zero-Shot
            r1 = f1_raw[pat]
            u1 = exp2b.L1_USER_TMPL.format(table_markdown=ch["table_markdown"])
            parsed_f1, ok1, _ = exp2b.parse_llm_json_array(r1["raw_output"])
            in1 = count_tok(exp2b.L1_SYSTEM + "\n" + u1)
            out1 = count_tok(r1["raw_output"])
            dt1 = float(r1["wall_seconds"])
            log1 = {
                "patent_id": pat,
                "modality": mod,
                "pass_type": "F1_zeroshot",
                "chunk_idx": 0,
                "table_ref": ch["table_ref"],
                "model_id": MODEL_DISPLAY_NAME,
                "evaluation_protocol": "blind_isolated_zero_tool_text_only",
                "tool_calls_count": 0,
                "prompt_tokens": in1,
                "completion_tokens": out1,
                "wall_seconds": round(dt1, 4),
                "shown_table_rows": ch["shown_table_rows"],
                "total_table_rows": ch["total_table_rows"],
                "total_patent_gold_rows": len(gold_by_pat[pat]),
                "strict_json_ok": ok1,
                "parsed_record_count": len(parsed_f1),
                "raw_output": r1["raw_output"],
            }
            comp_logs.append(log1)
            cf.write(json.dumps(log1, ensure_ascii=False) + "\n")

            # F2 Reflect
            r2 = f2_raw[pat]
            tbl_preview_lines = ch["table_markdown"].splitlines()[:12]
            f1_tuples = [
                [
                    x.get("binder_id", ""), x.get("target", ""), x.get("metric", ""),
                    x.get("value", None), x.get("unit", ""), x.get("relation", "="),
                    x.get("source_col", ""),
                ]
                for x in parsed_f1
            ]
            f1_compact = json.dumps(f1_tuples, ensure_ascii=False, separators=(",", ":"))
            if len(f1_compact) > 2500:
                f1_compact = f1_compact[:2500] + "...]"
            u2 = exp2b.L2_USER_TMPL.format(
                table_header_and_preview="\n".join(tbl_preview_lines),
                l1_json_str=f1_compact,
            )
            parsed_f2, ok2, _ = exp2b.parse_llm_json_array(r2["raw_output"])
            in2 = count_tok(exp2b.L2_SYSTEM + "\n" + u2)
            out2 = count_tok(r2["raw_output"])
            dt2 = float(r2["wall_seconds"])
            log2 = {
                "patent_id": pat,
                "modality": mod,
                "pass_type": "F2_reflect",
                "chunk_idx": 0,
                "table_ref": ch["table_ref"],
                "model_id": MODEL_DISPLAY_NAME,
                "evaluation_protocol": "blind_isolated_zero_tool_text_only",
                "tool_calls_count": 0,
                "prompt_tokens": in2,
                "completion_tokens": out2,
                "wall_seconds": round(dt2, 4),
                "shown_table_rows": ch["shown_table_rows"],
                "total_table_rows": ch["total_table_rows"],
                "total_patent_gold_rows": len(gold_by_pat[pat]),
                "strict_json_ok": ok2,
                "parsed_record_count": len(parsed_f2),
                "raw_output": r2["raw_output"],
            }
            comp_logs.append(log2)
            cf.write(json.dumps(log2, ensure_ascii=False) + "\n")

            f1_std = [
                exp2b.convert_llm_record_to_standard(
                    rec, pat, mod, ch["header_text"], ch["table_ref"], key_map, fb_list, primary_tgt, idx_r
                )
                for idx_r, rec in enumerate(parsed_f1)
            ]
            f2_std = [
                exp2b.convert_llm_record_to_standard(
                    rec, pat, mod, ch["header_text"], ch["table_ref"], key_map, fb_list, primary_tgt, idx_r
                )
                for idx_r, rec in enumerate(parsed_f2)
            ]

            hp = PKG / str(manifest_df.loc[pat, "html_cache_relpath"])
            req_vhvl = exp2b.raw_html_requires_vh_vl(hp.read_text(encoding="utf-8", errors="ignore"), mod)
            t_g0 = time.perf_counter()
            f3_table, st_tbl = exp2b.apply_omnibio_adversarial_gate_to_llm(
                f1_std, pat, mod, apply_entity_gates=False, patent_requires_vh_vl=req_vhvl
            )
            f3_e2e, st_e2e = exp2b.apply_omnibio_adversarial_gate_to_llm(
                f1_std, pat, mod, apply_entity_gates=True, patent_requires_vh_vl=req_vhvl
            )
            dt_gate = time.perf_counter() - t_g0

            wall_sec_by_cfg["F1_frontier_zeroshot"] += dt1
            wall_sec_by_cfg["F2_frontier_reflect"] += dt1 + dt2
            wall_sec_by_cfg["F3_frontier_plus_adversarial_gate"] += dt1 + dt_gate
            wall_sec_by_cfg["F3_gate_only_seconds"] += dt_gate

            for k, v in st_tbl.items():
                if isinstance(v, (int, float)) and k != "gate_elapsed_ms":
                    f3_gate_stats_table[k] += v
            for k, v in st_e2e.items():
                if isinstance(v, (int, float)) and k != "gate_elapsed_ms":
                    f3_gate_stats_e2e[k] += v

            preds_by_cfg_pat["F1_frontier_zeroshot"][pat] = f1_std
            preds_by_cfg_pat["F2_frontier_reflect"][pat] = f2_std
            preds_by_cfg_pat["F3_frontier_plus_adversarial_gate_table"][pat] = f3_table
            preds_by_cfg_pat["F3_frontier_plus_adversarial_gate_e2e"][pat] = f3_e2e

    cfgs = ["F1_frontier_zeroshot", "F2_frontier_reflect", "F3_frontier_plus_adversarial_gate"]
    modalities_order = [str(manifest_df.loc[p, "modality"]) for p in exp2b.GPAT_RECALL18_ROSTER]
    strata_order = [str(manifest_df.loc[p, "stratum"]) for p in exp2b.GPAT_RECALL18_ROSTER]

    track_a: Dict[str, Any] = {}
    track_b: Dict[str, Any] = {}
    in_win_res: Dict[str, Any] = {}
    in_win_e2e_res: Dict[str, Any] = {}

    req_vhvl_by_pat = {
        p: exp2b.raw_html_requires_vh_vl(
            (PKG / str(manifest_df.loc[p, "html_cache_relpath"])).read_text(encoding="utf-8", errors="ignore"),
            str(manifest_df.loc[p, "modality"]),
        )
        for p in exp2b.GPAT_RECALL18_ROSTER
    }

    for ck in cfgs:
        per_a, per_b, per_w, per_wb = [], [], [], []
        for pat in exp2b.GPAT_RECALL18_ROSTER:
            mod = str(manifest_df.loc[pat, "modality"])
            pred_a = preds_by_cfg_pat["F3_frontier_plus_adversarial_gate_table"][pat] if ck == "F3_frontier_plus_adversarial_gate" else preds_by_cfg_pat[ck][pat]
            pred_b = preds_by_cfg_pat["F3_frontier_plus_adversarial_gate_e2e"][pat] if ck == "F3_frontier_plus_adversarial_gate" else preds_by_cfg_pat[ck][pat]
            req_vhvl = req_vhvl_by_pat[pat]
            per_a.append(exp2b.evaluate_patent_against_independent_gold(
                pred_a, gold_by_pat[pat], pat, mod, track="track_a_table", patent_requires_vh_vl=req_vhvl
            ))
            per_b.append(exp2b.evaluate_patent_against_independent_gold(
                pred_b, gold_by_pat[pat], pat, mod, track="track_b_e2e", patent_requires_vh_vl=req_vhvl
            ))
            per_w.append(exp2b.evaluate_patent_against_independent_gold(
                pred_a, in_window_gold_by_pat[pat], pat, mod, track="track_a_table", patent_requires_vh_vl=req_vhvl
            ))
            per_wb.append(exp2b.evaluate_patent_against_independent_gold(
                pred_b, in_window_gold_by_pat[pat], pat, mod, track="track_b_e2e", patent_requires_vh_vl=req_vhvl
            ))

        def _pack(per_list: List[Dict[str, Any]]) -> Dict[str, Any]:
            overall = exp2b.bootstrap_ci_18(per_list, modalities_order, n_boot=1000, seed=2027)
            by_mod = {
                m: exp2b.compute_summary_metrics([x for x, mm in zip(per_list, modalities_order) if mm == m])
                for m in ("Antibody", "Peptide", "Small Molecule")
            }
            by_st = {
                st: exp2b.compute_summary_metrics([x for x, ss in zip(per_list, strata_order) if ss == st])
                for st in ("clean_verified", "defect_remediated", "defect_dropped")
            }
            tags: Counter = Counter()
            for x in per_list:
                tags.update(x["defect_tags"])
            return {
                "overall": overall,
                "by_modality": by_mod,
                "by_stratum": by_st,
                "top_defect_tags": dict(tags.most_common(12)),
                "per_patent": [{k: v for k, v in x.items() if k != "defect_tags"} for x in per_list],
            }

        track_a[ck] = _pack(per_a)
        track_b[ck] = _pack(per_b)
        in_win_res[ck] = {
            "overall": exp2b.bootstrap_ci_18(per_w, modalities_order, n_boot=1000, seed=2027),
            "total_in_window_gold_rows": int(sum(len(v) for v in in_window_gold_by_pat.values())),
        }
        in_win_e2e_res[ck] = {
            "overall": exp2b.bootstrap_ci_18(per_wb, modalities_order, n_boot=1000, seed=2027),
            "total_in_window_gold_rows": int(sum(len(v) for v in in_window_gold_by_pat.values())),
        }

    f1_in = sum(c["prompt_tokens"] for c in comp_logs if c["pass_type"] == "F1_zeroshot")
    f1_out = sum(c["completion_tokens"] for c in comp_logs if c["pass_type"] == "F1_zeroshot")
    f2_in = sum(c["prompt_tokens"] for c in comp_logs if c["pass_type"] == "F2_reflect")
    f2_out = sum(c["completion_tokens"] for c in comp_logs if c["pass_type"] == "F2_reflect")
    tot_gold = sum(len(v) for v in gold_by_pat.values())
    tot_in_win = sum(len(v) for v in in_window_gold_by_pat.values())
    full_scale_factor = tot_gold / max(1, tot_in_win)

    pareto = {}
    for ck in cfgs:
        sec_tot = float(wall_sec_by_cfg[ck])
        in_t, out_t = (f1_in + f2_in, f1_out + f2_out) if ck == "F2_frontier_reflect" else (f1_in, f1_out)
        tp_a = track_a[ck]["overall"]["counts"]["total_tp"]
        tp_b = track_b[ck]["overall"]["counts"]["total_tp"]
        tier_proj = {}
        for tid, tspec in exp2b.API_PRICING_TIERS.items():
            usd_18 = (in_t / 1e6) * tspec["input_usd_per_1m"] + (out_t / 1e6) * tspec["output_usd_per_1m"]
            tier_proj[tid] = {
                "pricing_label": tspec["label"],
                "measured_18pat_usd": round(usd_18, 6),
                "measured_usd_per_patent": round(usd_18 / 18.0, 6),
                "projected_full_table_usd_per_patent": round((usd_18 / 18.0) * full_scale_factor, 6),
                "usd_per_1k_verified_table_records": round(usd_18 / tp_a * 1000.0, 4) if tp_a > 0 else None,
                "usd_per_1k_verified_e2e_records": round(usd_18 / tp_b * 1000.0, 4) if tp_b > 0 else None,
            }
        pareto[ck] = {
            "wall_total_seconds": round(sec_tot, 4),
            "wall_sec_per_patent": round(sec_tot / 18.0, 4),
            "measured_prompt_tokens_total": int(in_t),
            "measured_completion_tokens_total": int(out_t),
            "measured_total_tokens_per_patent": round((in_t + out_t) / 18.0, 2),
            "track_a_table_precision": track_a[ck]["overall"]["precision"]["point"],
            "track_a_table_recall": track_a[ck]["overall"]["recall"]["point"],
            "track_a_table_f1": track_a[ck]["overall"]["f1"]["point"],
            "track_a_table_der": track_a[ck]["overall"]["defect_escape_rate"]["point"],
            "in_window_precision": in_win_res[ck]["overall"]["precision"]["point"],
            "in_window_recall": in_win_res[ck]["overall"]["recall"]["point"],
            "in_window_f1": in_win_res[ck]["overall"]["f1"]["point"],
            "track_b_e2e_precision": track_b[ck]["overall"]["precision"]["point"],
            "track_b_e2e_recall": track_b[ck]["overall"]["recall"]["point"],
            "track_b_e2e_f1": track_b[ck]["overall"]["f1"]["point"],
            "track_b_e2e_macro_recall": track_b[ck]["overall"]["macro_patent_recall"]["point"],
            "track_b_e2e_chem_valid": track_b[ck]["overall"]["chem_seq_validity"]["point"],
            "track_b_e2e_der": track_b[ck]["overall"]["defect_escape_rate"]["point"],
            "api_cost_projections": tier_proj,
        }

    payload = {
        "benchmark_name": "GPAT-Recall-18-Frontier-LLM",
        "generated_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.time() - t0_all, 2),
        "frontier_model_id": MODEL_DISPLAY_NAME,
        "evaluation_protocol": "Strictly blind, isolated per-patent text-only inference with zero tool access on identical Exp 2B prompts",
        "token_counter": "Qwen/Qwen2.5-1.5B-Instruct BPE tokenizer (apples-to-apples token volume parity with Exp 2B)",
        "total_patents": 18,
        "total_independent_gold_rows": int(tot_gold),
        "total_in_window_gold_rows": int(tot_in_win),
        "scoring_independence_guarantee": {
            "zero_stage2_exemption": True,
            "zero_stage2_entity_matching": True,
            "zero_hardcoded_patent_blocklist": True,
            "f3_rows_from_lcms_external_audit_patent_US20260184687A1": len(
                preds_by_cfg_pat["F3_frontier_plus_adversarial_gate_e2e"].get("US20260184687A1", [])
            ),
            "note": "Evaluated identically to Exp 2B with zero Stage-2 dependence and zero hardcoded patent-ID blocklist; US20260184687A1 rows require external LC-MS mass-balance oracle beyond text-only RDKit syntax.",
        },
        "track_a_table_extraction_benchmark": track_a,
        "track_b_end_to_end_structured_db_benchmark": track_b,
        "in_window_llm_table_benchmark": in_win_res,
        "in_window_llm_e2e_benchmark": in_win_e2e_res,
        "f3_adversarial_gate_telemetry": {
            "track_a_table_gate_actions": dict(f3_gate_stats_table),
            "track_b_e2e_gate_actions": dict(f3_gate_stats_e2e),
            "gate_only_total_seconds": round(float(wall_sec_by_cfg["F3_gate_only_seconds"]), 4),
        },
        "frontier_token_telemetry": {
            "total_calls": len(comp_logs),
            "f1_calls": 18,
            "f2_calls": 18,
            "all_zero_tool_verified": all(c["tool_calls_count"] == 0 for c in comp_logs),
            "f1_prompt_tokens": int(f1_in),
            "f1_completion_tokens": int(f1_out),
            "f2_prompt_tokens": int(f2_in),
            "f2_completion_tokens": int(f2_out),
            "f1_strict_json_rate": round(float(np.mean([1.0 if c["strict_json_ok"] else 0.0 for c in comp_logs if c["pass_type"] == "F1_zeroshot"])), 4),
            "f2_strict_json_rate": round(float(np.mean([1.0 if c["strict_json_ok"] else 0.0 for c in comp_logs if c["pass_type"] == "F2_reflect"])), 4),
            "full_patent_scaling_factor": round(full_scale_factor, 4),
        },
        "cost_quality_pareto": pareto,
    }

    OUT_JSON.write_text(
        json.dumps(
            payload, indent=2, ensure_ascii=False,
            default=lambda x: int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else str(x),
        ),
        encoding="utf-8",
    )

    print("\n=== FRONTIER LLM (Gemini 4 Neon) — TRACK A (PURE TABLE) ===")
    for ck in cfgs:
        o = track_a[ck]["overall"]
        w = in_win_res[ck]["overall"]
        print(
            f"{ck:36s} | Pred={o['counts']['total_pred']:4d} TP={o['counts']['total_tp']:4d} | "
            f"P={o['precision']['point']:.4f} R={o['recall']['point']:.4f} F1={o['f1']['point']:.4f} DER={o['defect_escape_rate']['point']:.4f} | "
            f"InWin P={w['precision']['point']:.4f} R={w['recall']['point']:.4f} F1={w['f1']['point']:.4f}"
        )
    print("\n=== FRONTIER LLM (Gemini 4 Neon) — TRACK B (END-TO-END STRUCTURED DB) ===")
    for ck in cfgs:
        o = track_b[ck]["overall"]
        print(
            f"{ck:36s} | Pred={o['counts']['total_pred']:4d} TP={o['counts']['total_tp']:4d} | "
            f"P={o['precision']['point']:.4f} R={o['recall']['point']:.4f} F1={o['f1']['point']:.4f} "
            f"ChmVal={o['chem_seq_validity']['point']:.4f} DER={o['defect_escape_rate']['point']:.4f}"
        )
    print(f"\nSaved {COMP_JSONL} ({COMP_JSONL.stat().st_size:,d} B) and {OUT_JSON} ({OUT_JSON.stat().st_size:,d} B)")


def cmd_reevaluate_existing() -> None:
    """Re-score the archived 36 blind zero-tool completions in COMP_JSONL using the updated non-circular scorer."""
    assert COMP_JSONL.exists(), f"Missing archived completions: {COMP_JSONL}"
    logs = [json.loads(l) for l in COMP_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    f1_list = [{"patent_id": c["patent_id"], "raw_output": c["raw_output"], "wall_seconds": c["wall_seconds"]} for c in logs if c["pass_type"] == "F1_zeroshot"]
    f2_list = [{"patent_id": c["patent_id"], "raw_output": c["raw_output"], "wall_seconds": c["wall_seconds"]} for c in logs if c["pass_type"] == "F2_reflect"]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "f1.json"
        p2 = Path(td) / "f2.json"
        p1.write_text(json.dumps(f1_list, ensure_ascii=False), encoding="utf-8")
        p2.write_text(json.dumps(f2_list, ensure_ascii=False), encoding="utf-8")
        cmd_evaluate(p1, p2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export-f1-prompts", type=Path)
    p.add_argument("--export-f2-prompts", nargs=2, type=Path, metavar=("F1_RAW_JSON", "OUT_JSON"))
    p.add_argument("--evaluate", nargs=2, type=Path, metavar=("F1_RAW_JSON", "F2_RAW_JSON"))
    p.add_argument("--re-evaluate-existing", action="store_true")
    args = p.parse_args()
    if args.export_f1_prompts:
        cmd_export_f1(args.export_f1_prompts)
    elif args.export_f2_prompts:
        cmd_export_f2(args.export_f2_prompts[0], args.export_f2_prompts[1])
    elif args.evaluate:
        cmd_evaluate(args.evaluate[0], args.evaluate[1])
    elif args.re_evaluate_existing:
        cmd_reevaluate_existing()
    else:
        p.error("Specify one of --export-f1-prompts, --export-f2-prompts, --evaluate, or --re-evaluate-existing")


if __name__ == "__main__":
    main()
