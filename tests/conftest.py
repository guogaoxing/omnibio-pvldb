#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pytest configuration and shared read-only fixtures for OmniBio PVLDB Vol. 20 [Scalable Data Science] verification."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

PAPER_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PAPER_DIR.parent

if str(PAPER_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_DIR))


@pytest.fixture(scope="session")
def paper_dir() -> Path:
    return PAPER_DIR


@pytest.fixture(scope="session")
def workspace_root() -> Path:
    return WORKSPACE_ROOT


@pytest.fixture(scope="session")
def results_dir() -> Path:
    return PAPER_DIR / "results"


@pytest.fixture(scope="session")
def latex_dir() -> Path:
    return PAPER_DIR / "latex"


def _load_json(path: Path) -> Dict[str, Any]:
    assert path.exists(), f"Required artifact JSON missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    assert path.exists(), f"Required artifact JSONL missing: {path}"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="session")
def exp1_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp1_scalability_and_db_baselines.json")


@pytest.fixture(scope="session")
def exp1_steelman_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp1_steelman_and_hybrid.json")


@pytest.fixture(scope="session")
def exp2_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp2_patent_extraction_ablation.json")


@pytest.fixture(scope="session")
def exp2b_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp2b_independent_recall_and_llm.json")


@pytest.fixture(scope="session")
def gpat_recall18_jsonl(results_dir: Path) -> List[Dict[str, Any]]:
    return _load_jsonl(results_dir / "gpat_recall18_independent_gold.jsonl")


@pytest.fixture(scope="session")
def exp2b_llm_jsonl(results_dir: Path) -> List[Dict[str, Any]]:
    return _load_jsonl(results_dir / "exp2b_llm_completions.jsonl")


@pytest.fixture(scope="session")
def exp3_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp3_provenance_and_blinding_audit.json")


@pytest.fixture(scope="session")
def exp3b_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp3b_sidechannel_coarsening.json")


@pytest.fixture(scope="session")
def exp4_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp4_downstream_ml_results.json")


@pytest.fixture(scope="session")
def exp5_json(results_dir: Path) -> Dict[str, Any]:
    return _load_json(results_dir / "exp5_lakehouse_query_workloads.json")
