from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
KB_DIR = DATA_DIR / "kb"
STORE_JSON = DATA_DIR / "store.json"
SCENARIOS = DATA_DIR / "scenarios.jsonl"
RETRIEVAL_CASES = DATA_DIR / "retrieval_cases.jsonl"
REPORTS_DIR = ROOT / "reports"
