"""Settings come from config.toml, so a run is described by one file."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
CHECKPOINT = ARTIFACTS / "checkpoint.pt"
BUNDLE = ARTIFACTS / "bundle"
REPORTS = ROOT / "reports"


def load_config() -> dict:
    return tomllib.loads((ROOT / "config.toml").read_text())
