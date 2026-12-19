"""Reads config.toml from the project root. Every script takes its settings from here."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "config.toml", "rb") as f:
    CFG = tomllib.load(f)

RAW = ROOT / CFG["paths"]["raw"]
OUT = ROOT / CFG["paths"]["outputs"]

FORECAST_DATE = CFG["forecast"]["date"]
CURRENT_SEASON = CFG["forecast"]["current_season"]


def _settings(name):
    s = CFG["settings"][name]
    return (s["decay"], s["xg_weight"], s["ridge"])


PUBLISHED = _settings("published")   # (decay, xg_weight, ridge)
TUNED = _settings("tuned")

N_SIMS = CFG["simulation"]["n_sims"]
SEED = CFG["simulation"]["seed"]
