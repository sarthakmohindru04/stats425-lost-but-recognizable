"""Shared paths, loaders and helpers for the STATS 425 analysis.

Run every script from the project root with the stats425 conda env, e.g.
    python -I analysis/scripts/step2_passk.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "stats425_main"
OUT = ROOT / "analysis"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
CACHE = OUT / "cache"
for d in (TABLES, FIGS, CACHE):
    d.mkdir(parents=True, exist_ok=True)

BENCHES = ["math500", "minerva_math"]
BENCH_LABEL = {"math500": "MATH500", "minerva_math": "Minerva Math"}
BROKEN_PIDS = {"math500-97"}
KS = [1, 2, 4, 8, 16, 32, 64, 128]


def load_graded() -> pd.DataFrame:
    g = pd.read_parquet(DATA / "graded_main.parquet")
    return g


def load_features() -> pd.DataFrame:
    return pd.read_parquet(DATA / "features_main.parquet")


def pass_at_k(n: int, c: np.ndarray, k: int) -> np.ndarray:
    """Unbiased pass@k estimator 1 - C(n-c, k) / C(n, k), vectorised over c."""
    c = np.asarray(c)
    out = np.ones(c.shape, dtype=float)
    mask = (n - c) >= k
    # product form avoids huge binomials: prod_{i=n-c+1}^{n} (1 - k/i)
    for idx in np.flatnonzero(mask):
        ci = c.flat[idx]
        out.flat[idx] = 1.0 - np.prod(1.0 - k / np.arange(n - ci + 1, n + 1))
    return out


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    p = TABLES / f"{name}.csv"
    df.to_csv(p, index=index)
    return p
