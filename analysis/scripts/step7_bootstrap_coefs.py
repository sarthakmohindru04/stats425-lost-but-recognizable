"""Robustness (e): problem-bootstrap CIs for the P1/P2 coefficients, in place of model-based SEs.

2000 resamples of problems with replacement (seed 0), corrected labels, the same pool and
z-scaling as the primary fit (scaling fixed at the full-sample values so that every replicate is on
the same raw scale). Each replicate refits the exact conditional logit (fast_clogit.py), warm-started
at the full-sample estimate. Reports percentile 95% CIs and bootstrap SEs for each coefficient,
for P1's beta_base + beta_rl, and P2's beta_base; plus a Wald p-value using the bootstrap SE.
"""
import os

# one BLAS thread per process: 6 workers x multi-threaded BLAS oversubscribed the CPU (load ~48)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from common import CACHE, save_table
from fast_clogit import Packed, fit
from judge_lib import N_BOOT, SEED, analysis_pool, load_feat
from step5_primary import M1, M2

_P, _B0 = None, None


def _init(P, b0):
    global _P, _B0
    _P, _B0 = P, b0


def _one(idx):
    b, r = fit(_P.take(idx), _B0)
    return b if r.success or np.linalg.norm(r.jac) < 1e-3 else np.full_like(b, np.nan)


def bootstrap(p, cols, n_boot=N_BOOT, seed=SEED, workers=6):
    X = p[cols].to_numpy(float)
    sd = X.std(0)
    Z = (X - X.mean(0)) / sd
    P = Packed(Z, p.y.to_numpy(), p.pid.to_numpy())
    b0, _ = fit(P, np.zeros(len(cols)))
    G = P.Xp.shape[0]
    rng = np.random.default_rng(seed)
    idxs = [rng.integers(0, G, G) for _ in range(n_boot)]
    t0 = time.time()
    out = []
    with Pool(workers, initializer=_init, initargs=(P, b0)) as pool:
        for i, b in enumerate(pool.imap(_one, idxs, chunksize=10), 1):
            out.append(b)
            if i % 200 == 0:
                print(f"    {i}/{n_boot} ({time.time() - t0:.0f}s)", flush=True)
    B = np.array(out)
    print(f"  {cols}: {n_boot} refits in {time.time() - t0:.0f}s, failed {np.isnan(B).any(1).sum()}", flush=True)
    return b0 / sd, B / sd


def summarise(name, cols, b, B, combos):
    rows = []
    items = [(c, {c: 1}) for c in cols] + combos
    for label, w in items:
        wv = np.array([w.get(c, 0) for c in cols])
        est, bs = wv @ b, B @ wv
        bs = bs[~np.isnan(bs)]
        se = bs.std(ddof=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        z = est / se
        rows.append(dict(model=name, quantity=label, estimate=est, boot_se=se, ci_lo=lo, ci_hi=hi,
                         wald_p_boot_se=2 * stats.norm.sf(abs(z)), n_boot_ok=len(bs)))
    return rows


if __name__ == "__main__":
    d = load_feat()
    p = analysis_pool(d, "y_fixed")
    rows = []
    b1, B1 = bootstrap(p, M1)
    rows += summarise("M1", M1, b1, B1, [("P1: beta_base + beta_rl", {"base_lp_mean": 1, "rl_lp_mean": 1})])
    b2, B2 = bootstrap(p, M2)
    rows += summarise("M2", M2, b2, B2, [])
    out = pd.DataFrame(rows)
    save_table(out, "robustness_e_bootstrap_coefs")
    np.save(CACHE / "boot_M1.npy", B1)
    np.save(CACHE / "boot_M2.npy", B2)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
