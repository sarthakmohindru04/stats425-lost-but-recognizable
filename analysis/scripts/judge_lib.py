"""Shared machinery for the judge analyses (handoff section 5.0).

- pool / usable problems
- conditional logit on z-scored predictors, converted back to the raw scale
- Wald tests on linear combinations
- within-problem AUROC (ties = 1/2) and problem-level bootstrap
"""
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from common import CACHE

SCORES = ["base_lp_mean", "rl_lp_mean", "small_lp_mean", "ratio_mean", "base_minus_small"]
N_BOOT = 2000
SEED = 0


def load_feat():
    d = pd.read_parquet(CACHE / "feat.parquet")
    # lenient labels with the same sci-notation fix (flip = fixed but not strict)
    d["y_lenient_fixed"] = (d.correct_lenient | (d.correct_fixed & ~d.correct_strict)).astype(int)
    return d


def analysis_pool(d, label="y_fixed", extra_mask=None):
    """Pool rows (5.0) restricted to usable problems, with `y` = chosen label.
    Usability is recomputed inside the (possibly restricted) pool."""
    p = d[d.in_pool].copy()
    if extra_mask is not None:
        p = p[extra_mask.loc[p.index]]
    p["y"] = p[label].astype(int)
    s = p.groupby("pid").y.agg(["sum", "size"])
    ok = s.index[(s["sum"] >= 1) & (s["sum"] < s["size"])]
    return p[p.pid.isin(ok)].copy()


def problem_group(d, label="y_fixed"):
    """Map pid -> group under the label version matching `label`."""
    ver = "strict" if label in ("y_strict", "y_lenient") else "fixed"
    return d.drop_duplicates("pid").set_index("pid")[f"group_{ver}"]


# ---------------------------------------------------------------- conditional logit
def fit_clogit(p, xcols, method="fast"):
    """Fit correct ~ xcols with problem fixed effects. Predictors are z-scored over the pool,
    then coefficients/covariance are converted back to the raw scale.
    method="fast": exact conditional logit from fast_clogit.py (same likelihood as statsmodels;
    estimates agree to 1e-12 on the primary model, ~150x faster); covariance = inverse Hessian.
    method="clogit": statsmodels ConditionalLogit. method="dummies": Logit with problem dummies."""
    X = p[xcols].to_numpy(float)
    mu, sd = X.mean(0), X.std(0, ddof=0)
    Z = (X - mu) / sd
    y = p.y.to_numpy()
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "fast":
            from fast_clogit import Packed, fit, hessian, negll_grad
            P = Packed(Z, y, p.pid.to_numpy())
            bz, _ = fit(P, np.zeros(Z.shape[1]))
            Cz = np.linalg.inv(hessian(P, bz))
            conv = bool(np.max(np.abs(negll_grad(bz, P)[1])) < 1e-3)
        elif method == "clogit":
            from statsmodels.discrete.conditional_models import ConditionalLogit
            mod = ConditionalLogit(y, Z, groups=p.pid.to_numpy())
            # Newton converges to |grad| ~ 1e-13; BFGS stopped early (|grad| ~ 1e-2) in testing
            res = mod.fit(disp=0, method="newton", maxiter=100)
            bz, Cz = np.asarray(res.params), np.asarray(res.cov_params())
            # ConditionalResults has no mle_retvals: check the score (gradient) instead
            conv = bool(np.max(np.abs(mod.score(bz))) < 1e-6)
        else:  # fallback: Logit with problem dummies
            import statsmodels.api as sm
            D = pd.get_dummies(p.pid, drop_first=False, dtype=float).to_numpy()
            res = sm.Logit(y, np.hstack([Z, D])).fit(disp=0, method="lbfgs", maxiter=2000)
            k = Z.shape[1]
            bz, Cz = np.asarray(res.params)[:k], np.asarray(res.cov_params())[:k, :k]
            conv = res.mle_retvals.get("converged", True)
    Dm = np.diag(1 / sd)
    b, C = Dm @ bz, Dm @ Cz @ Dm
    return dict(cols=list(xcols), b=b, cov=C, bz=bz, covz=Cz, sd=sd, n=len(p),
                n_groups=p.pid.nunique(), secs=time.time() - t0, converged=bool(conv), method=method)


def wald(fit, weights):
    """Two-sided Wald test of sum_i w_i * beta_i = 0 (raw scale). weights: {col: w}."""
    w = np.array([weights.get(c, 0.0) for c in fit["cols"]])
    est = w @ fit["b"]
    var = w @ fit["cov"] @ w
    chi2 = est ** 2 / var
    return dict(estimate=est, se=np.sqrt(var), chi2=chi2, p=stats.chi2.sf(chi2, 1))


def coef_table(fit):
    se = np.sqrt(np.diag(fit["cov"]))
    sez = np.sqrt(np.diag(fit["covz"]))
    z = fit["b"] / se
    return pd.DataFrame(dict(term=fit["cols"], beta_raw=fit["b"], se_raw=se,
                             ci_lo=fit["b"] - 1.96 * se, ci_hi=fit["b"] + 1.96 * se,
                             beta_per_sd=fit["bz"], se_per_sd=sez,
                             z=z, p=2 * stats.norm.sf(np.abs(z))))


def within_vif(p, xcols):
    """VIFs after subtracting each problem's mean from every predictor."""
    W = p[xcols] - p.groupby("pid")[xcols].transform("mean")
    R = np.corrcoef(W.to_numpy(float), rowvar=False)
    return pd.Series(np.diag(np.linalg.inv(R)), index=xcols), pd.DataFrame(R, index=xcols, columns=xcols)


# ---------------------------------------------------------------- AUROC
def auroc(y, s):
    """P(random correct outscores random wrong), ties = 1/2 (== sklearn roc_auc_score)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc_by_problem(p, score_cols):
    """One row per usable problem: AUROC of each score."""
    rows = []
    for pid, g in p.groupby("pid", sort=True):
        row = {"pid": pid, "benchmark": g.benchmark.iat[0], "n": len(g), "n_correct": int(g.y.sum())}
        for c in score_cols:
            row[c] = auroc(g.y.to_numpy(), g[c].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def boot_ci(values, stat=np.mean, n_boot=N_BOOT, seed=SEED):
    """Percentile 95% CI from resampling problems (rows of `values`) with replacement."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bs = np.array([stat(v[i]) for i in idx])
    return np.percentile(bs, [2.5, 97.5])
