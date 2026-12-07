"""S1, S5 and robustness (a)-(d) for P1-P3 and S2 (handoff 5.2). Robustness (e) is in
step7_bootstrap_coefs.py.

Variants (all with corrected `fixed` labels unless stated):
  primary        as in step5_primary
  S5_math500     P1-P3 on MATH500 only (Holm within benchmark)
  S5_minerva     P1-P3 on Minerva Math only
  a_noeos        scores without the final EOS token (*_noeos)
  b_lenient      lenient grader (+ the same sci-notation fix); problem groups unchanged
  c_excl_trunc   truncated and stop-word-trimmed samples excluded
  d_len_resid    each score regressed on log_len within benchmark (pool rows), residual used,
                 log_len dropped from the models
  f_strict       original strict labels (as graded), no fix
"""
import numpy as np
import pandas as pd

from common import save_table
from judge_lib import load_feat
from step5_primary import M1, M2, run_primary
from step5_s2_auroc import S2_SCORES, build_auc, s2_table

SC5 = ["base_lp_mean", "rl_lp_mean", "small_lp_mean", "ratio_mean", "base_minus_small"]

d0 = load_feat()


def noeos(d):
    d = d.copy()
    for s in SC5:
        d[s] = d[f"{s}_noeos"]
    d["in_pool"] = d.in_pool & d[SC5].notna().all(axis=1)
    return d


def len_resid(d):
    d = d.copy()
    for b, idx in d.groupby("benchmark").groups.items():
        x = d.loc[idx]
        fit = x[x.in_pool]
        X = np.column_stack([np.ones(len(fit)), fit.log_len])
        for s in SC5:
            coef, *_ = np.linalg.lstsq(X, fit[s].to_numpy(), rcond=None)
            d.loc[idx, s] = x[s] - (coef[0] + coef[1] * x.log_len)
    return d


VARIANTS = [
    ("primary", d0, "y_fixed", None, M1, M2, S2_SCORES),
    ("S5_math500", d0[d0.benchmark == "math500"], "y_fixed", None, M1, M2, S2_SCORES),
    ("S5_minerva", d0[d0.benchmark == "minerva_math"], "y_fixed", None, M1, M2, S2_SCORES),
    ("a_noeos", noeos(d0), "y_fixed", None, M1, M2, S2_SCORES),
    ("b_lenient", d0, "y_lenient_fixed", None, M1, M2, S2_SCORES),
    ("c_excl_trunc", d0, "y_fixed", ~d0.truncated & ~d0.stopword_trimmed, M1, M2, S2_SCORES),
    ("d_len_resid", len_resid(d0), "y_fixed", None, M1[:-1], M2[:-1], SC5),
    ("f_strict", d0, "y_strict", None, M1, M2, S2_SCORES),
]

rows, s2rows = [], []
for name, d, label, mask, m1, m2, scores in VARIANTS:
    r, det = run_primary(d, label, name, m1=m1, m2=m2, extra_mask=mask)
    r["variant"] = name
    rows.append(r)
    a = build_auc(d, label, extra_mask=mask, scores=scores)
    t = s2_table(a, scores)
    t = t[t.benchmark == "pooled"] if not name.startswith("S5") else t[t.benchmark != "pooled"]
    t.insert(0, "variant", name)
    s2rows.append(t)
    print(f"{name:13s} rows {r['n_rows']:6d} probs {r['n_problems']:4d} | "
          f"P1 b_base {r['P1_beta_base']:6.2f} b_rl {r['P1_beta_rl']:5.2f} sum p={r['P1_p']:.1e} | "
          f"P2 b_base {r['P2_beta_base']:6.2f} (SE {r['P2_se']:.2f}) p={r['P2_p']:.2f} | "
          f"P3 n={r['P3_n']} mean {r['P3_mean']:.3f} med {r['P3_median']:.3f} p={r['P3_p']:.2f}", flush=True)

R = pd.DataFrame(rows)
cols = ["variant", "n_rows", "n_problems", "P1_beta_base", "P1_beta_rl", "P1_sum", "P1_se", "P1_chi2", "P1_p",
        "P1_p_holm", "P1_reject", "P2_beta_base", "P2_se", "P2_p", "P2_p_holm", "P2_reject", "P2_vif_base",
        "P2_vif_small", "P3_n", "P3_mean", "P3_mean_lo", "P3_mean_hi", "P3_median", "P3_median_lo",
        "P3_median_hi", "P3_p", "P3_p_holm", "P3_reject"]
save_table(R[cols], "robustness_P1_P3")
S2 = pd.concat(s2rows, ignore_index=True)
save_table(S2, "robustness_S2")

pd.set_option("display.width", 250)
show = S2[["variant", "group", "benchmark", "n_problems"] + [s for s in SC5 if s in S2.columns]]
print("\nS2 mean AUROC by variant (pooled; per benchmark for S5):")
print(show.round(3).to_string(index=False))
