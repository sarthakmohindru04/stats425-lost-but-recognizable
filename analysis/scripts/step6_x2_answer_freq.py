"""X2 (diagnostic from the original project-plan PDF; not in the handoff's pre-registered list).

Is the likelihood score "just majority vote"? Answer frequency of a sample = share of the problem's
pool samples with the same `pred` string. On usable problems (corrected labels, 5.0 pool):
  - AUROC of answer frequency itself (the majority-vote signal), shared vs base-only;
  - mean within-problem Spearman correlation of each score with answer frequency;
  - conditional logit correct ~ score + log(freq) + log_len, one score at a time: does the score
    still predict correctness once answer frequency is held fixed?
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import save_table
from judge_lib import analysis_pool, auroc_by_problem, boot_ci, coef_table, fit_clogit, load_feat, problem_group

SC = ["base_lp_mean", "rl_lp_mean", "small_lp_mean", "ratio_mean"]

d = load_feat()
p = analysis_pool(d, "y_fixed")
p["freq"] = p.groupby(["pid", "pred"]).y.transform("size") / p.groupby("pid").y.transform("size")
p["log_freq"] = np.log(p.freq)
grp = problem_group(d, "y_fixed")

a = auroc_by_problem(p, ["freq"] + SC)
a["group"] = a.pid.map(grp)
rho = (p.groupby("pid")
        .apply(lambda g: pd.Series({s: spearmanr(g[s], g.freq).statistic if g.freq.nunique() > 1 else np.nan
                                    for s in SC}), include_groups=False)
        .reset_index())
rho["group"] = rho.pid.map(grp)

rows = []
for g in ["shared", "base_only"]:
    x, r = a[a.group == g], rho[rho.group == g]
    lo, hi = boot_ci(x.freq)
    row = {"group": g, "n_problems": len(x), "auroc_answer_freq": x.freq.mean(), "lo": lo, "hi": hi}
    for s in SC:
        row[f"auroc_{s}"] = x[s].mean()
        row[f"spearman_{s}_vs_freq"] = r[s].mean()
    rows.append(row)
t1 = pd.DataFrame(rows)
save_table(t1, "X2_answer_frequency")

fits = []
for s in SC:
    f = fit_clogit(p, [s, "log_freq", "log_len"])
    c = coef_table(f)
    c.insert(0, "score", s)
    fits.append(c)
t2 = pd.concat(fits, ignore_index=True)
save_table(t2, "X2_clogit_score_plus_freq")

pd.set_option("display.width", 250)
print(t1.round(3).T.to_string())
print("\ncorrect ~ score + log(answer freq) + log_len (per-SD coefficients):")
print(t2[["score", "term", "beta_per_sd", "se_per_sd", "z", "p"]].round(4).to_string(index=False))
