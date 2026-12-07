"""S2 (secondary, pre-registered): within-problem AUROC table.

Scores: base_lp_mean, rl_lp_mean, small_lp_mean, ratio_mean, base_minus_small, log_len alone.
Split: {shared, base_only} x {math500, minerva_math, pooled}. Mean AUROC over usable problems,
problem-bootstrap 95% CIs. Paired Wilcoxon on per-problem AUROC differences (pooled, per group):
base vs rl, rl vs ratio, base vs ratio, base vs small.

Labels: y_fixed (primary). Writes cache/auroc_by_problem_<labels>.parquet for later steps.
Usage: python step5_s2_auroc.py [y_fixed|y_strict|...]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import CACHE, save_table
from judge_lib import SCORES, analysis_pool, auroc_by_problem, boot_ci, load_feat, problem_group

S2_SCORES = SCORES + ["log_len"]
PAIRS = [("base_lp_mean", "rl_lp_mean"), ("rl_lp_mean", "ratio_mean"),
         ("base_lp_mean", "ratio_mean"), ("base_lp_mean", "small_lp_mean")]


def build_auc(d, label, extra_mask=None, scores=S2_SCORES):
    p = analysis_pool(d, label, extra_mask)
    a = auroc_by_problem(p, scores)
    a["group"] = a.pid.map(problem_group(d, label))
    ver = "strict" if label in ("y_strict", "y_lenient") else "fixed"
    meta = d.drop_duplicates("pid").set_index("pid")
    a["rl_correct"] = a.pid.map(meta[f"rl_correct_{ver}"])
    a["frac_correct"] = a.n_correct / a.n
    return a


def s2_table(a, scores=S2_SCORES):
    rows = []
    for grp in ["shared", "base_only"]:
        for bench in ["math500", "minerva_math", "pooled"]:
            x = a[a.group == grp] if bench == "pooled" else a[(a.group == grp) & (a.benchmark == bench)]
            row = {"group": grp, "benchmark": bench, "n_problems": len(x)}
            for s in scores:
                lo, hi = boot_ci(x[s]) if len(x) > 1 else (np.nan, np.nan)
                row[s] = x[s].mean()
                row[f"{s}_lo"], row[f"{s}_hi"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows)


def paired_tests(a):
    rows = []
    for grp in ["shared", "base_only"]:
        x = a[a.group == grp]
        for s1, s2 in PAIRS:
            diff = x[s1] - x[s2]
            lo, hi = boot_ci(diff)
            w = wilcoxon(diff)
            rows.append(dict(group=grp, comparison=f"{s1} - {s2}", n_problems=len(x),
                             mean_diff=diff.mean(), ci_lo=lo, ci_hi=hi, median_diff=diff.median(),
                             wilcoxon_p=w.pvalue))
    return pd.DataFrame(rows)


def fmt(t):
    out = t[["group", "benchmark", "n_problems"]].copy()
    for s in S2_SCORES:
        out[s] = [f"{m:.3f} [{l:.3f}, {h:.3f}]" for m, l, h in zip(t[s], t[f"{s}_lo"], t[f"{s}_hi"])]
    return out


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "y_fixed"
    slug = label.replace("y_", "")
    d = load_feat()
    a = build_auc(d, label)
    a.to_parquet(CACHE / f"auroc_by_problem_{slug}.parquet", index=False)
    t = s2_table(a)
    save_table(t, f"S2_auroc_table_{slug}")
    pt = paired_tests(a)
    save_table(pt, f"S2_paired_tests_{slug}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"labels = {label}\n")
    f = fmt(t)
    print(f[["group", "benchmark", "n_problems", "base_lp_mean", "rl_lp_mean", "small_lp_mean"]].to_string(index=False))
    print()
    print(f[["group", "benchmark", "ratio_mean", "base_minus_small", "log_len"]].to_string(index=False))
    print("\nPaired differences in per-problem AUROC (pooled benchmarks):")
    print(pt.round(4).to_string(index=False))
