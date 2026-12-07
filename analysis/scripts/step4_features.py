"""Step 4: per-sample feature table = features_main + base grades + fixed labels + groups + log_len.

Writes cache/feat.parquet with ALL base samples (no pool filter applied) and an
`in_pool` flag for the 5.0 analysis pool (boxed, not gt_broken, n_scored > 0, no timeout).
Label columns: y_strict (as graded), y_fixed (sci-notation fix), y_lenient.
Group columns: group_strict/usable_strict and group_fixed/usable_fixed.
"""
import numpy as np
import pandas as pd

from common import CACHE, OUT, load_features, load_graded

f = load_features()
g = load_graded()
gb = g[g.model == "base"].drop(columns=["model"])
assert len(f) == len(gb) == 98816

d = f.merge(gb.drop(columns=["benchmark"]), on=["pid", "sample"], how="inner", validate="1:1")
assert len(d) == 98816
assert (d.n_gen == d.n_tokens).all(), "generation lengths disagree"

lab = pd.read_parquet(OUT / "labels" / "labels_fixed.parquet")
lab = lab[lab.model == "base"][["pid", "sample", "correct_fixed"]]
d = d.merge(lab, on=["pid", "sample"], validate="1:1")

grp = pd.read_parquet(CACHE / "groups.parquet")
keep = ["pid"] + [f"{c}_{v}" for c in ("group", "usable", "rl_correct", "base_correct") for v in ("strict", "fixed")]
d = d.merge(grp[keep], on="pid", how="left")
assert d.group_strict.notna().sum() == len(d) - 128  # only math500-97 has no group

d["log_len"] = np.log(d.n_scored.where(d.n_scored > 0))
d["base_minus_small"] = d.base_lp_mean - d.small_lp_mean
d["base_minus_small_noeos"] = d.base_lp_mean_noeos - d.small_lp_mean_noeos
d["y_strict"] = d.correct_strict.astype(int)
d["y_fixed"] = d.correct_fixed.astype(int)
d["y_lenient"] = d.correct_lenient.astype(int)
d["in_pool"] = d.has_boxed & ~d.gt_broken & (d.n_scored > 0) & ~d.grade_timeout
d.to_parquet(CACHE / "feat.parquet", index=False)

p = d[d.in_pool]
print(f"all base samples: {len(d)}; in pool: {len(p)} ({len(p)/len(d):.1%})")
print("excluded: not boxed", (~d.has_boxed).sum(), "| broken", d.gt_broken.sum(),
      "| empty", (d.n_scored == 0).sum(), "| timeout", d.grade_timeout.sum())
for v in ("strict", "fixed"):
    u = p[p[f"usable_{v}"]]
    print(f"[{v}] pool rows in usable problems: {len(u)} | problems: {u.pid.nunique()}")
print("pool samples whose label changes:", (p.y_strict != p.y_fixed).sum())
