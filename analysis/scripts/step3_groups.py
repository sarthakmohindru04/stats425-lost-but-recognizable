"""Step 3: problem groups from all 128 samples per model, under two label versions:
  - strict: correct_strict (as graded, timeouts = not correct)
  - fixed:  correct_fixed  (strict + scientific-notation fix from step1b)

shared: base >= 1 & RL >= 1; base_only ("RL 0/128"): base >= 1 & RL = 0; rl_only; neither.
Usable = >= 1 correct and >= 1 wrong in the 5.0 pool (boxed, not timeout, n_scored > 0).
Writes cache/groups.parquet: one row per problem, columns suffixed _strict / _fixed.
"""
import numpy as np
import pandas as pd

from common import BROKEN_PIDS, CACHE, OUT, load_features, load_graded, save_table

g = load_graded()
lab = pd.read_parquet(OUT / "labels" / "labels_fixed.parquet")[["pid", "model", "sample", "correct_fixed"]]
g = g.merge(lab, on=["pid", "model", "sample"], validate="1:1")
g = g[~g.pid.isin(BROKEN_PIDS)].copy()
f = load_features()[["pid", "sample", "n_scored"]]

ORDER = {"shared": 0, "base_only": 1, "rl_only": 2, "neither": 3}
problems = None
summaries = []
for ver, col in [("strict", "correct_strict"), ("fixed", "correct_fixed")]:
    g["c"] = g[col] & ~g.grade_timeout
    cnt = g.groupby(["benchmark", "pid", "model"]).c.sum().unstack("model").reset_index()
    cnt.columns.name = None
    cnt = cnt.rename(columns={"base": "base_correct", "rl": "rl_correct"})
    cnt["group"] = np.select(
        [(cnt.base_correct > 0) & (cnt.rl_correct > 0),
         (cnt.base_correct > 0) & (cnt.rl_correct == 0),
         (cnt.base_correct == 0) & (cnt.rl_correct > 0)],
        ["shared", "base_only", "rl_only"], "neither")
    b = g[g.model == "base"].merge(f, on=["pid", "sample"], how="left", validate="1:1")
    pool = b[b.has_boxed & ~b.grade_timeout & (b.n_scored > 0)]
    pc = pool.groupby("pid").agg(pool_n=("c", "size"), pool_correct=("c", "sum")).reset_index()
    cnt = cnt.merge(pc, on="pid", how="left").fillna({"pool_n": 0, "pool_correct": 0})
    cnt[["pool_n", "pool_correct"]] = cnt[["pool_n", "pool_correct"]].astype(int)
    cnt["usable"] = (cnt.pool_correct >= 1) & (cnt.pool_correct < cnt.pool_n)

    s = cnt.groupby(["benchmark", "group"]).agg(problems=("pid", "size"), usable=("usable", "sum")).reset_index()
    t = cnt.groupby("group").agg(problems=("pid", "size"), usable=("usable", "sum")).reset_index()
    t.insert(0, "benchmark", "pooled")
    s = pd.concat([s, t], ignore_index=True)
    s.insert(0, "labels", ver)
    summaries.append(s)

    cnt = cnt.drop(columns="benchmark") if problems is not None else cnt
    cnt = cnt.rename(columns={c: f"{c}_{ver}" for c in cnt.columns if c not in ("pid", "benchmark")})
    problems = cnt if problems is None else problems.merge(cnt, on="pid", validate="1:1")

problems.to_parquet(CACHE / "groups.parquet", index=False)

summ = pd.concat(summaries, ignore_index=True)
summ = summ.sort_values(["labels", "benchmark", "group"],
                        key=lambda s: s.map(ORDER) if s.name == "group" else s)
save_table(summ, "step3_groups")
wide = summ.pivot_table(index=["benchmark", "group"], columns="labels", values=["problems", "usable"]).astype(int)
print(wide.to_string())

# base-only membership under each label version
bo = problems[(problems.group_strict == "base_only") | (problems.group_fixed == "base_only")]
bo = bo[["pid", "benchmark", "base_correct_strict", "rl_correct_strict", "group_strict",
         "base_correct_fixed", "rl_correct_fixed", "group_fixed", "usable_fixed"]]
bo = bo.sort_values(["benchmark", "base_correct_fixed"], ascending=[True, False])
save_table(bo, "step3_base_only_problems")
changed = bo[bo.group_strict != bo.group_fixed]
print(f"\nbase-only: strict {(bo.group_strict == 'base_only').sum()}, fixed {(bo.group_fixed == 'base_only').sum()}")
print("problems whose group changes under the fix:")
print(changed.to_string(index=False))
