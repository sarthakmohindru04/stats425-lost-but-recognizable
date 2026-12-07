"""Step 2: reproduce Yue et al. (pipeline check).

- pass@k, k = 1..128, unbiased estimator, LENIENT grader (timeouts = wrong), both models,
  both benchmarks, math500-97 excluded.
- Coverage split at k = 128 (lenient), to compare with the paper's Table 2
  (paper: 3.6% of MATH500 problems base-only for this pair).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BENCHES, BENCH_LABEL, BROKEN_PIDS, FIGS, KS, load_graded, pass_at_k, save_table

g = load_graded()
g = g[~g.pid.isin(BROKEN_PIDS)]
assert not g.gt_broken.any()

# per-problem correct counts (lenient; timeouts are already False in correct_lenient? enforce it)
g["c_len"] = g.correct_lenient & ~g.grade_timeout
cnt = g.groupby(["benchmark", "model", "pid"]).agg(n=("c_len", "size"), c=("c_len", "sum")).reset_index()
assert (cnt.n == 128).all(), cnt.n.value_counts()

rows = []
for (b, m), d in cnt.groupby(["benchmark", "model"]):
    for k in KS:
        rows.append(dict(benchmark=b, model=m, k=k, pass_at_k=pass_at_k(128, d.c.values, k).mean(), n_problems=len(d)))
pk = pd.DataFrame(rows)
wide = pk.pivot_table(index=["benchmark", "k"], columns="model", values="pass_at_k").reset_index()
wide["base_minus_rl"] = wide.base - wide.rl
save_table(wide.round(4), "step2_passk_lenient")
print(wide.round(3).to_string(index=False))

# crossing point: smallest k where base >= rl
for b in BENCHES:
    w = wide[wide.benchmark == b]
    cross = w[w.base >= w.rl].k.min()
    print(f"{b}: base >= RL first at k = {cross}")

# coverage split at k = 128 (lenient)
cov = cnt.pivot_table(index=["benchmark", "pid"], columns="model", values="c").reset_index()
cov["group"] = np.select(
    [(cov.base > 0) & (cov.rl > 0), (cov.base > 0) & (cov.rl == 0), (cov.base == 0) & (cov.rl > 0)],
    ["shared", "base_only", "rl_only"], "neither")
split = cov.groupby("benchmark").group.value_counts().unstack(fill_value=0)
split = split[["shared", "base_only", "rl_only", "neither"]]
split_pct = (split.div(split.sum(axis=1), axis=0) * 100).round(1).add_suffix("_pct")
split_out = pd.concat([split, split_pct], axis=1).reset_index()
save_table(split_out, "step2_coverage_split_lenient")
print("\nCoverage split at k=128 (lenient):\n", split_out.to_string(index=False))

# figure: pass@k curves
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
for ax, b in zip(axes, BENCHES):
    for m, color, lab in [("base", "#2a6fdb", "Base (Qwen2.5-7B)"), ("rl", "#d9480f", "RL (SimpleRL-Zoo)")]:
        d = pk[(pk.benchmark == b) & (pk.model == m)]
        ax.plot(d.k, d.pass_at_k, "o-", color=color, label=lab, ms=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_title(BENCH_LABEL[b])
    ax.set_xlabel("k")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("pass@k (lenient grader)")
axes[0].legend(frameon=False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIGS / f"step2_passk.{ext}", dpi=200)
print("saved figure")
