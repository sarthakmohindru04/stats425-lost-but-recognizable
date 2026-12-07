"""Slide-ready figures (simplified; the full figures stay in figures/ for the report).

fig1_passk_corrected      pass@k, lenient grader + sci-notation fix, base vs RL, both benchmarks
fig2_auroc_shared_vs_bo   within-problem AUROC (mean, 95% CI) per score, shared vs base-only
fig3_selection_vs_k       5 selectors: oracle, RL majority, base majority, best base selector, random
fig4_p1_coefs_by_bench    M1 coefficients (per SD) for base and RL: pooled / MATH500 / Minerva

Palette: reference categorical slots 1-3 (blue #257de0, orange #f47230, aqua #00b894; documented as
passing all-pairs CVD checks), neutral grey/black for reference lines. Lines are direct-labelled.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BENCH_LABEL, BENCHES, BROKEN_PIDS, FIGS, KS, OUT, TABLES, load_graded, pass_at_k
from judge_lib import analysis_pool, coef_table, fit_clogit, load_feat

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SLIDES = FIGS / "slides"
SLIDES.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(SLIDES / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=10.5, color=INK)
    ax.plot([x], [y], "o", color=color, ms=6, mec="white", mew=1.5, zorder=5)


# ---------------------------------------------------------------- fig1
g = load_graded()
lab = pd.read_parquet(OUT / "labels" / "labels_fixed.parquet")[["pid", "model", "sample", "correct_fixed", "correct_strict"]]
g = g.merge(lab.drop(columns="correct_strict"), on=["pid", "model", "sample"])
g = g[~g.pid.isin(BROKEN_PIDS)]
g["c"] = (g.correct_lenient | (g.correct_fixed & ~g.correct_strict)) & ~g.grade_timeout
cnt = g.groupby(["benchmark", "model", "pid"]).c.sum().reset_index()
rows = [dict(benchmark=b, model=m, k=k, v=pass_at_k(128, d.c.values, k).mean())
        for (b, m), d in cnt.groupby(["benchmark", "model"]) for k in KS]
pk = pd.DataFrame(rows)
pk.to_csv(TABLES / "slides_passk_lenient_fixed.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for ax, b in zip(axes, BENCHES):
    for m, col, name in [("base", BLUE, "Base"), ("rl", ORANGE, "RL")]:
        d = pk[(pk.benchmark == b) & (pk.model == m)]
        ax.plot(d.k, d.v, "-", color=col, lw=2)
        ax.plot(d.k, d.v, "o", color=col, ms=5, mec="white", mew=1)
        end_label(ax, 128, d.v.iloc[-1], f"{name} {d.v.iloc[-1]:.2f}", col, dy=7 if m == "base" else -7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlim(0.8, 400)
    ax.set_title(BENCH_LABEL[b], color=INK, loc="left", fontsize=13)
    ax.set_xlabel("k samples")
axes[0].set_ylabel("pass@k")
fig.suptitle("Base overtakes RL at large k: from k = 16 on MATH500, k = 32 on Minerva", x=0.01, ha="left", fontsize=14, color=INK)
fig.text(0.01, -0.04, "Qwen2.5-7B vs SimpleRL-Zoo, 128 samples/problem; lenient grader with the "
         "scientific-notation fix.", fontsize=9, color=INK2)
fig.tight_layout()
save(fig, "fig1_passk_corrected")

# ---------------------------------------------------------------- fig2
t = pd.read_csv(TABLES / "S2_auroc_table_fixed.csv")
t = t[t.benchmark == "pooled"].set_index("group")
scores = [("base_lp_mean", "Base 7B likelihood"), ("small_lp_mean", "0.5B likelihood (fluency)"),
          ("rl_lp_mean", "RL likelihood"), ("ratio_mean", "Log-ratio (RL − base)")]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
ys = np.arange(len(scores))[::-1]
for (grp, col, name, off) in [("shared", BLUE, "Shared problems", 0.14), ("base_only", ORANGE, "Base-only (RL 0/128)", -0.14)]:
    n = int(t.loc[grp, "n_problems"])
    for y, (s, _) in zip(ys, scores):
        m, lo, hi = t.loc[grp, s], t.loc[grp, f"{s}_lo"], t.loc[grp, f"{s}_hi"]
        ax.plot([lo, hi], [y + off] * 2, color=col, lw=2.2, solid_capstyle="round")
        ax.plot([m], [y + off], "o", color=col, ms=8, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{m:.2f}", (hi, y + off), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=INK)
    ax.plot([], [], "o-", color=col, label=f"{name} (n = {n})")
ax.axvline(0.5, color=INK2, lw=1, ls="--")
ax.text(0.5, ys[0] + 0.55, "chance", ha="center", fontsize=9, color=INK2)
ax.set_yticks(ys, [lbl for _, lbl in scores])
ax.set_xlim(0.38, 0.72)
ax.set_ylim(-0.6, len(scores) - 0.3)
ax.set_xlabel("Within-problem AUROC: P(correct sample outscores wrong one)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper left", fontsize=10)
ax.set_title("Every likelihood judge drops to near chance on problems RL lost", loc="left", fontsize=13, color=INK)
fig.text(0.01, -0.03, "Mean over problems, problem-bootstrap 95% CI. Boxed base samples only; corrected strict labels.",
         fontsize=9, color=INK2)
fig.tight_layout()
save(fig, "fig2_auroc_shared_vs_baseonly")

# ---------------------------------------------------------------- fig3
c = pd.read_csv(TABLES / "S4_accuracy_vs_k.csv")
panels = [("all", "math500", "MATH500 (499 problems)"), ("all", "minerva_math", "Minerva Math (272)"),
          ("base_only", "pooled", "Base-only problems (31)")]
series = [("rl_majority", ORANGE, "RL majority vote", "-"), ("base_majority", BLUE, "Base majority vote", "-"),
          ("wvote_ratio_mean", AQUA, "Ratio-weighted vote", "-"), ("base_random", "#9c9c9c", "Random base sample", "-")]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (sub, b, title) in zip(axes, panels):
    x = c[(c.subset == sub) & (c.benchmark == b)]
    ax.plot(x.k, x.oracle, "--", color=INK, lw=1.6)
    end_label(ax, 128, x.oracle.iloc[-1], f"Oracle {x.oracle.iloc[-1]:.2f}", INK)
    ends = []
    for s, col, name, ls in series:
        if sub == "base_only" and s == "rl_majority":
            continue
        ax.plot(x.k, x[s], ls, color=col, lw=2)
        ends.append((x[s].iloc[-1], name, col))
    # spread end labels so they do not collide
    ends.sort()
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    placed = []
    for v, name, col in ends:
        yy = v if not placed else max(v, placed[-1] + 0.055 * span)
        placed.append(yy)
        ax.plot([128], [v], "o", color=col, ms=6, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{name} {v:.2f}", (128, v), xytext=(140, yy), textcoords="data", va="center",
                    fontsize=9.5, color=INK, annotation_clip=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 128], ["1", "4", "16", "128"])
    ax.minorticks_off()
    ax.set_xlim(0.8, 128 * 1.15)
    ax.set_title(title, loc="left", fontsize=12.5, color=INK)
    ax.set_xlabel("k base samples")
axes[0].set_ylabel("accuracy of the picked answer")
fig.suptitle("No selector over base samples beats RL majority vote; on base-only problems all are at chance",
             x=0.01, ha="left", fontsize=14, color=INK)
fig.text(0.01, -0.04, "200 random size-k subsets per problem; boxed samples only; weighted vote: "
         "w = exp((s − max s)/0.05). Base-only panel: RL majority = 0 by definition.", fontsize=9, color=INK2)
fig.tight_layout(w_pad=8)
save(fig, "fig3_selection_vs_k")

# ---------------------------------------------------------------- fig4
d = load_feat()
rows = []
for name, sub in [("Pooled", d), ("MATH500", d[d.benchmark == "math500"]), ("Minerva", d[d.benchmark == "minerva_math"])]:
    p = analysis_pool(sub, "y_fixed")
    f = fit_clogit(p, ["base_lp_mean", "rl_lp_mean", "log_len"])
    ct = coef_table(f).set_index("term")
    for term in ["base_lp_mean", "rl_lp_mean"]:
        rows.append(dict(fit=name, term=term, b=ct.loc[term, "beta_per_sd"], se=ct.loc[term, "se_per_sd"],
                         n=p.pid.nunique()))
cf = pd.DataFrame(rows)
cf.to_csv(TABLES / "slides_p1_coefs_per_sd_by_benchmark.csv", index=False)
fig, ax = plt.subplots(figsize=(8.6, 3.8))
fits = ["Pooled", "MATH500", "Minerva"]
ys = np.arange(len(fits))[::-1]
for term, col, name, off in [("base_lp_mean", BLUE, "β base likelihood", 0.13), ("rl_lp_mean", ORANGE, "β RL likelihood", -0.13)]:
    for y, fn in zip(ys, fits):
        r = cf[(cf.fit == fn) & (cf.term == term)].iloc[0]
        ax.plot([r.b - 1.96 * r.se, r.b + 1.96 * r.se], [y + off] * 2, color=col, lw=2.2, solid_capstyle="round")
        ax.plot([r.b], [y + off], "o", color=col, ms=8, mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{r.b:+.2f}", (r.b + 1.96 * r.se, y + off), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=INK)
    ax.plot([], [], "o-", color=col, label=name)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(ys, [f"{fn} ({cf[cf.fit == fn].n.iloc[0]} problems)" for fn in fits])
ax.set_xlabel("Conditional-logit coefficient per SD (problem fixed effects, + log length)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper left", fontsize=10)
ax.set_title("The KL theory predicts β_RL = −β_base; the data never agree", loc="left", fontsize=13, color=INK)
fig.text(0.01, -0.04, "Model-based 95% CIs. Test of β_base + β_RL = 0 rejected pooled and in each benchmark.",
         fontsize=9, color=INK2)
fig.tight_layout()
save(fig, "fig4_p1_coefs_by_benchmark")
print("saved slide figures to", SLIDES)
