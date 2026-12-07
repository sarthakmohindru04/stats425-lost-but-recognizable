"""X1 (EXPLORATORY, added Nov 27 after seeing P3; not pre-registered).

Question: is RL's chance-level AUROC on base-only problems specific to problems RL lost,
or do all likelihood judges fail on hard problems (few correct base samples)?

(a) Difficulty-matched comparison. Difficulty = number of correct base samples in the
    problem's pool, binned 1 / 2-3 / 4-9 / 10+. Shared-problem bin means are reweighted to
    the base-only bin mix (direct standardisation); gap = base_only - shared_matched, with a
    stratified problem bootstrap (resample within group x bin), 2000 resamples, seed 0.
(b) Dose-response. Mean AUROC by RL's own solve count (0 = base-only, 1-8, 9-64, 65-127, 128)
    within difficulty bins: does RL's recognition rise with how often RL generates the answer?
"""
import numpy as np
import pandas as pd

from common import CACHE, save_table
from judge_lib import N_BOOT, SEED

SC = ["base_lp_mean", "rl_lp_mean", "small_lp_mean", "ratio_mean", "base_minus_small"]
DIFF_BINS = [0, 1, 3, 9, np.inf]
DIFF_LAB = ["1", "2-3", "4-9", "10+"]
RL_BINS = [-1, 0, 8, 64, 127, 128]
RL_LAB = ["0 (base-only)", "1-8", "9-64", "65-127", "128"]

a = pd.read_parquet(CACHE / "auroc_by_problem_fixed.parquet")
a = a[a.group.isin(["shared", "base_only"])].copy()
a["diff_bin"] = pd.cut(a.n_correct, DIFF_BINS, labels=DIFF_LAB)
a["rl_bin"] = pd.cut(a.rl_correct, RL_BINS, labels=RL_LAB)
a["rl_minus_small"] = a.rl_lp_mean - a.small_lp_mean
SCX = SC + ["rl_minus_small"]

# ---- (a) counts and bin means
cells = a.groupby(["group", "diff_bin"], observed=False)
tab = cells[SCX].mean()
tab.insert(0, "n_problems", cells.size())
print("(a) mean AUROC by group x difficulty bin (n correct base samples in pool):")
print(tab.round(3).to_string())
save_table(tab.reset_index(), "X1a_auroc_by_difficulty_bin")

w = a[a.group == "base_only"].diff_bin.value_counts(normalize=True).reindex(DIFF_LAB).fillna(0)


def matched_gap(df):
    bo = df[df.group == "base_only"][SCX].mean()
    sh = df[df.group == "shared"].groupby("diff_bin", observed=False)[SCX].mean().reindex(DIFF_LAB)
    sh_m = (sh.mul(w, axis=0)).sum() / w[sh.notna().all(axis=1)].sum()
    return bo, sh_m, bo - sh_m


bo, shm, gap = matched_gap(a)
rng = np.random.default_rng(SEED)
strata = [g.index.to_numpy() for _, g in a.groupby(["group", "diff_bin"], observed=True)]
boots = []
for _ in range(N_BOOT):
    idx = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
    boots.append(matched_gap(a.loc[idx])[2])
B = pd.DataFrame(boots)
res = pd.DataFrame({"base_only": bo, "shared_difficulty_matched": shm, "gap": gap,
                    "gap_lo": B.quantile(0.025), "gap_hi": B.quantile(0.975),
                    "shared_all": a[a.group == "shared"][SCX].mean()})
print("\n(a) base-only vs difficulty-matched shared problems (mean AUROC; gap = base_only - matched):")
print(res.round(3).to_string())
save_table(res.reset_index().rename(columns={"index": "score"}), "X1a_matched_gap")

# ---- (b) dose-response in RL solve count, within difficulty bins
g = a.groupby(["diff_bin", "rl_bin"], observed=True)
dr = g[["rl_lp_mean", "small_lp_mean", "base_lp_mean", "rl_minus_small"]].mean()
dr.insert(0, "n_problems", g.size())
print("\n(b) mean AUROC by difficulty bin x RL solve count (out of 128):")
print(dr.round(3).to_string())
save_table(dr.reset_index(), "X1b_dose_response")

# overall, ignoring difficulty
g2 = a.groupby("rl_bin", observed=True)
dr2 = g2[["rl_lp_mean", "small_lp_mean", "base_lp_mean", "rl_minus_small"]].mean()
dr2.insert(0, "n_problems", g2.size())
print("\n(b) by RL solve count, all difficulties:")
print(dr2.round(3).to_string())
