"""S3 + S4 (secondary, pre-registered): selection.

Labels: fixed (strict + sci-notation fix). A picked answer is correct if its `pred` string is
graded correct for that problem (pred-level map built from all non-timeout base and RL grades);
preds seen only in timed-out samples count as wrong.

S3  Top-1 rescue on base-only usable problems, using the 5.0 analysis pool (boxed, no timeouts,
    non-empty). For each score: is the highest-scoring pool sample correct? Ties broken at random
    (seed 0). Compared with chance (mean c/n in pool) and base majority vote over the pool.

S4  Selection accuracy vs k in {1,2,4,...,128}, all non-broken problems, per benchmark.
    For each problem: 200 random size-k subsets of base's 128 samples (seed 0); only boxed samples
    in a subset are eligible (none boxed -> wrong); grade timeouts count as wrong (paper parity).
    Selectors: base random (exact expectation over the subset's boxed samples), base majority vote,
    argmax of base/rl/small/ratio, weighted votes (s = base, rl, ratio; w = exp((s - max s)/0.05)),
    RL majority vote (same procedure on RL's samples), RL single (RL pass@1), oracle (base pass@k).
    Ties are broken at random: each subset is a random permutation and the first maximum wins.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BENCH_LABEL, BENCHES, BROKEN_PIDS, CACHE, FIGS, KS, OUT, load_graded, pass_at_k, save_table
from judge_lib import N_BOOT, SEED, boot_ci, load_feat

N_SUB = 200
TAU = 0.05
ARGMAX = ["base_lp_mean", "rl_lp_mean", "small_lp_mean", "ratio_mean"]
WVOTE = ["base_lp_mean", "rl_lp_mean", "ratio_mean"]

d = load_feat()
d = d[~d.pid.isin(BROKEN_PIDS)].copy()
g = load_graded()
lab = pd.read_parquet(OUT / "labels" / "labels_fixed.parquet")[["pid", "model", "sample", "correct_fixed"]]
g = g.merge(lab, on=["pid", "model", "sample"], validate="1:1")
g = g[~g.pid.isin(BROKEN_PIDS)]
rl = g[g.model == "rl"].copy()

# pred-level correctness map per problem (non-timeout grades from both models)
ok = g[~g.grade_timeout & g.pred.notna()]
pred_ok = ok.groupby(["pid", "pred"]).correct_fixed.any()
pred_ok = {k: bool(v) for k, v in pred_ok.items()}


def pred_correct(pid, preds):
    return np.array([pred_ok.get((pid, p), False) for p in preds])


groups = pd.read_parquet(CACHE / "groups.parquet").set_index("pid")


# ============================================================ S3
def s3():
    p = d[d.in_pool].copy()
    p["y"] = p.y_fixed
    bo_pids = groups.index[(groups.group_fixed == "base_only") & groups.usable_fixed]
    rng = np.random.default_rng(SEED)
    rows = []
    for pid in sorted(bo_pids):
        x = p[p.pid == pid]
        x = x.iloc[rng.permutation(len(x))]            # random order -> random tie-break
        pc = pred_correct(pid, x.pred.values)
        row = {"pid": pid, "benchmark": x.benchmark.iat[0], "n_pool": len(x), "n_correct": int(x.y.sum()),
               "chance": x.y.mean()}
        for s in ARGMAX + ["base_minus_small", "log_len"]:
            row[f"top1_{s}"] = bool(pc[np.argmax(x[s].values)])
        vc = x.pred.value_counts(sort=False)
        top = vc[vc == vc.max()].index.to_numpy()
        row["base_majority"] = pred_ok.get((pid, top[rng.integers(len(top))]), False)
        rows.append(row)
    r = pd.DataFrame(rows)
    cols = ["chance", "base_majority"] + [c for c in r.columns if c.startswith("top1_")]
    out = []
    for bench in ["math500", "minerva_math", "pooled"]:
        x = r if bench == "pooled" else r[r.benchmark == bench]
        for c in cols:
            v = x[c].astype(float)
            lo, hi = boot_ci(v)
            out.append(dict(benchmark=bench, selector=c, n_problems=len(x), rate=v.mean(), ci_lo=lo, ci_hi=hi,
                            n_rescued=(int(v.sum()) if c != "chance" else np.nan)))
    out = pd.DataFrame(out)
    save_table(r, "S3_per_problem")
    save_table(out, "S3_top1_rescue")
    print("S3: top-1 rescue on base-only usable problems (fixed labels)")
    print(out.round(3).to_string(index=False))


# ============================================================ S4
def majority(codes_sub, elig, ncode, rng, weights=None):
    """codes_sub: (S, k) int codes; elig: (S, k) bool; returns winning code (-1 if none eligible)."""
    S, k = codes_sub.shape
    w = elig.astype(float) if weights is None else np.where(elig, weights, 0.0)
    tot = np.zeros((S, ncode))
    np.add.at(tot, (np.repeat(np.arange(S), k), codes_sub.ravel()), w.ravel())
    if weights is None:
        tot = tot + rng.random(tot.shape) * 0.5 * (tot > 0)   # random tie-break among equal counts
    win = tot.argmax(1)
    win[~elig.any(1)] = -1
    return win


def s4():
    rng = np.random.default_rng(SEED)
    rows = []
    feat_cols = ARGMAX
    for pid, x in d.groupby("pid", sort=True):
        x = x.sort_values("sample")
        bench = x.benchmark.iat[0]
        codes, uniq = pd.factorize(x.pred.fillna("\x00NONE"))
        ok_code = pred_correct(pid, uniq)
        ok_code[uniq == "\x00NONE"] = False
        boxed = x.has_boxed.values & (x.n_scored.values > 0)
        S = {s: np.where(boxed, x[s].values, -np.inf) for s in feat_cols}
        y_sample = (x.correct_fixed.values & ~x.grade_timeout.values)
        c_all = int(y_sample.sum())

        xr = rl[rl.pid == pid].sort_values("sample")
        rcodes, runiq = pd.factorize(xr.pred.fillna("\x00NONE"))
        rok = pred_correct(pid, runiq)
        rok[runiq == "\x00NONE"] = False
        rboxed = xr.has_boxed.values
        rl_pass1 = (xr.correct_fixed.values & ~xr.grade_timeout.values).mean()

        n = len(x)
        for k in KS:
            idx = rng.random((N_SUB, n)).argsort(1)[:, :k]
            el = boxed[idx]
            cs = codes[idx]
            res = {"pid": pid, "benchmark": bench, "k": k}
            # base random: expected accuracy of a uniform boxed pick in each subset
            nb = el.sum(1)
            nc = (el & ok_code[cs]).sum(1)
            res["base_random"] = np.where(nb > 0, nc / np.maximum(nb, 1), 0.0).mean()
            win = majority(cs, el, len(uniq), rng)
            res["base_majority"] = np.where(win >= 0, ok_code[np.maximum(win, 0)], False).mean()
            for s in feat_cols:
                sc = S[s][idx]
                j = sc.argmax(1)
                pick = cs[np.arange(N_SUB), j]
                res[f"argmax_{s}"] = np.where(nb > 0, ok_code[pick], False).mean()
            for s in WVOTE:
                sc = S[s][idx]
                mx = np.where(nb > 0, sc.max(1), 0.0)[:, None]
                wts = np.exp(np.where(el, (sc - mx) / TAU, -np.inf))
                win = majority(cs, el, len(uniq), rng, weights=wts)
                res[f"wvote_{s}"] = np.where(win >= 0, ok_code[np.maximum(win, 0)], False).mean()
            ridx = rng.random((N_SUB, len(xr))).argsort(1)[:, :k]
            rwin = majority(rcodes[ridx], rboxed[ridx], len(runiq), rng)
            res["rl_majority"] = np.where(rwin >= 0, rok[np.maximum(rwin, 0)], False).mean()
            res["rl_single"] = rl_pass1
            res["oracle"] = float(pass_at_k(n, np.array([c_all]), k)[0])
            rows.append(res)
    r = pd.DataFrame(rows)
    r["group"] = r.pid.map(groups.group_fixed)
    r.to_parquet(CACHE / "S4_per_problem.parquet", index=False)
    return r


SEL = ["oracle", "base_random", "base_majority", "argmax_base_lp_mean", "argmax_rl_lp_mean",
       "argmax_small_lp_mean", "argmax_ratio_mean", "wvote_base_lp_mean", "wvote_rl_lp_mean",
       "wvote_ratio_mean", "rl_majority", "rl_single"]
STYLE = {"oracle": ("black", "--"), "base_random": ("#999999", ":"), "base_majority": ("#2a6fdb", "-"),
         "argmax_base_lp_mean": ("#74a9cf", "-."), "argmax_rl_lp_mean": ("#fd8d3c", "-."),
         "argmax_small_lp_mean": ("#78c679", "-."), "argmax_ratio_mean": ("#9e9ac8", "-."),
         "wvote_base_lp_mean": ("#08519c", "-"), "wvote_rl_lp_mean": ("#d94801", "-"),
         "wvote_ratio_mean": ("#6a51a3", "-"), "rl_majority": ("#a50f15", "-"), "rl_single": ("#fcbba1", ":")}
NICE = {"oracle": "Oracle (base pass@k)", "base_random": "Base random", "base_majority": "Base majority vote",
        "argmax_base_lp_mean": "Argmax base lp", "argmax_rl_lp_mean": "Argmax RL lp",
        "argmax_small_lp_mean": "Argmax 0.5B lp", "argmax_ratio_mean": "Argmax log-ratio",
        "wvote_base_lp_mean": "Base-weighted vote", "wvote_rl_lp_mean": "RL-weighted vote",
        "wvote_ratio_mean": "Ratio-weighted vote", "rl_majority": "RL majority vote", "rl_single": "RL single sample"}


def summarise(r):
    curves = []
    for subset in ["all", "base_only"]:
        x0 = r if subset == "all" else r[r.group == "base_only"]
        for bench in BENCHES + ["pooled"]:
            x = x0 if bench == "pooled" else x0[x0.benchmark == bench]
            m = x.groupby("k")[SEL].mean()
            m.insert(0, "n_problems", x.groupby("k").size())
            m.insert(0, "benchmark", bench)
            m.insert(0, "subset", subset)
            curves.append(m.reset_index())
    curves = pd.concat(curves, ignore_index=True)
    save_table(curves, "S4_accuracy_vs_k")

    # recovered fraction R(k) on all problems
    Rk = curves[curves.subset == "all"].copy()
    for s in SEL:
        Rk[s] = (Rk[s] - Rk.rl_majority) / (Rk.oracle - Rk.rl_majority)
    save_table(Rk.drop(columns=["oracle", "rl_majority"]), "S4_recovered_fraction")

    # k = 128 per-problem difference: base-confidence weighted vote - RL majority vote
    rows = []
    x128 = r[r.k == 128]
    for subset in ["all", "base_only"]:
        x0 = x128 if subset == "all" else x128[x128.group == "base_only"]
        for bench in BENCHES + ["pooled"]:
            x = x0 if bench == "pooled" else x0[x0.benchmark == bench]
            for s in ["wvote_base_lp_mean", "wvote_rl_lp_mean", "base_majority", "argmax_rl_lp_mean"]:
                dlt = x[s] - x.rl_majority
                lo, hi = boot_ci(dlt)
                rows.append(dict(subset=subset, benchmark=bench, selector=s, n_problems=len(x),
                                 selector_acc=x[s].mean(), rl_majority_acc=x.rl_majority.mean(),
                                 diff=dlt.mean(), ci_lo=lo, ci_hi=hi))
    k128 = pd.DataFrame(rows)
    save_table(k128, "S4_k128_vs_rl_majority")
    return curves, Rk, k128


def plot(curves):
    for subset in ["all", "base_only"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, bench in zip(axes, BENCHES):
            c = curves[(curves.subset == subset) & (curves.benchmark == bench)]
            for s in SEL:
                if subset == "base_only" and s in ("rl_majority", "rl_single"):
                    continue  # 0 by definition
                col, ls = STYLE[s]
                ax.plot(c.k, c[s], ls, color=col, lw=2 if s.startswith(("wvote", "rl_maj", "base_maj", "oracle")) else 1.3,
                        label=NICE[s], marker="o", ms=3)
            ax.set_xscale("log", base=2)
            ax.set_xticks(KS, [str(k) for k in KS])
            ax.set_xlabel("k (base samples)")
            n = int(c.n_problems.iloc[0])
            ax.set_title(f"{BENCH_LABEL[bench]} ({'base-only, ' if subset == 'base_only' else ''}{n} problems)")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("selection accuracy (corrected strict labels)")
        axes[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIGS / f"S4_selection_vs_k_{subset}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    s3()
    import time
    t0 = time.time()
    r = s4()
    print(f"\nS4 simulation: {time.time() - t0:.0f}s")
    curves, Rk, k128 = summarise(r)
    plot(curves)
    show = ["subset", "benchmark", "k", "n_problems", "oracle", "base_random", "base_majority",
            "argmax_base_lp_mean", "argmax_rl_lp_mean", "argmax_ratio_mean",
            "wvote_base_lp_mean", "wvote_rl_lp_mean", "wvote_ratio_mean", "rl_majority", "rl_single"]
    print("\nS4 accuracy vs k:")
    print(curves[curves.k.isin([1, 4, 16, 64, 128])][show].round(3).to_string(index=False))
    print("\nS4 k = 128, selector - RL majority vote (problem bootstrap 95% CI):")
    print(k128.round(3).to_string(index=False))
