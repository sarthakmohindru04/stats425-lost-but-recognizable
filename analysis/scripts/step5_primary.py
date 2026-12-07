"""Step 5.1: primary tests P1-P3, Holm-corrected at family-wise alpha = 0.05.

Primary label: y_fixed (strict + sci-notation fix; agreed with Mark Nov 27, before any
score-vs-correctness result was looked at). The original strict labels are run alongside
as a robustness row and are NOT part of the Holm family.

P1  M1: correct ~ base_lp_mean + rl_lp_mean + log_len ; Wald beta_base + beta_rl = 0
P2  M2: M1 + small_lp_mean                             ; Wald beta_base = 0 (+ within-problem VIFs)
P3  base-only usable problems: AUROC of rl_lp_mean; Wilcoxon signed-rank of (AUROC - 0.5)
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from common import save_table
from judge_lib import analysis_pool, auroc_by_problem, boot_ci, coef_table, fit_clogit, load_feat, problem_group, wald, within_vif

M1 = ["base_lp_mean", "rl_lp_mean", "log_len"]
M2 = ["base_lp_mean", "rl_lp_mean", "small_lp_mean", "log_len"]


def run_primary(d, label, tag, verbose=True, m1=M1, m2=M2, extra_mask=None):
    p = analysis_pool(d, label, extra_mask)
    grp = problem_group(d, label)
    out = {"labels": tag, "n_rows": len(p), "n_problems": p.pid.nunique()}

    f1 = fit_clogit(p, m1)
    f2 = fit_clogit(p, m2)
    assert f1["converged"] and f2["converged"], "conditional logit did not converge"
    w1 = wald(f1, {"base_lp_mean": 1, "rl_lp_mean": 1})
    w2 = wald(f2, {"base_lp_mean": 1})
    vif, R = within_vif(p, m2)

    # P3
    bo = p[p.pid.map(grp) == "base_only"]
    a = auroc_by_problem(bo, ["rl_lp_mean"])
    n3 = len(a)
    if n3 >= 8:
        w3 = wilcoxon(a.rl_lp_mean - 0.5)
        p3 = w3.pvalue
    else:
        w3, p3 = None, np.nan
    out.update(
        P1_sum=w1["estimate"], P1_se=w1["se"], P1_chi2=w1["chi2"], P1_p=w1["p"],
        P1_beta_base=f1["b"][0], P1_beta_rl=f1["b"][1],
        P2_beta_base=f2["b"][0], P2_se=np.sqrt(f2["cov"][0, 0]), P2_chi2=w2["chi2"], P2_p=w2["p"],
        P2_vif_base=vif["base_lp_mean"], P2_vif_small=vif["small_lp_mean"],
        P3_n=n3, P3_mean=a.rl_lp_mean.mean(), P3_median=a.rl_lp_mean.median(),
        P3_mean_lo=boot_ci(a.rl_lp_mean, np.mean)[0], P3_mean_hi=boot_ci(a.rl_lp_mean, np.mean)[1],
        P3_median_lo=boot_ci(a.rl_lp_mean, np.median)[0], P3_median_hi=boot_ci(a.rl_lp_mean, np.median)[1],
        P3_W=(w3.statistic if w3 is not None else np.nan), P3_p=p3,
    )
    pv = [out["P1_p"], out["P2_p"]] + ([p3] if n3 >= 8 else [])
    rej, padj, _, _ = multipletests(pv, alpha=0.05, method="holm")
    for name, r, q in zip(["P1", "P2", "P3"], rej, padj):
        out[f"{name}_p_holm"], out[f"{name}_reject"] = q, bool(r)
    return out, dict(f1=f1, f2=f2, vif=vif, R=R, p3=a)


if __name__ == "__main__":
    d = load_feat()
    results, details = [], {}
    for label, tag in [("y_fixed", "fixed (primary)"), ("y_strict", "strict as graded (robustness)")]:
        r, det = run_primary(d, label, tag)
        results.append(r)
        details[tag] = det
        print(f"\n================ labels: {tag} | rows {r['n_rows']} | problems {r['n_problems']}")
        print("M1 coefficients (raw scale; beta_per_sd = per pool SD):")
        print(coef_table(det["f1"]).round(4).to_string(index=False))
        print(f"P1: beta_base + beta_rl = {r['P1_sum']:.3f} (SE {r['P1_se']:.3f}), chi2 = {r['P1_chi2']:.2f}, "
              f"p = {r['P1_p']:.2e}, Holm p = {r['P1_p_holm']:.2e}")
        print("M2 coefficients:")
        print(coef_table(det["f2"]).round(4).to_string(index=False))
        print(f"P2: beta_base = {r['P2_beta_base']:.3f} (SE {r['P2_se']:.3f}), p = {r['P2_p']:.2e}, "
              f"Holm p = {r['P2_p_holm']:.2e}")
        print("within-problem VIFs:", det["vif"].round(2).to_dict())
        print("within-problem correlations:\n", det["R"].round(2))
        print(f"P3: n = {r['P3_n']} base-only problems; AUROC(rl_lp_mean) mean {r['P3_mean']:.3f} "
              f"[{r['P3_mean_lo']:.3f}, {r['P3_mean_hi']:.3f}], median {r['P3_median']:.3f} "
              f"[{r['P3_median_lo']:.3f}, {r['P3_median_hi']:.3f}], Wilcoxon p = {r['P3_p']:.3g}, "
              f"Holm p = {r.get('P3_p_holm', np.nan):.3g}")

        slug = "fixed" if label == "y_fixed" else "strict"
        save_table(coef_table(det["f1"]), f"P1_M1_coefs_{slug}")
        save_table(coef_table(det["f2"]), f"P2_M2_coefs_{slug}")
        save_table(det["vif"].rename("vif_within").reset_index().rename(columns={"index": "term"}), f"P2_vif_{slug}")
        save_table(det["p3"].rename(columns={"rl_lp_mean": "auroc_rl_lp_mean"}), f"P3_per_problem_auroc_{slug}")

    save_table(pd.DataFrame(results).T.reset_index().rename(columns={"index": "quantity"}), "P1_P3_summary")
