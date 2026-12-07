# STATS 425 main run: analysis results

**Written:** Nov 27, 2026 (Mark + Claude Code). **Data:** `stats425_main/` from Drive (Sarthak's generation, grading and scoring; none of those files were modified).
**Scope:** handoff section 7, Steps 2–5 (all of P1–P3, S1–S5, robustness a–e), plus a label fix and three additions marked exploratory. E1–E6 were not run.

---

## 0. The short version

1. **Pipeline reproduces Yue et al.** Base overtakes RL at large k (from k = 16 on MATH500, k = 32 on Minerva).
2. **We found and fixed a grading bug** that mislabeled `a\times10^{b}` answers on Minerva (section 1). All judge results below use the corrected labels; the original labels are a robustness row and change no conclusion.
3. **P1: the KL log-ratio is the wrong combination** (rejected everywhere). Both likelihoods enter with the *same* sign, not opposite ones.
4. **P2: inconclusive and fragile.** β_base is ~0 pooled, but flips sign between benchmarks and with EOS handling (collinearity: within-problem r(base, 0.5B) = 0.87).
5. **P3 (headline): no detectable recognition.** On the 31 base-only problems, RL likelihood AUROC: mean 0.558 [0.470, 0.647], median 0.500, Wilcoxon p = 0.30. Null in every robustness variant.
6. **But it is not RL-specific.** Every likelihood judge (base 7B, 0.5B, RL, ratio) is near chance on base-only problems, and hard *shared* problems are also near chance.
7. **Practically:** no selector over base samples beats RL majority vote at any k; on base-only problems every selector is at chance (≈2 of 31 rescued) while the oracle is 100%.

**Narrative this supports:** *likelihood-based judging (from RL or any other model) cannot recover the base model's pass@k advantage. The signal these judges use is largely fluency/majority-like, and it vanishes exactly when correct answers are rare, which is the base-only case.* The pilot's "RL adds nothing beyond base confidence" holds on MATH500 but not on Minerva, and the pooled picture is the average of two different regimes.

---

## 1. Grading fix (read this first)

**Problem.** The paper's grader marks `3.89\times10^{-10}` wrong when the reference is `3.89e-10`. 58 Minerva problems have e-notation references. Example, minerva_math-174: 14 base samples answered `3.89e-10` (graded correct), 17 answered `3.89\times10^{-10}` (graded wrong); RL answered exactly `3.89\times10^{-10}` 35 times and was scored 0/128, so the problem was wrongly classified "base-only".

**Fix** (`scripts/step1b_fix_labels.py` → `labels/labels_fixed.parquet`). Only flips wrong → right, when the pred is *exactly* `[-]a\times10^{b}` (or `\cdot`, `*`, `x`, or bare `10^{b}`, trailing `\,` allowed; no units) and is within the grader's 1e-4 relative tolerance of a numeric reference. Timeouts untouched. Answers with units attached are left as graded.

| Minerva | samples relabeled | problems touched | pass@1 strict → fixed |
|---|---|---|---|
| base | 934 | 39 | 0.229 → 0.256 |
| RL | 1,572 | 34 | 0.352 → 0.397 |

MATH500: 0 relabeled. **Base-only set: 30 → 31**, with 11 problems changing membership (5 leave: minerva_math 15, 136, 166, 174, 265 where RL actually solves them; 6 join: minerva_math 37, 163, 171, 183, 213, 264).

**Why it matters:** RL writes `\times10^` far more than base, so the bug specifically penalised the samples RL's likelihood favours, biasing P1/P3 against RL. **The QA run uses the same `graded_main.parquet`, so compare it against our `f_strict` rows / `*_strict` tables, not the primary ones.**

Not fixed (judgement calls): rounding-precision misses, e.g. minerva_math-54 (RL `0.1922` vs reference `0.192`), minerva_math-146, -229.

---

## 2. Pipeline check (Step 2) and problem groups (Step 3)

**pass@k** (`tables/step2_passk_lenient.csv`, paper-parity lenient grader; `tables/slides_passk_lenient_fixed.csv` with the fix):

| | k=1 | k=16 | k=128 | first k with base ≥ RL |
|---|---|---|---|---|
| MATH500 base / RL | 0.611 / 0.761 | 0.906 / 0.898 | 0.962 / 0.940 | 16 |
| Minerva base / RL (as graded) | 0.230 / 0.352 | 0.538 / 0.531 | 0.669 / 0.625 | 16 |
| Minerva base / RL (fixed) | 0.257 / 0.397 | 0.620 / 0.622 | 0.768 / 0.721 | 32 |

MATH500 base-only at k = 128 (lenient): 13/499 = 2.6% (paper: 3.6%).

**Groups** (all 128 samples per model, strict + fix; math500-97 excluded; `tables/step3_groups.csv`):

| | shared | base-only (RL 0/128) | RL-only | neither |
|---|---|---|---|---|
| MATH500 | 467 | 13 | 2 | 17 |
| Minerva | 190 | 18 | 6 | 58 |
| **Pooled** | **657** | **31** | 8 | 75 |

All 31 base-only problems are usable (≥1 correct and ≥1 wrong in the boxed pool). Caution: 12 of them have exactly one correct base sample; they are listed in `tables/step3_base_only_problems.csv`.

**Analysis pool** (5.0): 89,856 of 98,816 base samples (90.9%); 630 usable problems, 73,670 rows.

---

## 3. Primary tests (pre-registered, Holm over P1–P3)

Conditional logit, problem fixed effects, z-scored then converted to raw scale. Tables: `P1_*`, `P2_*`, `P3_*`, `P1_P3_summary.csv`.

**P1. Is the log-ratio the right combination?** M1: correct ~ base + RL + log_len.
β_base = **5.56** (SE 0.39; 0.34/SD), β_RL = **2.64** (SE 0.18; 0.35/SD), β_loglen = −0.54.
Test β_base + β_RL = 0: estimate 8.20, χ² = 777, **Holm p ≈ 1e-170 → rejected.** Both coefficients are positive and equal per SD; the theory predicts opposite signs.

**P2. Is base confidence 7B-specific?** M2: M1 + 0.5B.
β_base = **−0.11** (SE 0.59, 95% CI [−1.26, 1.05]), **Holm p = 0.86 → not significant.** β_RL = 2.77, β_0.5B = 2.92 (both p < 1e-30). Within-problem VIFs: base 5.6, 0.5B 4.1, RL 2.6, log_len 1.3. Per plan, read as **inconclusive**; see the robustness table: this one is not stable.

**P3. Can RL recognise the solutions it lost?** 31 base-only usable problems, AUROC of `rl_lp_mean`:
mean **0.558** [0.470, 0.647], median **0.500** [0.459, 0.727], Wilcoxon p = 0.30, **Holm p = 0.60 → not significant.** Per-problem AUROCs range 0.01–1.00 (`tables/P3_per_problem_auroc_fixed.csv`).

**S1.** β_RL in M1 = 2.64, 95% CI [2.29, 3.00] model-based, [1.95, 3.37] problem-bootstrap. RL likelihood *does* add information beyond base confidence when pooled (unlike the pilot), but see S5.

---

## 4. Secondary results

### S2: within-problem AUROC (`tables/S2_auroc_table_fixed.csv`, `S2_paired_tests_fixed.csv`)

| | base 7B | RL | 0.5B | log-ratio | base − 0.5B | length |
|---|---|---|---|---|---|---|
| shared, MATH500 (412) | 0.680 | 0.627 | 0.678 | 0.578 | 0.351 | 0.518 |
| shared, Minerva (187) | 0.572 | 0.564 | 0.581 | 0.569 | 0.428 | 0.493 |
| **shared, pooled (599)** | **0.646** | **0.607** | **0.648** | **0.575** | 0.375 | 0.510 |
| base-only, MATH500 (13) | 0.597 | 0.607 | 0.512 | 0.571 | 0.564 | 0.611 |
| base-only, Minerva (18) | 0.507 | 0.523 | 0.523 | 0.501 | 0.486 | 0.459 |
| **base-only, pooled (31)** | **0.545** | **0.558** | **0.518** | **0.531** | 0.519 | 0.523 |

Shared-problem CIs are about ±0.015; base-only about ±0.09. Paired Wilcoxon (shared): base − RL = +0.039 (p < 1e-10), RL − ratio = +0.033 (p < 1e-10), base − ratio = +0.071, base − 0.5B = −0.001 (p = 0.60). Base-only: no pairwise difference is significant.
Note: `base − 0.5B` < 0.5 is mostly mechanical (the 0.5B log-probs have larger spread, so the difference behaves like −0.5B); not evidence that 7B-specific knowledge hurts.

### S3: top-1 rescue on base-only problems (`tables/S3_top1_rescue.csv`)

Chance 0.062 (≈1.9 of 31 expected). Rescued: base majority 2, top-1 by RL 2, base 1, 0.5B 1, log-ratio 3, base − 0.5B 3, length 1. **All at chance.**

### S4: selection accuracy vs k (`tables/S4_*`, `figures/S4_selection_vs_k_*.png`)

At k = 128: oracle 0.892 (pooled), RL majority vote 0.682, best base selector (ratio-weighted vote) 0.664, base majority 0.652, base- or RL-weighted vote 0.651, argmax of any single score 0.567–0.580, random 0.511.
- No base-pool selector beats RL majority at any k. Base-weighted vote − RL majority at k = 128: MATH500 0.000 [−0.022, 0.022]; Minerva −0.086 [−0.139, −0.033]; pooled −0.030 [−0.056, −0.007].
- Recovered fraction R(k) is ≤ 0 everywhere (`S4_recovered_fraction.csv`).
- Likelihood weighting ≈ plain majority vote (within ±0.03); argmax is much worse than voting.
- Base-only problems: every selector ≈ 0.06 at every k; oracle reaches 1.0 at k = 128.

### S5: per benchmark (`tables/robustness_P1_P3.csv`, rows `S5_*`)

| | β_base (M1) | β_RL (M1) | P1 p | β_base (M2) | P2 p | P3 mean AUROC (n) | P3 p |
|---|---|---|---|---|---|---|---|
| MATH500 | 17.68 | **0.07** | ~0 | **+13.46** | < 1e-50 | 0.607 (13) | 0.15 |
| Minerva | **−4.25** | 5.41 | 1.7e-3 | **−13.64** | < 1e-40 | 0.523 (18) | 0.91 |

The benchmarks behave very differently: on MATH500 RL adds nothing beyond base confidence (the pilot's finding; the pilot was MATH500/AIME). On Minerva the signs lean the log-ratio's way (base negative, RL positive), though β_base + β_RL = 1.16 ≠ 0. Checked against statsmodels: identical coefficients and SEs.

---

## 5. Robustness (`tables/robustness_P1_P3.csv`, `robustness_S2.csv`, `robustness_e_bootstrap_coefs.csv`)

| variant | P1 β_base / β_RL | P1 rejected? | P2 β_base (p) | P3 mean / median AUROC (p) |
|---|---|---|---|---|
| primary (fixed labels) | 5.56 / 2.64 | yes | −0.11 (0.86) | 0.558 / 0.500 (0.30) |
| (a) no EOS token | 5.68 / 2.49 | yes | **+3.29 (< 0.001)** | 0.558 / 0.500 (0.31) |
| (b) lenient grader (+ fix) | 5.43 / 2.67 | yes | −0.31 (0.60) | 0.551 / 0.500 (0.34) |
| (c) truncated & stop-word-trimmed excluded | 5.57 / 2.70 | yes | −0.18 (0.76) | 0.544 / 0.493 (0.49) |
| (d) length-residualised scores | 6.16 / 2.34 | yes | +0.23 (0.70) | 0.529 / 0.539 (0.50) |
| (f) original strict labels (added) | 5.56 / 2.57 | yes | +0.06 (0.91) | 0.534 / 0.502 (0.58) |

**(e) Problem-bootstrap CIs for P1/P2 coefficients** (2,000 resamples):

| quantity | estimate | model-based SE | bootstrap SE | bootstrap 95% CI |
|---|---|---|---|---|
| M1 β_base | 5.56 | 0.39 | 1.35 | [3.01, 8.28] |
| M1 β_RL (S1) | 2.64 | 0.18 | 0.37 | [1.95, 3.37] |
| **P1: β_base + β_RL** | 8.20 | 0.29 | 1.11 | **[6.11, 10.49]** (excludes 0; z = 7.4) |
| M2 β_base (P2) | −0.11 | 0.59 | 1.72 | **[−3.47, 3.34]** (p = 0.95) |
| M2 β_RL | 2.77 | 0.18 | 0.37 | [2.06, 3.49] |
| M2 β_0.5B | 2.92 | 0.23 | 0.51 | [1.92, 3.90] |

Bootstrap SEs are 2–3.5× the model-based ones (problems are heterogeneous, as S5 shows), so model-based p-values for P1/P2 are overconfident. No conclusion changes: P1 is still rejected, P2 still null.

S2 AUROCs move by ≤ 0.02 on shared problems in every variant.

**Verdict:** P1 rejection and the P3 null are robust. P2 is not: its sign depends on EOS handling and on the benchmark, so the claim "base confidence is just generic fluency" should be stated cautiously (S2's base ≈ 0.5B AUROC tie is the safer evidence for it).

---

## 6. Exploratory additions (not pre-registered; decided after seeing P3)

**X1. Is the base-only failure about difficulty?** (`tables/X1a_*`, `X1b_*`) Difficulty = # correct base samples in the pool (1 / 2–3 / 4–9 / 10+).
- Hard *shared* problems are near chance too: shared problems with 2–3 or 4–9 correct samples have AUROC 0.53–0.58 for every judge.
- Base-only vs difficulty-matched shared (reweighted to the base-only difficulty mix), gap in mean AUROC: RL −0.04 [−0.15, 0.08], base −0.09 [−0.20, 0.02], 0.5B −0.11 [−0.23, 0.01]. All CIs include 0; 31 problems cannot separate "lost by RL" from "hard".
- RL − 0.5B AUROC is +0.04 on base-only vs −0.03 on matched shared (gap +0.07 [0.003, 0.14]): RL does *not* fall behind fluency on its lost problems (post hoc; suggestive at most).
- No dose–response: RL's AUROC relative to fluency does not rise with RL's own solve count.

**X2. Is the score just majority vote?** (from the original plan PDF; `tables/X2_*`)
- Answer frequency alone has AUROC **0.84** on shared problems, but **0.30** on base-only ones (there the correct answer is a rare minority answer).
- Holding answer frequency fixed (conditional logit, per SD): base likelihood −0.04 (p = 0.08), RL +0.12, 0.5B +0.08, **log-ratio +0.22** (all p < 1e-3 except base). Base confidence is largely majority vote in disguise; the log-ratio is the score most complementary to voting, which is why the ratio-weighted vote is the best base selector on Minerva.

**Fast conditional logit** (`scripts/fast_clogit.py`): exact same likelihood as statsmodels (agrees to 1e-10 on coefficients, 1e-6 relative on SEs, checked pooled and per benchmark) but ~100× faster; used for robustness and the bootstrap.

---

## 7. Figures

`figures/slides/` (simplified, for the talk):
- `fig1_passk_corrected`: pass@k crossing (fixed labels).
- `fig2_auroc_shared_vs_baseonly`: the headline: every judge drops to ≈ chance on base-only problems.
- `fig3_selection_vs_k`: 4 selectors + oracle; RL majority is never beaten; base-only all at chance.
- `fig4_p1_coefs_by_benchmark`: β_base vs β_RL, pooled / MATH500 / Minerva.

`figures/` (full, for the report): `step2_passk`, `S4_selection_vs_k_all`, `S4_selection_vs_k_base_only` (PNG + PDF each).

---

## 8. Reproducing

Conda env with pandas, numpy, scipy, pyarrow, statsmodels, scikit-learn, matplotlib (Python 3.12). Put `stats425_main/` next to `analysis/`, then from `analysis/scripts/`:

```
python step1b_fix_labels.py      # corrected labels
python step2_passk.py            # pass@k + coverage
python step3_groups.py           # problem groups (strict and fixed)
python step4_features.py         # cache/feat.parquet
python step5_primary.py          # P1-P3
python step5_s2_auroc.py         # S2
python step5_s3_s4_selection.py  # S3, S4 (~15 s)
python step6_x1_difficulty.py    # X1 (exploratory)
python step6_x2_answer_freq.py   # X2 (exploratory)
python step7_robustness.py       # S5 + robustness a-d, f
python step7_bootstrap_coefs.py  # robustness e (~1 h on 6 cores)
python make_slide_figures.py
```
Seeds are fixed (0) throughout. `cache/` holds derived files and can be regenerated.

## 9. Not done / open
- E1–E6 (token-level, need raw shards) not run. E6 (hand-check rescues) is now tiny: 2–3 rescues per score.
- Theory write-up (implicit-reward identity and when it fails): SimpleRL-Zoo's KL coefficient is 1e-4, the natural explanation for P1.
- Decide with Sarthak: corrected labels as primary (we've used them; original labels reported as robustness).
