# STATS 425 final project: handoff for the analysis stage

**Project:** "Lost but Recognizable? Can RL Recognize the Solutions It Lost" (Sarthak + Mark, STATS 425, LLMs in Text Mining, UCLA)
**Written:** Nov 27, 2026 (updated 11 am). Generation, grading and all three scoring runs are DONE and checked. The analysis (section 7, from Step 2 on) is what's left.
**Audience:** Mark and his AI assistant, who will run the analysis. Everything below was checked against the actual scripts and run logs.

---

## 1. The question, in one paragraph

Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* (arXiv 2504.13837), show that a base model solves **more** problems than its RL-trained version at large k (pass@k). That advantage only counts if an oracle tells you which of the k samples is right. We ask whether the **RL model can act as that oracle**. We teacher-force every base-model sample through the RL model (and the base model itself) and use the likelihoods to pick the correct samples, especially on **base-only** problems, the ones RL can no longer solve itself. The original judge was the length-normalized log-likelihood ratio, `mean(log π_RL − log π_base)`. Theory: for KL-regularized RL the optimal policy satisfies `log π_RL − log π_base = r/β − log Z(x)`, so within one problem the ratio should track the learned reward. The pilot (section 5) suggests a different story, which the main run has to test.

---

## 2. Models and benchmarks

| Role | Model | Pinned revision |
|---|---|---|
| Base (generator, scorer) | `Qwen/Qwen2.5-7B` | `d149729398750b98c0af14eb82c78cfe92750796` |
| RL model (generator, scorer) | `hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo` (GRPO zero-RL from Qwen2.5-7B, KL coef 1e-4) | `d630142f26acc8adf8051298cba8023232169d56` |
| Fluency control (scorer only) | `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` |

All three share one tokenizer, which was checked (`get_vocab()` identical). Pins are in `model_pins.json`, keyed by **full model name**.

| Benchmark | Problems | Samples per model |
|---|---|---|
| MATH500 | 500 | 128 |
| Minerva Math | 272 | 128 |

AIME24 was dropped from the main run (decided Nov 2026). The pilot used AIME24 + 100 MATH500 problems.

---

## 3. Generation (DONE)

### Settings
These copy Yue et al.'s released code (`github.com/LeapLabTHU/limit-of-RLVR`, `math/examples/math_eval`). Where their code and paper differ, we followed the code.
- **Prompt:** the `qwen-boxed` chat template. The system turn is "You are a helpful assistant."; the user turn is the question plus "Please reason step by step, and put your final answer within \boxed{}." Zero-shot. The exact prompt string is stored per problem.
- **Sampling:** vLLM 0.34.0, bfloat16, temperature 0.6, top_p 0.95, `max_tokens=16000`, `max_model_len=32768`.
- **Stop rules:** stop token ids `151645, 151643`; stop strings `</s>`, `<|im_end|>`, `<|endoftext|>`, `assistant`, `user`, `_end`, `_start`. The bare words cut text wherever they appear. We copied this anyway to match the paper's numbers, and those samples are flagged.
- **Seeds:** one request per sample (`n=1`) with its own seed: `md5('main-v1|{pid}|{block}|{j}')[:8]` as an int, `& 0x7FFFFFFF`. Fully reproducible.
- **Hardware:** A100 on Colab, ~94 credits total.

### Results

| Job | Samples | Tokens | Mean tokens/sample | Truncated (hit 16k) | Contains `\boxed` | Notes |
|---|---|---|---|---|---|---|
| MATH500 base | 64,000 | 44.3M | 693 | 1.1% | 90.4% | |
| MATH500 RL | 64,000 | 41.6M | 650 | 0.3% | 99.6% | RL is near-deterministic on some problems (as few as 3 distinct texts out of 128) |
| Minerva base | 34,816 | 29.6M | 850 | 2.0% | 92.5% | 3.2% stopped by the bare word "assistant" |
| Minerva RL | 34,816 | 23.7M | 681 | 0.3% | 99.7% | |

**Quick grade sanity check** (Minerva base, first 100 problems × 16 samples, lenient grader): pass@1 0.280 (paper's Figure 2 reads ~0.23), pass@16 0.630 (paper ~0.52). This is higher than the paper, partly because of the grader's ×100 leniency (see section 7).

---

## 4. Teacher-forced scoring (IN PROGRESS)

### What it computes
For every **base** sample only (98,816 = 64,000 MATH500 + 34,816 Minerva), each of the three scorer models reads the exact prompt + response token ids saved from vLLM and records, at every response position:
- `lp`: the log-probability of the token actually generated (float32)
- `ent`: the entropy of the model's full next-token distribution, `−Σ p log p` (float16)

RL samples are **not** scored. They are only graded, for the RL majority-vote baseline and the problem groups.

### Details that matter for the analysis
- **Raw distributions.** Temperature 1, no top-p, log-softmax in float32 (model weights in bfloat16). The samples were *generated* at T = 0.6 / top-p 0.95, but the scores use each model's raw distribution on purpose.
- **Exact token ids, no re-tokenization.** The prompt is masked: only response tokens are scored.
- **EOS is kept.** If a sample ended with an end token, that token is the last entry in `lp`/`ent`, since "deciding to stop" is part of the response. The pilot also computed a variant without it (`mean_ratio_no_eos`).
- **Stop-word trimming.** If a stop *string* ended the sample, the matching tokens are trimmed so the scored tokens equal the saved text. So `len(lp)` can be slightly less than `n_tokens` in the generation file.
- **Three samples have `len(lp) == 0`.** The stop word was the very first token. Drop them.
- **Batching was checked against one-at-a-time scoring** (right padding, no attention mask, causal model): max |log-prob difference| 1e-6 on a test model.

### Status: ALL DONE (Nov 27, ~11 am)

| Scorer | Folder | Status |
|---|---|---|
| base (Qwen2.5-7B) | `scores/base/` | **Done.** ~10.5 h on an L4 |
| rl (SimpleRL-Zoo) | `scores/rl/` | **Done.** L4; resumed once after a disconnect |
| small (Qwen2.5-0.5B) | `scores/small/` | **Done.** L4 |

**Integrity check (passed, Nov 27):**
- All three folders hold the same 98,816 uids, matching the generation files, with 73,913,907 scored tokens each (exactly the dry-run count).
- 3 empty samples. 1,605 stop-word-trimmed samples. 97.0% end with an EOS token (the rest are truncated or stop-word cut).
- 0 problems: lengths agree across scorers and with generation; every log-prob is finite and ≤ 0; every entropy is finite and ≥ 0.

**Completeness check before analysis:** each of the three folders must contain exactly the same 98,816 uids.

---

## 5. Pilot results (Nov 22): what we already know

The pilot used the same 7B pair, 100 MATH500 + 30 AIME24 problems, n = 16 per model, and the same settings.

**The pipeline reproduces the paper.** Every pass@k (k = 1–16) was within 0.04 of Yue et al.'s Figure 2 for both models and both benchmarks. Token alignment had 0 mismatches.

**Within-problem AUROC, MATH500 shared problems** (0.5 = no signal):

| Score | All samples (69 problems) | Boxed only (57) | Length-matched (67) |
|---|---|---|---|
| Base self-confidence, mean log π_base | **0.716** | **0.721** | **0.721** |
| RL likelihood, mean log π_RL | 0.700 | 0.677 | 0.715 |
| Log-ratio judge, mean(log π_RL − log π_base) | 0.669 | 0.628 | 0.677 |
| Length only | 0.430 | 0.443 | 0.424 |

- **Paired tests:** judge − RL likelihood = −0.03 (Wilcoxon p = 0.004–0.014). RL likelihood vs. base self-confidence ≈ 0 (p > 0.4). Subtracting log π_base *removes* signal.
- **Conditional logit** (problem fixed effects, boxed MATH500): β_base is positive and β_RL ≈ 0. The ratio constraint β_RL + β_base = 0 is rejected (p ~ 1e-10).
- **Where the signal sits:** in the body of the reasoning. The first 20% of tokens is worse, and the `\boxed{}` answer span alone is worse.
- **Length is a big confound.** Every score correlates with log length (r = 0.52–0.68), and correct samples tend to be longer. Per-token scores also favour 16k-token repetitive loops (high likelihood, never finish), so **selection has to use boxed-only pools**. Without that filter, argmax selectors pick long unboxed samples and score near 0 on AIME.
- **Selection at k = 16, boxed-only pools:**

  | Selector | AIME24 | MATH500 |
  |---|---|---|
  | RL majority vote | 0.167 | 0.830 |
  | Base-confidence-weighted vote (τ ≈ 0.02–0.05) | 0.167 | 0.820 |
  | Base majority vote | 0.133 | 0.800 |
  | Log-ratio judge | 0.067 | 0.750 |
  | Oracle (base pass@16) | 0.233 | 0.890 |

  No base-pool selector clearly beats RL majority vote.
- **Base-only problems:** only 3 at n = 16, so exploratory. On the 2 AIME ones, the log-ratio ranked the correct samples at chance, while RL likelihood and base confidence ranked them high.

**The emerging story.** RL's ability to "recognize" correct answers seems to be **inherited from the base model's own confidence**. The RL-vs-base ratio adds nothing, which suggests RL changed *style*, not its sense of what's correct. That fits Yue et al.'s thesis. It's a legitimate finding either way, but the main run has to test it properly. The 0.5B fluency control is there to check whether "base confidence" is real 7B knowledge or just generic fluency/simplicity.

---

## 6. Data on Google Drive

Root of the main run: `/content/drive/MyDrive/stats425_main` (called `P` in the notebook). Mark needs this folder shared with him. The pilot is in `/content/drive/MyDrive/stats425_pilot`.

```
stats425_main/
├── data/
│   ├── math500_prompts.jsonl        # one line per problem
│   └── minerva_math_prompts.jsonl
├── gen/
│   ├── math500_base_b0.jsonl        # 64,000 lines
│   ├── math500_rl_b0.jsonl          # 64,000 lines
│   ├── minerva_math_base_b0.jsonl   # 34,816 lines
│   ├── minerva_math_rl_b0.jsonl     # 34,816 lines
│   ├── math500_prompt_ids.jsonl     # one shared file per benchmark (not per model)
│   ├── minerva_math_prompt_ids.jsonl
│   ├── run_log.jsonl                # one line per generation chunk: GPU, time, tokens, truncations
│   ├── model_pins.json              # {full model name: commit sha}
│   ├── repo_commit.txt              # commit of the paper's repo used for prompts/grading
│   └── vllm_version.txt             # 0.34.0
└── scores/
    ├── base/shard_00000.pkl …       # Qwen2.5-7B scoring the base samples
    ├── rl/shard_*.pkl               # SimpleRL-Zoo scoring the base samples
    └── small/shard_*.pkl            # Qwen2.5-0.5B scoring the base samples
```

(`model_pins.json` etc. may sit at the top level rather than in `gen/`. Check.)

### Schemas
- **`data/{bench}_prompts.jsonl`:** `pid` (e.g. `math500-97`), `benchmark`, `idx`, `question`, `gt` (reference answer, parsed with the repo's `parse_ground_truth`), `gt_broken` (True if `gt` normalizes to an empty string; only `math500-97`), `prompt` (the full chat-formatted prompt).
- **`gen/{bench}_{base|rl}_b0.jsonl`:** `pid`, `benchmark`, `idx`, `model` (`base`/`rl`), `block` (always 0), `sample` (0–127), `text`, `token_ids`, `finish_reason` (`stop`/`length`; `length` means truncated at 16k), `stop_reason` (None for an end token, or the stop string that fired: `assistant`, `user`, …), `n_tokens`.
- **`gen/{bench}_prompt_ids.jsonl`:** `pid`, `prompt_token_ids`.
- **`scores/{tag}/shard_XXXXX.pkl`:** a pickled dict `{uid: (lp, ent)}`.
  - `uid = f"{pid}|{block}|{sample}"`, e.g. `math500-12|0|57`. The pilot used `pid|seed|sample`; don't mix them up.
  - `lp` is a float32 array, `ent` a float16 array, both of length = number of scored response tokens.
  - Shards from an interrupted run are fine. Load them all and merge; uids never repeat across shards.

### Per-sample features: `features_main.parquet` (ALREADY BUILT, start here)
`stats425_main/features_main.parquet`, 98,816 rows (one per base sample), built by the integrity-check cell. Columns:
- Identity: `uid`, `pid`, `benchmark`, `sample`.
- Lengths and flags: `n_gen` (generated tokens), `n_scored`, `stopword_trimmed`, `ends_eos`.
- Score means: `base_lp_mean`, `rl_lp_mean`, `small_lp_mean`, `ratio_mean`.
- Entropy means: `base_ent_mean`, `rl_ent_mean`, `small_ent_mean`.
- No-EOS variants: `*_lp_mean_noeos`, `ratio_mean_noeos` (the same means with the final EOS token dropped).
- The 3 empty samples have NaN scores.

**Merge with `graded_main.parquet`** on `pid` + `sample`, filtering the grades to `model == 'base'`.

**Descriptives (no correctness involved), mean per-token values:**

| benchmark | base lp | rl lp | small lp | ratio | base ent | rl ent | small ent |
|---|---|---|---|---|---|---|---|
| math500 | −0.128 | −0.286 | −0.284 | −0.159 | 0.225 | 0.064 | 0.345 |
| minerva_math | −0.151 | −0.242 | −0.347 | −0.091 | 0.275 | 0.115 | 0.405 |

What the table shows:
- **RL is the sharpest model** (lowest entropy) but rates base samples about as unlikely as the 0.5B model does on MATH500. It's confident in its own style, and base's samples don't match it.
- **Sample-level correlations:**
  - **base–small r = 0.87.** Base confidence is heavily shared with generic fluency. That's why the 0.5B control matters, and it's a **collinearity risk in the conditional logit**: check the within-problem correlation, report VIFs, and also try `base_lp_mean − small_lp_mean` as a single "7B-specific" score.
  - **base–rl r = 0.74, rl–small r = 0.53.**
  - **Every score vs `n_scored` r ≈ 0.22–0.26.** The length confound: keep `log_len` in every model.

Only the token-level analyses (entropy subsets, trajectories, head/tail, pre-boxed) need the raw shards, loaded as below.

### Loading the raw scores (token-level analyses only)
Tested on mock data:
```python
import glob, pickle
import numpy as np, pandas as pd
P = '/content/drive/MyDrive/stats425_main'

def load_scores(tag):                                   # uid -> (log-probs float32, entropies float16)
    d = {}
    for f in sorted(glob.glob(f'{P}/scores/{tag}/shard_*.pkl')):
        with open(f, 'rb') as fh:
            d.update(pickle.load(fh))
    return d

S = {t: load_scores(t) for t in ['base', 'rl', 'small']}
assert set(S['base']) == set(S['rl']) == set(S['small']), 'scorers cover different samples'
rows = []
for uid, (lp_b, ent_b) in S['base'].items():
    lp_r, ent_r = S['rl'][uid]
    lp_s, ent_s = S['small'][uid]
    assert len(lp_b) == len(lp_r) == len(lp_s)
    pid, block, sample = uid.split('|')
    row = {'uid': uid, 'pid': pid, 'sample': int(sample), 'n_scored': len(lp_b)}
    if len(lp_b):                                       # 3 samples have nothing to score
        row.update(base_lp_mean=lp_b.mean(), rl_lp_mean=lp_r.mean(), small_lp_mean=lp_s.mean(),
                   ratio_mean=(lp_r - lp_b).mean(),
                   base_ent_mean=ent_b.astype(np.float32).mean())
    rows.append(row)
feat = pd.DataFrame(rows)
```
The three scorers hold ~74M tokens each, roughly 1.3 GB of RAM in total, so this fits on a standard Colab runtime. **Compute all per-sample features once, save them as a parquet, and work from that.** Keep the raw arrays only for token-level analyses (entropy subsets, trajectories).

---

## 7. Next steps, in order

Nothing below needs a GPU. Use a (high-RAM) CPU runtime or a laptop.

### Step 1: Grade every sample (DONE, Nov 27, on Sarthak's Mac)
**Output:** `stats425_main/graded_main.parquet`, 197,632 rows, one per sample (base + RL, both benchmarks). Made with `grade_main.py` (the paper's parser + grader at the commit in `repo_commit.txt`, sympy 1.14.0, antlr4 4.11.1). Checked against a one-at-a-time regrade on mock data.

**Columns:**
- Identity: `pid`, `benchmark`, `model` (base/rl), `block`, `sample`, `idx`.
- Reference: `gt`, `gt_broken` (True only for math500-97).
- Sample info: `finish_reason`, `stop_reason` (str), `n_tokens`, `pred` (extracted answer; null if none).
- Flags: `has_boxed`, `truncated`, `stopword_cut`.
- Grades: `correct_lenient`, `correct_strict`, `grade_timeout` (the grader hit its 3 s limit; counted as wrong).

**Summary** (math500-97 excluded):

| benchmark | model | samples | problems | pass@1 lenient | pass@1 strict | boxed | truncated | stop-word cut | grade timeouts |
|---|---|---|---|---|---|---|---|---|---|
| math500 | base | 63,872 | 499 | 0.611 | 0.611 | 0.904 | 0.011 | 0.007 | 5 |
| math500 | rl | 63,872 | 499 | 0.761 | 0.761 | 0.996 | 0.003 | 0.000 | 0 |
| minerva_math | base | 34,816 | 272 | 0.230 | 0.229 | 0.925 | 0.020 | 0.034 | 90 |
| minerva_math | rl | 34,816 | 272 | 0.352 | 0.352 | 0.997 | 0.003 | 0.001 | 104 |

- **Minerva base pass@1 of 0.230 matches the paper's Figure 2 (~0.23).**
- **Lenient vs strict differ on only 69 samples** (28 unique answer pairs, mostly x100 / /100 matches; one, math500-217, is a wrong answer accepted via x100 plus the 1e-4 relative tolerance). Use `correct_strict` for judge analyses as planned; the choice barely matters.
- **Timeouts:** keep them as wrong for pass@k (paper parity). In within-problem judge analyses, **drop rows with `grade_timeout == True`**, since their label is unknown, not wrong (~0.3% of Minerva samples).

How it was done, for reference (no need to redo):
Use the paper's code, unchanged (clone `LeapLabTHU/limit-of-RLVR`, `math/examples/math_eval`; add `latex2sympy` to `sys.path`). The pilot and quick-grade cells already do this:
1. `postprocess(text)`: strip, then cut at the first stop word (same list as above).
2. `pred = run_execute(None, code, 'qwen-boxed', bench)[0]`: last `\boxed{}`, else "the answer is", else the last number.
3. `math_equal(pred, gt)` in a `pebble` `ProcessPool` with a 3 s timeout. Timeouts and errors count as wrong.

Grade **twice**:
- **Lenient** (paper default): `math_equal(pred, gt)`. Use this for pass@k, so we match the paper.
- **Strict**: `math_equal(pred, gt, include_percentage=False)`. This turns off the ×100 / ÷100 numeric leniency. Use it for all judge analyses. Real Minerva false positives exist: `minerva_math-43` (6e13 accepted for 6e11) and `minerva_math-46` (15625 accepted for 156.25).

Also:
- **Exclude `math500-97`** (`gt_broken`). Its reference `\text{east}` normalizes to an empty string, so it can't be graded correctly.
- **Speed:** grade each unique `(pred, gt)` pair once and map the result back. Answers repeat a lot (RL especially), so this should cut the work by a large factor. Grading everything row by row was too slow before. Write results in chunks so a disconnect doesn't lose everything.
- **Flags per sample:** `has_boxed`, `truncated` (`finish_reason == 'length'`), `stopword_cut` (`stop_reason` in the bare words), `n_tokens`.
- **Save** `graded_main.parquet` without `token_ids`. Cast `stop_reason` to str first; mixed types break parquet.

### Step 2: Reproduce the paper (pipeline check)
- **pass@k:** k = 1, 2, 4, …, 128, with the unbiased estimator `1 − C(n−c, k)/C(n, k)`. Use the **lenient** grader (timeouts count as wrong), both models, both benchmarks. Plot it next to Yue et al.'s Figure 2.
- **Coverage split** vs. their Table 2. For this pair, the paper reports 3.6% of MATH500 problems as base-only at k = 128.

### Step 3: Problem groups
Groups come from all 128 samples per model, using **strict** labels (timeouts count as not correct):
- **shared:** base ≥ 1 correct and RL ≥ 1 correct.
- **base-only:** base ≥ 1 correct, RL 0/128. Call it "RL 0/128" in the write-up and report the RL counts; 0/128 isn't proof RL can never solve it.
- **RL-only** and **neither.**

### Step 4: Feature table
Start from `features_main.parquet` (section 6). Merge with the base rows of `graded_main.parquet` on `pid` + `sample`, then add `log_len = log(n_scored)`. The pilot's span variants (`head20_*`, `tail20_*`, `pre_boxed_*`, `boxed_span_*`) need the raw shards and are exploratory (Step 6).

### Step 5: Analysis plan (agreed Nov 27, before anyone looked at score-vs-correctness results)
This is the core plan. **Mark, you're free to add anything you think is worth analysing**: other scores, models, plots, subsets, tests. The one rule: P1–P3 below stay the primary tests, because they were chosen before seeing results. Anything added gets reported as additional or exploratory, so the headline claims can't be accused of being picked after the fact. If you think one of the plan's choices is wrong, flag it and we'll discuss; don't silently swap it.

> **QA note:** a separate run of this plan (done with Claude Code) will be compared against your results once you're done. Please don't look at it first: the check only works if the two runs are independent. Your additions won't have a counterpart there, and that's fine.

#### 5.0 Shared definitions (apply to every test unless stated)
- **Analysis pool:** base samples with `has_boxed == True`. Exclude:
  - `gt_broken` (math500-97)
  - the 3 samples with `n_scored == 0`
  - samples with `grade_timeout == True` (their label is unknown)
- **Label:** `correct_strict`.
- **Scores:** `base_lp_mean`, `rl_lp_mean`, `small_lp_mean`, `ratio_mean` (per-token means, final EOS included), plus `base_minus_small = base_lp_mean − small_lp_mean`. **Control:** `log_len = log(n_scored)`.
- **Usable problem:** at least 1 correct and at least 1 wrong sample in the pool.
- **Benchmarks are pooled** for P1–P3. `pid` already contains the benchmark name, and each problem has its own baseline, so no benchmark term is needed.
- **AUROC within a problem:** the probability that a random correct sample outscores a random wrong one (ties count ½; the same as `sklearn.metrics.roc_auc_score`).
- **Bootstrap:** resample *problems* with replacement, 2,000 resamples, seed 0, percentile 95% CIs.
- **Conditional logit:** `statsmodels.discrete.conditional_models.ConditionalLogit(y, X, groups=pid)`, no intercept.
  - **Fitting:** z-score the predictors over the pool, fit, then convert to the raw scale (β_raw = β_z / sd; Cov_raw = D·Cov_z·D with D = diag(1/sd)). All tests are on the raw scale.
  - **If it's too slow** with 128 samples per group, use statsmodels `Logit` with problem dummies as a fallback, and say so.

#### 5.1 Primary tests: three, Holm-corrected at family-wise α = 0.05 (`statsmodels.stats.multitest.multipletests(method='holm')`)

**P1. Is the log-ratio the right combination of the two models?**
- **Model M1:** `correct ~ base_lp_mean + rl_lp_mean + log_len`, on all usable problems.
- **Test:** two-sided Wald test of **β_base + β_RL = 0**, i.e. (β_b + β_r)² / Var(β_b + β_r) ~ χ²(1).
- **Interpretation:** the KL theory's judge, `log π_RL − log π_base`, implies β_RL = −β_base. Rejection means the theory's combination isn't what predicts correctness. Report both coefficients and their signs, since they show what does predict it.

**P2. Is base confidence 7B-specific knowledge, or generic fluency?**
- **Model M2:** M1 + `small_lp_mean`.
- **Test:** two-sided Wald test of **β_base = 0**.
- **Also report:** the variance inflation factors (VIFs) of M2's predictors, computed after subtracting each problem's mean (base and small correlate at r = 0.87 across samples).
- **Interpretation:**
  - **Significant and positive:** the 7B model's confidence carries correctness information beyond what a 0.5B model finds fluent.
  - **Not significant:** inconclusive, especially if VIFs are high. Don't read it as "no effect."

**P3. Can RL recognize the solutions it lost?** (the headline)
- **On base-only usable problems:** compute each problem's AUROC of `rl_lp_mean`.
- **Test:** two-sided Wilcoxon signed-rank of (AUROC − 0.5) across problems (`scipy.stats.wilcoxon`, default settings).
- **Report:** median and mean AUROC with bootstrap CIs, and the number of problems.
- **If fewer than 8 base-only problems are usable,** P3 is descriptive only: no p-value, and Holm runs over P1–P2.

#### 5.2 Secondary (estimates with 95% CIs; no multiplicity correction; reported as secondary)
- **S1:** β_RL in M1 with its CI. Does RL's likelihood add anything beyond base confidence? (Pilot: ≈ 0.)
- **S2: Within-problem AUROC table.**
  - **Scores:** `base_lp_mean`, `rl_lp_mean`, `small_lp_mean`, `ratio_mean`, `base_minus_small`, and `log_len` alone.
  - **Split:** {shared, base-only} × {math500, minerva_math, pooled}.
  - **Report:** mean AUROC over usable problems, with bootstrap CIs.
  - **Paired Wilcoxon** on per-problem AUROC differences (pooled, per group): base vs rl, rl vs ratio, base vs ratio, base vs small.
- **S3: Top-1 rescue on base-only usable problems.** For each score, is the highest-scoring pool sample correct? (Ties are broken at random, seed 0.)
  - **Report:** the rate across problems vs. chance (mean over problems of c_boxed / n_boxed) and vs. base majority vote, pooled and per benchmark.
- **S4: Selection accuracy vs. k**, for k ∈ {1, 2, 4, 8, 16, 32, 64, 128}, on all non-broken problems, per benchmark.
  - **Subsets:** for each problem, draw 200 random size-k subsets of base's 128 samples (seed 0), and keep only the boxed samples in each subset. A subset with none boxed counts as a wrong pick. Grade timeouts count as wrong here (paper parity).
  - **Selectors:**
    - **base random:** one random boxed sample.
    - **base majority vote:** the most common `pred` string; ties broken at random.
    - **argmax:** the single highest-scoring sample, for each of the four scores.
    - **weighted votes:** with s = `base_lp_mean`, `rl_lp_mean`, `ratio_mean`, each sample gets weight `exp((s − max s)/τ)` with **τ = 0.05 fixed**. Weights are summed per `pred` string and the top answer wins.
    - **RL majority vote:** the same procedure on a random size-k subset of RL's samples.
    - **RL single:** RL pass@1.
    - **oracle:** base strict pass@k.
  - **Correctness:** a picked answer counts as correct if that `pred` is correct for that problem.
  - **Report:**
    - accuracy curves
    - the recovered fraction `R(k) = (selector − RL maj) / (oracle − RL maj)`
    - at k = 128, the per-problem difference (base-confidence weighted vote − RL majority vote) with a bootstrap CI
    - the same curves on base-only problems alone, where RL majority vote is 0 by definition
- **S5:** P1–P3 separately for each benchmark.
- **Robustness:** rerun P1–P3 and S2 with:
  - (a) no-EOS scores (`*_noeos`)
  - (b) `correct_lenient`
  - (c) truncated and `stopword_trimmed` samples excluded
  - (d) length-residualized scores: each score regressed on `log_len` within each benchmark, residual used, `log_len` then dropped from the models
  - (e) for P1/P2 only: problem-bootstrap CIs for the coefficients, in place of model-based standard errors

### Step 6: Exploratory ideas (label as such; no claims rest on these; add your own)
- **E1 High-entropy "forking" tokens:** keep only the top 20% of positions by *base* entropy within each sample, and recompute the mean lp of each model and the mean ratio over those positions. Report AUROC (as in S2) and M1 on them. This follows the "80/20" finding that RLVR's changes concentrate on high-entropy tokens.
- **E2 Trajectories and early judging:** plot the running mean of `lp_rl − lp_base` along the response, correct vs. wrong. Report the AUROC of each score computed on only the first 10% / 25% / 50% of tokens.
- **E3 Entrance:** compare the scores on the first 64 response tokens vs. the rest (cf. Zhou & Li, arXiv 2608.29188).
- **E4 Pilot span variants:** `head20_*`, `tail20_*`, `pre_boxed_*` (tokens before the last `\boxed{`), `boxed_span_*`.
- **E5 Reflection phrases:** count "wait", "let me check", "verify", "double-check" in each sample's text. How do the counts relate to correctness and to each score?
- **E6 Hand-check:** for 20 base-only "rescues" (top-1 picks by `rl_lp_mean` and `base_lp_mean` that are correct), is the reasoning actually right, or a lucky final answer?

---

## 8. Gotchas

- **Only base samples are scored.** RL samples exist only as text + grades.
- **uid format** is `pid|block|sample` (block = 0) in the main run, `pid|seed|sample` in the pilot.
- **`len(lp)` ≠ `n_tokens`** for stop-string samples (trimmed), and 3 samples have length 0. Use `n_scored = len(lp)` as the length in all score analyses.
- **The last token is often EOS.** Its log-prob can differ a lot between models. Report a no-EOS variant.
- **Entropy is float16.** Cast to float32 before summing or averaging.
- **Use boxed-only pools for selection and judging**, or the 16k-token loops win argmax contests (built into the Step 5 plan).
- **Grader:** lenient for pass@k (paper parity), strict for everything about the judge. Always exclude `math500-97`.
- **Within-problem comparisons only.** Pooled correlations across problems can flip sign (Simpson's paradox: easy problems have both higher likelihoods and more correct samples). Fixed effects or per-problem AUROC handle this.
- **Base-only counts will be small** (the paper implies ~18 MATH500 problems). State intervals plainly; Minerva adds a few more.
- **RL samples are repetitive** on some problems. That's fine for majority vote, but don't treat them as independent draws in variance calculations.
- **Scripts live in notebook cells** (`%%writefile gen_main.py` / `score_main.py`), and `/content` is wiped on restart. Copy them to Drive (`!cp score_main.py {P}/`) to keep them with the data.

---

## 9. Compute and credits

- **Generation:** ~94 Colab credits (A100).
- **Scoring:** base ~21 credits (L4, ~10.5 h); RL about the same; 0.5B a few. All done.
- **Grading and analysis:** CPU runtime, essentially free.
- **Budget:** Sarthak started with 290 credits, Mark with 100.

## 10. References

- **Yue et al.**, *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* arXiv 2504.13837. Code: `github.com/LeapLabTHU/limit-of-RLVR` (prompts, stop words, parser, grader all from `math/examples/math_eval`).
- **Zhou & Li**, *Locked at the Entrance, Open Inside*, arXiv 2608.29188.
- **Wang et al. (2025)**, *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning*. The basis for the high-entropy token analysis.
- **Project design doc** (full plan, pilot tables, related work): https://claude.ai/artifact/DdX4Tha9Vja2Ruia6QYe7M. Note that it still lists AIME24 in the main plan; this handoff is newer.
