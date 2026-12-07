# Lost but Recognizable? Can RL Recognize the Solutions It Lost

STATS 425 (LLMs in Text Mining, UCLA) final project, by Sarthak and Mark.

## The question

Yue et al. ([arXiv 2504.13837](https://arxiv.org/abs/2504.13837)) show that a base model solves **more** problems than its RL-trained version at large k (pass@k). That advantage needs an oracle to say which of the k samples is right. This project asks whether the **RL model can be that oracle**.

Every base-model sample is teacher-forced through the RL model, the base model itself, and a small 0.5B "fluency" control. The resulting likelihoods are then used to pick out the correct samples. The focus is on **base-only** problems, the ones the RL model no longer solves on its own (0/128 samples).

The theory-motivated judge is the length-normalized log-likelihood ratio `mean(log π_RL − log π_base)`. Under KL-regularized RL, `log π_RL − log π_base = r/β − log Z(x)`, so within a problem the ratio should track the learned reward. The analysis compares this ratio with the RL likelihood alone, the base model's own confidence and the 0.5B control.

## Models and benchmarks

| Role | Model | Revision |
|---|---|---|
| Base (generator and scorer) | `Qwen/Qwen2.5-7B` | `d149729…` |
| RL (generator and scorer) | `hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo` (GRPO zero-RL from Qwen2.5-7B) | `d630142…` |
| Fluency control (scorer only) | `Qwen/Qwen2.5-0.5B` | `060db64…` |

The full commit hashes are in [`config/model_pins.json`](config/model_pins.json). All three models share one tokenizer.

| Benchmark | Problems | Samples per model |
|---|---|---|
| MATH500 | 500 | 128 |
| Minerva Math | 272 | 128 |

## Pipeline

1. **Generation** ([`pipeline/gen_main.py`](pipeline/gen_main.py), [`notebooks/generation.ipynb`](notebooks/generation.ipynb))
   - **Prompt and sampling:** the same as the paper's released code (`LeapLabTHU/limit-of-RLVR`, `math/examples/math_eval`). That means the `qwen-boxed` zero-shot prompt and vLLM 0.34.0 in bf16 at temperature 0.6 and top-p 0.95, with up to 16k new tokens.
   - **Stop rules:** the paper's own.
   - **Seeds:** one fixed seed per sample, `md5('main-v1|{pid}|{block}|{j}')`.
2. **Teacher-forced scoring** ([`pipeline/score_main.py`](pipeline/score_main.py), [`notebooks/teacher_forcing.ipynb`](notebooks/teacher_forcing.ipynb))
   - **What is scored:** each of the 98,816 base samples, read by all three scorers on the exact saved token ids.
   - **What is recorded:** at every response position, the generated token's log-prob and the entropy of the full next-token distribution.
   - **Settings:** raw distributions (T = 1, no top-p), with the final EOS token kept.
3. **Integrity check and features** ([`pipeline/v1_check.py`](pipeline/v1_check.py))
   - **Checks:** all scorers cover the same uids, and token lengths agree with generation. Every log-prob is finite and ≤ 0, and every entropy is ≥ 0.
   - **Output:** the per-sample feature table `features_main.parquet`.
4. **Grading** ([`pipeline/grade_main.py`](pipeline/grade_main.py))
   - **Grader:** the paper's parser and grader, unchanged, at the commit in [`config/repo_commit.txt`](config/repo_commit.txt).
   - **Two label sets:** **lenient** (the paper's default, used for pass@k) and **strict** (no ×100 percentage matching, used for judge analyses).
   - **Output:** `graded_main.parquet`.
5. **Analysis.** The pre-registered plan is in [`docs/handoff.md`](docs/handoff.md) (section 7, Step 5). It has three Holm-corrected primary tests:
   - **P1:** is the log-ratio the right combination? Conditional logit, testing β_base + β_RL = 0.
   - **P2:** does base confidence carry 7B-specific information beyond the 0.5B control?
   - **P3:** on base-only problems, does RL likelihood rank correct samples above wrong ones (per-problem AUROC vs 0.5)?

   The secondary analyses cover AUROC tables, top-1 rescue, selection accuracy vs. k against RL majority vote, and robustness checks.

   The scripts that ran it are in [`analysis/scripts/`](analysis/scripts/), and the full write-up is [`analysis/RESULTS.md`](analysis/RESULTS.md).

## Results in brief

The full numbers, tables and robustness checks are in [`analysis/RESULTS.md`](analysis/RESULTS.md).

- **The pipeline reproduces Yue et al.** The base model overtakes the RL model at large k, from k = 16 (k = 32 on Minerva with corrected labels).
- **Grading fix.** The paper's grader marks Minerva answers like `3.89\times10^{-10}` wrong when the reference is `3.89e-10`. A narrow fix relabels these, and the judge results use the corrected labels. The original labels are reported as a robustness check and change no conclusion.
- **P1: the KL log-ratio is the wrong combination.** Base and RL likelihoods both enter with a positive sign and about equal weight per SD. The constraint β_base + β_RL = 0 is rejected under every variant.
- **P2: inconclusive.** β_base is about 0 once the 0.5B fluency model is added, but its sign flips between benchmarks and with EOS handling (collinearity).
- **P3, the headline: no detectable recognition.** On the 31 base-only problems, RL likelihood's within-problem AUROC averages 0.558 [0.470, 0.647], Wilcoxon p = 0.30. This null holds in every robustness check.
- **The failure isn't RL-specific.** Every likelihood judge (base 7B, 0.5B, RL, log-ratio) is near chance on base-only problems, and on hard shared problems too.
- **Practical upshot.** No selector over base samples beats RL majority vote at any k. On base-only problems every selector is at chance, while the oracle reaches 100%.

## Repository layout

```
analysis/     analysis scripts (scripts/) and the results write-up (RESULTS.md)
pipeline/     generation, scoring, integrity-check and grading scripts
notebooks/    Colab notebooks that drove generation and teacher forcing (outputs stripped)
paper/        LaTeX source (main.tex, refs.bib)
docs/         handoff.md: full design, settings, schemas, pilot results, analysis plan
config/       model revisions, paper-repo commit, vLLM version
```

## Data

The data is **not included** in this repository (about 2 GB). It lives on Google Drive under `stats425_main/`:

- `data/{bench}_prompts.jsonl`: one line per problem, with the reference answer and full prompt
- `gen/{bench}_{base|rl}_b0.jsonl`: generated samples with token ids
- `scores/{base,rl,small}/shard_*.pkl`: `{uid: (logprobs float32, entropies float16)}`, where `uid = pid|block|sample`
- `features_main.parquet`: per-sample score means (98,816 rows)
- `graded_main.parquet`: per-sample grades for base and RL (197,632 rows)

The column schemas are in [`docs/handoff.md`](docs/handoff.md), section 6.

## Reproducing

- **Generation and scoring:** need a GPU. The project used an A100 for generation and an L4 for scoring, on Colab. The scripts are written as notebook cells (`%%writefile`) and resume from Drive after a disconnect.
- **Grading:** needs a clone of `LeapLabTHU/limit-of-RLVR` at the pinned commit. Put `grade_main.py` inside `math/examples/math_eval` and run it from there.
- **Analysis:** CPU only. Put the Drive folder `stats425_main/` at the repository root, next to `analysis/`. Then run the scripts in `analysis/scripts/` in the order listed in [`analysis/RESULTS.md`](analysis/RESULTS.md), section 8. The scripts write the tables, figures and cache files that `RESULTS.md` refers to. Those outputs aren't committed here.

## Notes and caveats

- **`math500-97` is excluded.** Its reference answer normalizes to an empty string.
- **Grade timeouts.** These are counted as wrong for pass@k, to match the paper. They are dropped from the judge analyses, where their label is unknown.
- **Boxed-only pools.** Selection and judging use only samples that contain a `\boxed{}` answer. Without this filter, per-token scores favour long 16k-token repetitive loops.
- **Within-problem comparisons only.** Comparisons are made through problem fixed effects or per-problem AUROC. Pooled correlations across problems are confounded by difficulty.

## References

- Yue et al., *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* arXiv 2504.13837. Code: [LeapLabTHU/limit-of-RLVR](https://github.com/LeapLabTHU/limit-of-RLVR).
- Zhou & Li, *Locked at the Entrance, Open Inside*, arXiv 2608.29188.
- Wang et al. (2025), *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning*.
