import glob, pickle, json, time
import numpy as np, pandas as pd
P = '/content/drive/MyDrive/stats425_main'          # main-run folder on Drive
BENCHES = ['math500', 'minerva_math']
TAGS = ['base', 'rl', 'small']
N_EXPECTED, TOK_EXPECTED = 98816, 73913907          # base samples and their response tokens (from generation and the dry run)
EOS = {151643, 151645}                              # <|endoftext|>, <|im_end|>
STOP_WORDS = {'assistant', 'user', '_end', '_start'}

def load_scores(tag):                               # uid -> (log-probs float32, entropies float16)
    d = {}
    for f in sorted(glob.glob(f'{P}/scores/{tag}/shard_*.pkl')):
        with open(f, 'rb') as fh:
            d.update(pickle.load(fh))
    return d

t0 = time.time()
S = {t: load_scores(t) for t in TAGS}
for t in TAGS:
    print(f'{t:6s}: {len(S[t]):,} samples, {sum(len(v[0]) for v in S[t].values()):,} scored tokens')
uids = set(S['base'])
assert all(set(S[t]) == uids for t in TAGS), 'the three scorers cover different samples'
assert len(uids) == N_EXPECTED, f'expected {N_EXPECTED:,} samples, got {len(uids):,}'

gen = {}                                            # uid -> (benchmark, number of generated tokens, stop_reason, last token id)
for b in BENCHES:
    with open(f'{P}/gen/{b}_base_b0.jsonl') as f:
        for line in f:
            r = json.loads(line)
            ids = r['token_ids']
            gen[f"{r['pid']}|{r['block']}|{r['sample']}"] = (b, len(ids), r['stop_reason'], ids[-1] if ids else None)
assert set(gen) == uids, 'score uids do not match the generation files'

rows, problems = [], []
for uid in uids:
    (lb, eb), (lr, er), (ls, es) = S['base'][uid], S['rl'][uid], S['small'][uid]
    bench, n_gen, stop_reason, last_id = gen[uid]
    n = len(lb)
    eb, er, es = eb.astype(np.float32), er.astype(np.float32), es.astype(np.float32)
    if not (len(lr) == n == len(ls) == len(eb) == len(er) == len(es)):
        problems.append((uid, 'length differs across scorers')); continue     # can't compare token by token: report and skip
    trimmed = isinstance(stop_reason, str) and stop_reason in STOP_WORDS
    if (n > n_gen) or (not trimmed and n != n_gen):  problems.append((uid, f'scored {n} of {n_gen} tokens, stop_reason={stop_reason!r}'))
    for name, a in [('lp_base', lb), ('lp_rl', lr), ('lp_small', ls)]:
        if not (np.isfinite(a).all() and (a <= 1e-3).all()): problems.append((uid, f'bad {name}'))
    for name, a in [('ent_base', eb), ('ent_rl', er), ('ent_small', es)]:
        if not (np.isfinite(a).all() and (a >= -1e-3).all()): problems.append((uid, f'bad {name}'))
    pid, block, sample = uid.split('|')
    row = dict(uid=uid, pid=pid, benchmark=bench, sample=int(sample), n_gen=n_gen, n_scored=n,
               stopword_trimmed=trimmed, ends_eos=(n == n_gen and n > 0 and last_id in EOS))
    if n:
        row.update(base_lp_mean=lb.mean(), rl_lp_mean=lr.mean(), small_lp_mean=ls.mean(), ratio_mean=(lr - lb).mean(),
                   base_ent_mean=eb.mean(), rl_ent_mean=er.mean(), small_ent_mean=es.mean())
        k = n - 1 if row['ends_eos'] else n             # same means without the final EOS token
        if k:
            row.update(base_lp_mean_noeos=lb[:k].mean(), rl_lp_mean_noeos=lr[:k].mean(), small_lp_mean_noeos=ls[:k].mean(),
                       ratio_mean_noeos=(lr[:k] - lb[:k]).mean())
    rows.append(row)

feat = pd.DataFrame(rows).sort_values(['benchmark', 'pid', 'sample']).reset_index(drop=True)
tot = int(feat['n_scored'].sum())
print(f'\nscored tokens per scorer: {tot:,} (dry run said {TOK_EXPECTED:,}); empty samples: {(feat.n_scored == 0).sum()} (expect 3)')
print(f'stop-word trimmed: {feat.stopword_trimmed.sum():,} | ends with EOS: {feat.ends_eos.mean():.3f}')
print(f'problems found: {len(problems)}')
for p in problems[:20]: print('  ', p)
cols = ['base_lp_mean', 'rl_lp_mean', 'small_lp_mean', 'ratio_mean', 'base_ent_mean', 'rl_ent_mean', 'small_ent_mean']
pd.set_option('display.width', 200); pd.set_option('display.max_columns', None)
print('\nmean per-token scores by benchmark (no correctness involved):'); print(feat.groupby('benchmark')[cols].mean().round(3))
print('\nsample-level correlations:'); print(feat[['base_lp_mean', 'rl_lp_mean', 'small_lp_mean', 'n_scored']].corr().round(2))
feat.to_parquet(f'{P}/features_main.parquet', index=False)
print(f'\nsaved {len(feat):,} rows to {P}/features_main.parquet in {(time.time() - t0) / 60:.1f} min')
