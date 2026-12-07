# grade_main.py: grade every generated sample (base + RL, MATH500 + Minerva) with Yue et al.'s own parser and grader.
# Put this file INSIDE the repo folder  limit-of-RLVR/math/examples/math_eval  and run it from there.
import os, sys, json, time, pickle, argparse                     # standard library
HERE = os.path.dirname(os.path.abspath(__file__))                # the math_eval folder (this file lives there)
sys.path.insert(0, os.path.join(HERE, 'latex2sympy'))            # grader.py does `from latex2sympy2 import ...`
sys.path.insert(0, HERE)                                         # parser.py / grader.py / utils.py live here
# (these two lines run again in every worker process, so the workers can import the grader too)

import multiprocessing as mp                                     # parallel answer extraction
from concurrent.futures import TimeoutError                      # what pebble raises when a grading call runs > 3 s
from parser import run_execute                                   # the paper's answer extraction (last \boxed, "the answer is", last number)
from grader import math_equal                                    # the paper's equivalence check

BENCHES = ['math500', 'minerva_math']
TAGS = ['base', 'rl']
STOP_WORDS = ['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start']  # same list as generation
STOPWORD_REASONS = {'assistant', 'user', '_end', '_start'}       # the bare words that can cut a solution mid-text

def postprocess(text):                                           # exactly what math_eval.py does to the raw output
    code = text.rstrip().strip()
    for sw in STOP_WORDS:
        if sw in code:
            code = code.split(sw)[0].strip()                     # cut at the first stop word
    return code

def extract(args):                                               # runs in a worker: text -> (pred, has_boxed)
    text, bench = args
    code = postprocess(text)
    pred = run_execute(None, code, 'qwen-boxed', bench)[0]       # same call as math_eval.py (None for an empty answer)
    return pred, '\\boxed' in code                               # has_boxed: did the model box an answer?

def grade_one(pred, gt, strict):                                 # runs in a pebble worker, one pair at a time
    return bool(math_equal(pred, gt, include_percentage=not strict))  # lenient = paper default; strict = no x100 / /100 matches

def atomic_pickle(obj, path):                                    # save so a crash never leaves a half-written file
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(obj, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(path + '.tmp', path)

def main():
    import numpy as np, pandas as pd
    from pebble import ProcessPool
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)                     # folder that contains data/ and gen/ (a copy of stats425_main)
    ap.add_argument('--out', default=None)                       # output parquet (default: <root>/graded_main.parquet)
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))  # leave one core free for you
    args = ap.parse_args()
    out = args.out or f'{args.root}/graded_main.parquet'
    work = f'{args.root}/grading_work'                           # checkpoints live here
    os.makedirs(work, exist_ok=True)
    ctx = mp.get_context('spawn')                                # the Mac default; set explicitly so it behaves the same everywhere

    # ---------- 1. extract answers (cached per file) ----------
    frames = []
    for bench in BENCHES:
        with open(f'{args.root}/data/{bench}_prompts.jsonl') as f:
            probs = {r['pid']: r for r in map(json.loads, f)}     # pid -> problem (gt, gt_broken, ...)
        for tag in TAGS:
            cache = f'{work}/extract_{bench}_{tag}.parquet'
            if os.path.exists(cache):                            # already extracted on an earlier run
                frames.append(pd.read_parquet(cache)); print(f'{bench}/{tag}: extraction loaded from cache', flush=True)
                continue
            rows, texts, bad = [], [], 0
            with open(f'{args.root}/gen/{bench}_{tag}_b0.jsonl') as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1; continue
                    p = probs[r['pid']]
                    rows.append({'pid': r['pid'], 'benchmark': bench, 'model': tag, 'block': r['block'], 'sample': r['sample'],
                                 'idx': p['idx'], 'gt': p['gt'], 'gt_broken': bool(p.get('gt_broken', False)),
                                 'finish_reason': r['finish_reason'], 'stop_reason': str(r['stop_reason']),  # str: mixed None/str breaks parquet
                                 'n_tokens': r['n_tokens']})
                    texts.append(r['text'])                      # token_ids are dropped here: we don't need them
            assert bad == 0, f'{bad} broken lines in {bench}_{tag}_b0.jsonl'
            t0 = time.time()
            with ctx.Pool(args.workers) as pool:                 # extraction is pure Python regex work: spread it over all cores
                res = pool.map(extract, [(t, bench) for t in texts], chunksize=256)
            df = pd.DataFrame(rows)
            df['pred'] = [p for p, _ in res]
            df['has_boxed'] = [b for _, b in res]
            df = df.drop_duplicates(['pid', 'block', 'sample'])  # safety: one row per sample
            df.to_parquet(cache, index=False)
            frames.append(df)
            print(f'{bench}/{tag}: {len(df):,} samples extracted in {(time.time() - t0) / 60:.1f} min', flush=True)
    df = pd.concat(frames, ignore_index=True)
    df['pred'] = pd.Series([None if (p is None or (isinstance(p, float) and p != p)) else str(p) for p in df['pred']],
                           dtype=object)                         # pandas turns a missing answer into NaN; force it back to None

    # ---------- 2. grade each unique (pred, gt) pair once ----------
    cache_path = f'{work}/grade_cache.pkl'
    cache = pickle.load(open(cache_path, 'rb')) if os.path.exists(cache_path) else {}  # (pred, gt, strict) -> bool or 'timeout'
    for pred, gt in set(zip(df['pred'], df['gt'])):
        if pred is None:                                         # nothing extracted: wrong (math_equal returns False too)
            cache[(pred, gt, False)] = cache[(pred, gt, True)] = False
        elif str(pred).strip().lower() == str(gt).strip().lower():  # identical strings: math_equal's own first check says True
            cache[(pred, gt, False)] = cache[(pred, gt, True)] = True
    for strict in [False, True]:                                 # lenient pass first, then strict
        if strict:   # strict can only be True where lenient is True (it just drops the x100 / /100 candidates)
            todo = sorted({(p, g) for p, g in zip(df['pred'], df['gt'])
                           if (p, g, True) not in cache and cache.get((p, g, False)) is True}, key=str)
            for p, g in {(p, g) for p, g in zip(df['pred'], df['gt']) if cache.get((p, g, False)) is not True}:
                cache[(p, g, True)] = False                      # lenient False or timeout -> strict False
        else:
            todo = sorted({(p, g) for p, g in zip(df['pred'], df['gt']) if (p, g, False) not in cache}, key=str)
        name = 'strict' if strict else 'lenient'
        print(f'{name}: {len(todo):,} unique (answer, reference) pairs to grade with {args.workers} workers', flush=True)
        t0, last_save = time.time(), time.time()
        with ProcessPool(max_workers=args.workers, context=ctx) as pool:
            fut = pool.map(grade_one, [p for p, _ in todo], [g for _, g in todo], [strict] * len(todo), timeout=3)  # 3 s per call, as in the paper
            it = fut.result()
            for i, (p, g) in enumerate(todo):
                try:
                    cache[(p, g, strict)] = next(it)
                except TimeoutError:
                    cache[(p, g, strict)] = 'timeout'            # counted as wrong, but recorded so we can report it
                except Exception:
                    cache[(p, g, strict)] = 'error'              # counted as wrong
                if time.time() - last_save > 60 or i == len(todo) - 1:  # checkpoint every minute
                    atomic_pickle(cache, cache_path); last_save = time.time()
                if (i + 1) % 5000 == 0 or i == len(todo) - 1:
                    el = time.time() - t0
                    print(f'  {name}: {i + 1:,}/{len(todo):,} pairs | {(i + 1) / el:,.0f} pairs/s | {el / 60:.1f} min', flush=True)
        atomic_pickle(cache, cache_path)

    # ---------- 3. attach grades, flags, save ----------
    look = lambda strict: [cache[(p, g, strict)] for p, g in zip(df['pred'], df['gt'])]
    raw_l, raw_s = look(False), look(True)
    df['correct_lenient'] = [v is True for v in raw_l]
    df['correct_strict'] = [v is True for v in raw_s]
    df['grade_timeout'] = [v in ('timeout', 'error') for v in raw_l]
    df['truncated'] = df['finish_reason'] == 'length'
    df['stopword_cut'] = df['stop_reason'].isin(STOPWORD_REASONS)
    df = df.sort_values(['benchmark', 'model', 'idx', 'sample']).reset_index(drop=True)
    df.to_parquet(out, index=False)

    # ---------- 4. summary ----------
    ok = df[~df['gt_broken']]                                    # math500-97 has a broken reference: excluded here
    summ = ok.groupby(['benchmark', 'model']).agg(samples=('pid', 'size'), problems=('pid', 'nunique'),
        pass1_lenient=('correct_lenient', 'mean'), pass1_strict=('correct_strict', 'mean'),
        boxed=('has_boxed', 'mean'), truncated=('truncated', 'mean'), stopword_cut=('stopword_cut', 'mean'),
        grade_timeouts=('grade_timeout', 'sum'))
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', None)
    print('\n', summ.round(3))
    print(f'\nexcluded broken-reference problems: {sorted(df.loc[df["gt_broken"], "pid"].unique())}')
    print(f'lenient-only correct (x100 leniency): {int((df["correct_lenient"] & ~df["correct_strict"]).sum()):,} samples')
    print(f'saved {len(df):,} rows to {out}')

if __name__ == '__main__':                                        # required on a Mac: worker processes re-import this file
    main()
