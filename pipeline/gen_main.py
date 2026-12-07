import argparse, hashlib, json, os, subprocess, time
from collections import defaultdict

STOP_STRINGS = ['</s>', '<|im_end|>', '<|endoftext|>', 'assistant', 'user', '_end', '_start']
STOP_TOKEN_IDS = [151645, 151643]
SEED_SALT = 'main-v1'

def sample_seed(pid, block, j):
    h = hashlib.md5(f'{SEED_SALT}|{pid}|{block}|{j}'.encode()).hexdigest()
    return int(h[:8], 16) & 0x7FFFFFFF

def durable_write(path, text, mode='a'):
    with open(path, mode) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())

def read_jsonl_tolerant(path):
    rows, bad = [], 0
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    return rows, bad

def repair_jsonl(path):
    rows, bad = read_jsonl_tolerant(path)
    if bad:
        tmp = path + '.tmp'
        durable_write(tmp, ''.join(json.dumps(r) + '\n' for r in rows), mode='w')
        os.replace(tmp, path)
        print(f'  repaired {os.path.basename(path)}: dropped {bad} broken lines', flush=True)
    return rows

def clean_block_file(path, block_size):
    rows, bad = read_jsonl_tolerant(path)
    by_pid = defaultdict(dict)
    for r in rows:
        by_pid[r['pid']].setdefault(r['sample'], r)
    complete = {pid for pid, s in by_pid.items() if set(s) == set(range(block_size))}
    kept = [by_pid[pid][j] for pid in sorted(complete) for j in range(block_size)]
    if bad or len(kept) != len(rows):
        tmp = path + '.tmp'
        durable_write(tmp, ''.join(json.dumps(r) + '\n' for r in kept), mode='w')
        os.replace(tmp, path)
        print(f'  cleaned {os.path.basename(path)}: {bad} broken lines, {len(rows) - len(kept)} rows from '
              f'incomplete or duplicate problems removed, {len(complete)} complete problems kept', flush=True)
    return complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--revision', default=None)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--bench', required=True)
    ap.add_argument('--prompts', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--blocks', required=True)
    ap.add_argument('--block_size', type=int, default=128)
    ap.add_argument('--chunk', type=int, default=50)
    ap.add_argument('--max_num_seqs', type=int, default=256)
    ap.add_argument('--gpu_mem', type=float, default=0.92)
    ap.add_argument('--log', required=True)
    args = ap.parse_args()

    with open(args.prompts) as f:
        problems = [json.loads(l) for l in f]
    blocks = [int(b) for b in args.blocks.split(',')]
    os.makedirs(args.outdir, exist_ok=True)

    def out_path(block):
        return f'{args.outdir}/{args.bench}_{args.tag}_b{block}.jsonl'

    todo = {}
    for b in blocks:
        complete = clean_block_file(out_path(b), args.block_size)
        todo[b] = [p for p in problems if p['pid'] not in complete]
        print(f'[{args.bench}/{args.tag}] block {b}: {len(problems) - len(todo[b])} problems done, {len(todo[b])} to go', flush=True)
    if not any(todo.values()):
        print('nothing to do')
        return

    import vllm
    from vllm import LLM, SamplingParams

    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip().splitlines()[0]
    llm = LLM(model=args.model, revision=args.revision, tokenizer_revision=args.revision,
              dtype='bfloat16', max_model_len=32768, enable_prefix_caching=True,
              gpu_memory_utilization=args.gpu_mem, max_num_seqs=args.max_num_seqs)

    def params_for(pid, block, j):
        return SamplingParams(n=1, temperature=0.6, top_p=0.95, max_tokens=16000,
                              stop=STOP_STRINGS, stop_token_ids=STOP_TOKEN_IDS, seed=sample_seed(pid, block, j))

    prompt_ids_path = f'{args.outdir}/{args.bench}_prompt_ids.jsonl'
    have_prompt_ids = {r['pid'] for r in repair_jsonl(prompt_ids_path)}
    repair_jsonl(args.log)

    for b in blocks:
        for start in range(0, len(todo[b]), args.chunk):
            batch = todo[b][start:start + args.chunk]
            prompts = [p['prompt'] for p in batch for _ in range(args.block_size)]
            params = [params_for(p['pid'], b, j) for p in batch for j in range(args.block_size)]
            t0 = time.time()
            outputs = llm.generate(prompts, params)
            secs = time.time() - t0
            assert len(outputs) == len(batch) * args.block_size
            n_tok, n_trunc, lines, new_pids = 0, 0, [], []
            for i, p in enumerate(batch):
                for j in range(args.block_size):
                    out = outputs[i * args.block_size + j]
                    c = out.outputs[0]
                    lines.append(json.dumps({
                        'pid': p['pid'], 'benchmark': args.bench, 'idx': p['idx'],
                        'model': args.tag, 'block': b, 'sample': j,
                        'text': c.text, 'token_ids': list(c.token_ids),
                        'finish_reason': c.finish_reason, 'stop_reason': c.stop_reason,
                        'n_tokens': len(c.token_ids),
                    }))
                    n_tok += len(c.token_ids)
                    n_trunc += c.finish_reason == 'length'
                if p['pid'] not in have_prompt_ids:
                    new_pids.append(json.dumps({'pid': p['pid'], 'prompt_token_ids': list(outputs[i * args.block_size].prompt_token_ids)}))
                    have_prompt_ids.add(p['pid'])
            durable_write(out_path(b), '\n'.join(lines) + '\n')
            if new_pids:
                durable_write(prompt_ids_path, '\n'.join(new_pids) + '\n')
            durable_write(args.log, json.dumps({
                'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'gpu': gpu, 'vllm': vllm.__version__,
                'model': args.model, 'revision': args.revision, 'bench': args.bench, 'tag': args.tag, 'block': b,
                'problems': len(batch), 'samples': len(batch) * args.block_size, 'tokens': n_tok,
                'truncated': n_trunc, 'seconds': round(secs, 1), 'max_num_seqs': args.max_num_seqs}) + '\n')
            print(f'[{args.bench}/{args.tag}] block {b}: {start + len(batch)}/{len(todo[b])} problems | '
                  f'{n_tok:,} tokens in {secs / 60:.1f} min = {n_tok / secs:,.0f} tok/s | {n_trunc} truncated', flush=True)

    print(f'[{args.bench}/{args.tag}] all requested blocks done')


if __name__ == '__main__':
    main()
