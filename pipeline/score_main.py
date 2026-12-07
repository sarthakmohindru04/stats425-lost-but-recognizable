import argparse, glob, json, os, pickle, time  # standard-library tools: command-line args, file patterns, JSON, files, saving dicts, timing
import numpy as np                              # arrays for token ids and scores (torch is imported later, only if we actually score)

STOP_WORD_REASONS = {'assistant', 'user', '_end', '_start'}  # the paper's text stop words; when one fired, its token is in token_ids but not in the text

def get_decoder(tok_name, revision):            # returns a function: token ids -> text (used only to trim stop words)
    if os.environ.get('SCORE_FAKE_DECODE'):     # test hook for my local mock run; never set on Colab
        return lambda ids: ' '.join(f'w{i}' for i in ids if i < 151643)
    from transformers import AutoTokenizer      # import here so the script starts fast
    tok = AutoTokenizer.from_pretrained(tok_name, revision=revision)  # the Qwen tokenizer, pinned to the same revision as generation
    return lambda ids: tok.decode(ids, skip_special_tokens=True)       # same decoding vLLM used to make the 'text' field

def response_ids(rec, decode):                  # which response tokens to score for one sample
    ids = rec['token_ids']                      # every token vLLM generated
    if rec['stop_reason'] in STOP_WORD_REASONS: # a stop word ended it: the last token(s) aren't part of the answer
        text, m = rec['text'], len(ids)         # the saved text (stop word already removed) and a candidate cut point
        while m > 0 and not text.startswith(decode(ids[:m])):  # shrink the cut until the decoded tokens are a prefix of the saved text
            m -= 1
        lost = text[len(decode(ids[:m])):]      # characters of text we can't cover with whole tokens (a split token like ' user')
        assert (m > 0 or text.strip() == '') and len(lost) <= 10, f"could not match text for {rec['pid']} sample {rec['sample']}: lost {lost!r}"  # empty text is OK (stop word came first); otherwise allow at most 10 lost chars
        ids = ids[:m]                           # keep only the matched tokens (possibly zero)
    return ids                                  # EOS-stopped samples keep their EOS token: "deciding to stop" is part of the response

def load_samples(gen_files, prompt_files, decode):  # read all prompts and samples into memory
    prompt_ids = {}                             # pid -> prompt token ids
    for pf in prompt_files:                     # one shared file per benchmark ({bench}_prompt_ids.jsonl)
        with open(pf) as f:
            for line in f:
                r = json.loads(line)
                prompt_ids[r['pid']] = np.asarray(r['prompt_token_ids'], dtype=np.int32)  # exactly the ids vLLM saw: no re-tokenizing
    samples, seen, broken = [], set(), 0        # list of (uid, prompt ids, response ids); uids seen; count of unreadable lines
    for gf in gen_files:                        # the generation files to score
        with open(gf) as f:
            for line in f:
                try:
                    r = json.loads(line)        # one sample per line
                except json.JSONDecodeError:    # a half-written line (e.g. from a crash)
                    broken += 1                 # count it instead of silently skipping
                    continue
                uid = f"{r['pid']}|{r['block']}|{r['sample']}"  # unique id: problem | block | sample index
                if uid in seen:                 # duplicates can appear if a chunk was rerun after a crash
                    continue
                seen.add(uid)
                samples.append((uid, prompt_ids[r['pid']], np.asarray(response_ids(r, decode), dtype=np.int32)))
    assert broken == 0, f'{broken} broken lines in the sample files: fix them before scoring'  # fail loudly
    n_empty = sum(len(s[2]) == 0 for s in samples)  # samples with zero tokens left to score
    print(f'loaded {len(samples)} samples from {len(gen_files)} files, 0 broken lines, '
          f'{n_empty} with nothing to score (stop word as the very first token)', flush=True)
    return samples

def make_batches(samples, token_budget):        # group samples so each batch has about token_budget padded tokens
    order = sorted(range(len(samples)), key=lambda i: len(samples[i][1]) + len(samples[i][2]), reverse=True)  # longest first: similar lengths together = little padding
    batches, i = [], 0
    while i < len(order):
        longest = len(samples[order[i]][1]) + len(samples[order[i]][2])  # first item is the longest in this batch
        size = max(1, token_budget // longest)  # how many fit in the budget (at least 1, even if one sample alone is over)
        batches.append(order[i:i + size])
        i += size
    return batches

def main():
    ap = argparse.ArgumentParser()              # command-line options (S2 fills these in)
    ap.add_argument('--model', required=True)   # HF name of the scoring model
    ap.add_argument('--revision', default=None) # pinned commit of that model
    ap.add_argument('--tag', required=True)     # 'base', 'rl' or 'small': names the output folder
    ap.add_argument('--gen', nargs='+', required=True)         # generation files to score
    ap.add_argument('--prompt_ids', nargs='+', required=True)  # matching prompt-id files
    ap.add_argument('--outdir', required=True)  # where the score folders go
    ap.add_argument('--tok_name', default='Qwen/Qwen2.5-7B')   # tokenizer for trimming stop words
    ap.add_argument('--tok_revision', default=None)
    ap.add_argument('--token_budget', type=int, default=16384) # padded tokens per forward pass
    ap.add_argument('--slice', type=int, default=1024)         # rows of the output layer computed at once (memory control)
    ap.add_argument('--shard_size', type=int, default=2000)    # samples per saved file
    ap.add_argument('--shard_tokens', type=int, default=3_000_000)  # also save once the buffer holds this many tokens (~25 min on an L4)
    ap.add_argument('--dtype', default='bfloat16')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--dry_run', action='store_true')          # load and check everything, then stop (no GPU needed)
    args = ap.parse_args()

    outdir = f'{args.outdir}/{args.tag}'        # e.g. .../scores/base
    os.makedirs(outdir, exist_ok=True)
    decode = get_decoder(args.tok_name, args.tok_revision)
    samples = load_samples(args.gen, args.prompt_ids, decode)
    if args.dry_run:                            # report and exit before touching torch or a GPU
        lens = np.array([len(p) + len(r) for _, p, r in samples])
        print(f'dry run OK: {len(samples)} samples, {sum(len(r) for _, _, r in samples):,} response tokens, '
              f'longest sequence {lens.max():,} tokens, {len(make_batches(samples, args.token_budget))} batches at budget {args.token_budget}')
        return

    done = set()                                # uids already scored by an earlier (interrupted) run
    existing = sorted(glob.glob(f'{outdir}/shard_*.pkl'))
    for f in existing:
        with open(f, 'rb') as fh:
            done |= set(pickle.load(fh).keys())
    todo = [s for s in samples if s[0] not in done]  # resume: only score what's missing
    n_tok_total = sum(len(s[2]) for s in todo)
    print(f'[{args.tag}] {len(samples)} samples, {len(done)} already scored, {len(todo)} to go ({n_tok_total:,} response tokens)', flush=True)
    if not todo:
        return

    import torch
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, args.dtype)          # 'bfloat16' -> torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(args.device)
    model.eval()                                # inference mode (no dropout)
    assert next(model.parameters()).dtype == dtype, f'model did not load in {args.dtype}'  # the RL checkpoint is stored in float32: make sure it was cast
    assert model.lm_head.bias is None and not getattr(model.config, 'use_sliding_window', False)  # our manual output-layer math assumes no bias, full attention
    print(f'[{args.tag}] loaded {args.model} | attention: {model.config._attn_implementation} | vocab rows: {model.lm_head.weight.shape[0]}', flush=True)
    W = model.lm_head.weight.float()            # output layer in float32: log-probs need the precision
    PAD = 151643                                # <|endoftext|>; any id works since padding sits after every real token

    @torch.inference_mode()                     # no gradients: faster, less memory
    def score_batch(batch):
        L = max(len(p) + len(r) for _, p, r in batch)            # padded length
        ids = torch.full((len(batch), L), PAD, dtype=torch.long) # start all-padding
        for b, (_, p, r) in enumerate(batch):
            n = len(p) + len(r)
            ids[b, :n] = torch.from_numpy(np.concatenate([p, r]).astype(np.int64))  # prompt + response on the left, padding on the right
        ids = ids.to(args.device)
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state  # no attention mask: causal attention means real tokens never see the padding to their right
        rows, targets, lengths = [], [], []
        for b, (_, p, r) in enumerate(batch):
            P, R = len(p), len(r)
            rows.append(h[b, P - 1:P + R - 1])  # off-by-one: position i predicts token i+1, so start at the last prompt position
            targets.append(ids[b, P:P + R])     # the response tokens actually generated
            lengths.append(R)
        H = torch.cat(rows)                     # all response positions in the batch stacked (padding dropped)
        T = torch.cat(targets)
        lp_all = torch.empty(len(T), dtype=torch.float32, device=args.device)   # log-prob of each actual token
        ent_all = torch.empty(len(T), dtype=torch.float32, device=args.device)  # entropy of the model's prediction at each position
        for s in range(0, len(T), args.slice):  # slices keep the giant (positions x 152k vocab) matrix small
            logits = H[s:s + args.slice].float() @ W.T             # float32 logits
            lp = torch.log_softmax(logits, dim=-1)                 # log-probabilities over the vocab
            lp_all[s:s + args.slice] = lp.gather(1, T[s:s + args.slice, None]).squeeze(1)  # pick out the generated token's log-prob
            ent_all[s:s + args.slice] = -(lp.exp() * lp).sum(-1)  # H = -sum p log p, nearly free since we have lp
        lp_all, ent_all = lp_all.cpu().numpy(), ent_all.cpu().numpy()
        out, o = {}, 0
        for (uid, _, _), R in zip(batch, lengths):                 # cut the stacked arrays back into samples
            out[uid] = (lp_all[o:o + R].copy(), ent_all[o:o + R].astype(np.float16))  # log-probs float32, entropy float16 (halves the file size)
            o += R
        return out

    batches = make_batches(todo, args.token_budget)
    shard = max((int(os.path.basename(f)[6:11]) for f in existing), default=-1) + 1  # next file number after the highest existing one: never overwrites
    buf, n_tok, n_done, t0 = {}, 0, 0, time.time()

    def flush():                                # save the buffer as one shard, crash-safely
        nonlocal shard, buf
        path = f'{outdir}/shard_{shard:05d}.pkl'
        with open(path + '.tmp', 'wb') as fh:   # write to a temp file first
            pickle.dump(buf, fh)
            fh.flush()
            os.fsync(fh.fileno())               # force it onto Drive
        os.replace(path + '.tmp', path)         # atomic rename: a shard is either complete or absent
        shard += 1
        buf = {}

    for bi, idx in enumerate(batches):
        res = score_batch([todo[i] for i in idx])
        for uid, (lp, ent) in res.items():      # sanity checks on every sample
            assert np.isfinite(lp).all() and (lp <= 1e-3).all(), f'bad log-probs for {uid}'      # log-probs must be finite and <= 0
            assert np.isfinite(ent).all() and (ent >= -1e-3).all(), f'bad entropies for {uid}'  # entropies must be finite and >= 0
            n_tok += len(lp)
        buf.update(res)
        n_done += len(res)
        if len(buf) >= args.shard_size or sum(len(v[0]) for v in buf.values()) >= args.shard_tokens or bi == len(batches) - 1:  # shard full (by samples or tokens), or last batch
            flush()
            el = time.time() - t0
            print(f'[{args.tag}] {n_done}/{len(todo)} samples | '
                  f'{n_tok:,}/{n_tok_total:,} tokens | {n_tok / el:,.0f} tok/s | {el / 60:.1f} min', flush=True)

    print(f'[{args.tag}] done in {(time.time() - t0) / 60:.1f} min')

if __name__ == '__main__':
    main()
