"""Score fixed prompts for the PopQA decoy audit. Label use is confined to evaluation."""

import argparse
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from trace_qa.popqa_decoys import (
    layers, matches, raw_records, read_jsonl, relation_bank, sha, three_shot,
)
from trace_qa.protocol import SYSTEM_PROMPT

DEVICE = "cuda:0"


def emit(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def chat_text(tok, question):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
        add_generation_prompt=True, tokenize=False, enable_thinking=False)


def encode(tok, text, raw):
    return tok.encode(text, add_special_tokens=raw)


def first_after(tok, text, ids, answer, raw):
    seq = encode(tok, text + (" " if raw else "") + answer, raw)
    if seq[:len(ids)] != ids or len(seq) <= len(ids):
        raise ValueError("Alias boundary is unstable")
    return seq[len(ids)]


def token_sets(tok, vocab):
    special = set(tok.all_special_ids)
    groups = {letter: [] for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"}
    content = torch.zeros(vocab, dtype=torch.bool)
    for i in range(min(len(tok), vocab)):
        if i in special:
            continue
        word = tok.decode([i], clean_up_tokenization_spaces=False)
        if re.search("[A-Za-z0-9]", word):
            content[i] = True
        first = word.lstrip().upper()[:1]
        if first in groups:
            groups[first].append(i)
    return content.to(DEVICE), [torch.tensor(ids, device=DEVICE) for ids in groups.values()]


def padded(batch, pad):
    width = max(map(len, batch))
    ids = torch.tensor([[pad] * (width - len(x)) + x for x in batch], device=DEVICE)
    mask = torch.arange(width, device=DEVICE) >= width - torch.tensor(
        list(map(len, batch)), device=DEVICE)[:, None]
    pos = (mask.long().cumsum(-1) - 1).clamp_min(0)
    return ids, mask.long(), pos


def collect(model, prompts, band, pad, batch_size=24):
    """One last-position state per block. The last entry is before final normalization."""
    before_norm = []

    def capture(layer, inputs):
        before_norm.append(inputs[0][:, -1].clone())

    hook = model.model.norm.register_forward_pre_hook(capture)
    states, native = [], []
    try:
        for start in range(0, len(prompts), batch_size):
            ids, mask, positions = padded(prompts[start:start + batch_size], pad)
            out = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                        use_cache=False, output_hidden_states=True, logits_to_keep=1)
            assert len(before_norm) == 1
            states.append(torch.stack(
                [out.hidden_states[j][:, -1] for j in band] + [before_norm.pop()], dim=1))
            native.append(out.logits[:, 0].clone())
            del out
    finally:
        hook.remove()
    return torch.cat(states), torch.cat(native)


def ridge_predict(train, test, penalty, nval):
    """Dual form of unpenalized-intercept affine ridge. Hold out final rows for R²."""
    predictions, diagnostics = [], []
    y = train[:-nval, -1].double()
    y0 = y.mean(0)
    for j in range(train.shape[1] - 1):
        x = train[:-nval, j].double()
        x0 = x.mean(0)
        lam = penalty * x.square().sum() / x.shape[1]
        x = x - x0
        gram = x @ x.T
        gram.diagonal().add_(lam)
        coeff = torch.cholesky_solve(y - y0, torch.linalg.cholesky(gram))

        def predict(data):
            return ((data[:, j].double() - x0) @ x.T) @ coeff + y0

        v = train[-nval:, -1].double()
        diagnostics.append(float(1 - (predict(train[-nval:]) - v).square().sum()
                                 / (v - v.mean(0)).square().sum()))
        predictions.append(predict(test).float())
    return torch.stack(predictions, dim=1), diagnostics


def generate_branches(model, tok, prompts, groups, pad, max_new, batch_size):
    """First token greedy, then 36 forced starts. Greedy suffix, no label access."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    n = len(groups) + 1
    for start in range(0, len(prompts), batch_size):
        ids, mask, pos = padded(prompts[start:start + batch_size], pad)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                    use_cache=True, logits_to_keep=1)
        logits = out.logits[:, 0].float()
        first = [logits.argmax(-1)] + [g[logits[:, g].argmax(1)] for g in groups]
        starts = torch.stack(first, dim=1)
        cache = out.past_key_values
        cache.batch_repeat_interleave(n)
        mask = mask.repeat_interleave(n, dim=0)
        pos = pos[:, -1:].repeat_interleave(n, dim=0)
        tokens = [starts.reshape(-1, 1)]
        lps = [logits.log_softmax(-1).gather(1, starts).reshape(-1, 1)]
        for _ in range(1, max_new):
            mask = torch.cat([mask, torch.ones_like(pos)], dim=1)
            pos = pos + 1
            out = model(input_ids=tokens[-1], past_key_values=cache, attention_mask=mask,
                        position_ids=pos, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            lp, t = out.logits[:, 0].float().log_softmax(-1).max(dim=1, keepdim=True)
            tokens.append(t)
            lps.append(lp)
        seq = torch.cat(tokens, dim=1).reshape(-1, n, max_new).tolist()
        values = torch.cat(lps, dim=1).reshape(-1, n, max_new).tolist()
        del out, cache
        for i, (group, ll) in enumerate(zip(seq, values)):
            choices = []
            for j, (row, scores) in enumerate(zip(group, ll)):
                end = next((k for k, token in enumerate(row) if token in eos), len(row))
                # Gate on the full unpatched generation. For alternatives, end at a new line.
                if j:
                    end = next((k for k, token in enumerate(row[:end])
                                if "\n" in tok.decode([token])), end)
                choices.append(dict(first=row[0], ids=row[:end],
                                    text=tok.decode(row[:end], skip_special_tokens=True),
                                    mean=sum(scores[:end]) / max(1, end)))
            yield choices
        if start % (10 * batch_size) == 0:
            print("generated", min(start + batch_size, len(prompts)), time.ctime(), flush=True)


def raw_inputs(tok, cfg):
    rows = raw_records(cfg)
    prefix, demos = three_shot(rows, cfg)
    n, m = cfg["n_eval"], cfg["n_fit"]
    texts = [prefix + "Question: " + r["question"] + "\nAnswer:" for r in rows[:n + m]]
    prompts = [encode(tok, text, True) for text in texts]
    assert max(map(len, prompts)) <= 512
    return rows, demos, texts[:n], prompts[:n], prompts[n:]


def get_model(path, raw):
    dtype = torch.bfloat16 if raw else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": DEVICE},
        attn_implementation="sdpa").eval()
    model.requires_grad_(False)
    return model


def pad_id(tok):
    return tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


@torch.inference_mode()
def prepare_raw(args, cfg, tok):
    rows, demos, texts, prompts, _ = raw_inputs(tok, cfg)
    model = get_model(args.model, True)
    content, groups = token_sets(tok, model.config.vocab_size)
    aliases = [set(first_after(tok, text, prompt, a, True) for a in r["accepted_answers"])
               for r, text, prompt in zip(rows, texts, prompts)]
    print("demonstrations", demos, "input lengths", min(map(len, prompts)), max(map(len, prompts)))
    generated = generate_branches(model, tok, prompts, groups, pad_id(tok), cfg["max_new"],
                                  args.batch_size)
    out = args.out / "generation.jsonl"
    if out.exists():
        raise FileExistsError(out)
    n_correct = gate = 0
    with out.with_suffix(".partial").open("w") as stream:
        for i, choices in enumerate(generated):
            r = rows[i]
            if matches(choices[0]["text"], r["accepted_answers"]):
                n_correct += 1
                gate += choices[0]["first"] in aliases[i]
            stream.write(json.dumps(dict(id=r["question_id"], candidates=choices)) + "\n")
    assert i + 1 == cfg["n_eval"]
    metrics = dict(n=n_correct, gate=gate, rate=gate / max(n_correct, 1), demos=demos,
                   source_sha256=cfg["source_sha256"], config_sha256=sha(args.protocol),
                   batch_size=args.batch_size)
    emit(args.out / "gate.json", metrics)
    print(metrics, flush=True)
    if not metrics["rate"] > cfg["gate"]:
        raise ValueError("First-token gate failed")
    out.with_suffix(".partial").rename(out)


def chat_inputs(args, tok):
    records, texts, ids, fits = [], [], [], []
    for r in read_jsonl("data/flip_supp/popqa_discovery.jsonl"):
        fits.append(encode(tok, chat_text(tok, r["question"]), False))
    root = args.archive / args.model.name
    for split in ("validation", "confirmation"):
        info = {x["question_id"]: x for x in read_jsonl(f"data/flip_supp/popqa_{split}.jsonl")}
        trace = {t["question_id"]: t for t in read_jsonl(root / f"trace_{split}.jsonl")}
        for row in read_jsonl(root / f"pools_{split}.jsonl"):
            qid = row["question_id"]
            if qid not in trace:
                continue
            t = trace.pop(qid)
            text = chat_text(tok, row["question"])
            assert row["question"] == info[qid]["question"]
            assert encode(tok, text, False) == row["prompt_token_ids"]
            assert t["winner"] == row["candidates"][0]["answer_token_ids"][0]
            texts.append(text)
            ids.append(row["prompt_token_ids"])
            records.append(dict(**info[qid], split=split, trace=t, candidates=row["candidates"]))
        assert not trace
    return records, texts, ids, fits


def item_bank(r, tok, text, prompt, raw, by_relation, is_content, win, candidates):
    answers = r["accepted_answers"]
    alias_ids = [first_after(tok, text, prompt, a, raw) for a in answers if a.strip()]
    target = alias_ids[0] if raw else r["trace"]["correct"]
    if raw:
        group = "flip" if win != target else "target_first"
    else:
        group = r["trace"]["group"]
    valid = set(alias_ids) | {target}
    ranked = {}
    for c in candidates:
        if raw:
            if not c["ids"] or not c["text"].strip():
                continue
            tid, avg = c["first"], c["mean"]
            correct = matches(c["text"], answers)
        else:
            if not c["scorable"] or not c["answer_token_ids"]:
                continue
            tid, avg, correct = c["answer_token_ids"][0], c["ll_mean"], c["em"]
        if correct:
            valid.add(tid)
        elif is_content[tid]:
            ranked[tid] = max(ranked.get(tid, -np.inf), avg)
    rel = by_relation[r["relation"]]
    # In the reference-only count the paper excludes only the item's own alias starts.
    native = {t for t in rel.difference(alias_ids) if is_content[t]}
    other = {t for t in rel - valid if is_content[t]}
    same = sorted(set(ranked) - valid, key=lambda t: (-ranked[t], t))
    return dict(id=r["question_id"], split=r.get("split", "raw500"), relation=r["relation"],
                group=group, target=target, canonical=alias_ids[0], winner=win,
                native=sorted(native), other=sorted(other), same=same,
                aliases=sorted(valid), content_target=bool(is_content[target]))


@torch.inference_mode()
def run_readout(args, cfg, tok):
    raw = args.stage == "reference"
    target_file = args.out / (args.stage + ".npz")
    if target_file.exists():
        raise FileExistsError(target_file)
    if raw:
        rows, demos, texts, prompts, fits = raw_inputs(tok, cfg)
        gate = json.loads((args.out / "gate.json").read_text())
        assert gate["rate"] > cfg["gate"] and gate["config_sha256"] == sha(args.protocol)
        assert demos == gate["demos"]
        bank_data = rows
        rows = rows[:len(prompts)]
        generated = list(read_jsonl(args.out / "generation.jsonl"))
        assert [g["id"] for g in generated] == [r["question_id"] for r in rows]
        nval = cfg["n_validation"]
    else:
        rows, texts, prompts, fits = chat_inputs(args, tok)
        bank_data = list(read_jsonl("data/popqa/frozen_v2/discovery_questions.jsonl"))
        nval = len(fits) // 10
        fits = [x for j, x in enumerate(fits) if j % 10] + fits[::10]
    assert len(set(r["question_id"] for r in rows)) == len(prompts)
    model = get_model(args.model, raw)
    pad = pad_id(tok)
    depth = len(model.model.layers)
    band = layers(depth, cfg["band"])
    content, _ = token_sets(tok, model.config.vocab_size)
    is_content = content.tolist()
    print("recording", len(prompts), "eval", len(fits), "fit", band, flush=True)
    train, unused = collect(model, fits, band, pad)
    del unused
    test, native = collect(model, prompts, band, pad, gate["batch_size"] if raw else 24)
    norm = model.model.norm
    W = model.lm_head.weight.float()
    final = norm(test[:, -1]).float() @ W.T
    native_best = native.argmax(1)
    winner = final.masked_fill(~content, -torch.inf).argmax(1)
    winners = winner.tolist()
    check = dict(top1_agree=int((final.argmax(1) == native_best).sum()),
                 n=len(rows), max_logit_error=float((final - native.float()).abs().max()),
                 strict_disagreements=int((native.amax(1) != native.gather(
                     1, final.argmax(1, keepdim=True)).squeeze(1)).sum()))
    if raw:
        check["unpatched_first_agree"] = sum(int(g["candidates"][0]["first"] == best)
                                              for g, best in zip(generated, native_best.tolist()))
    else:
        check["archived_first_agree"] = sum(int(r["trace"]["winner"] == best)
                                             for r, best in zip(rows, native_best.tolist()))
        winners = [r["trace"]["winner"] for r in rows]
    print("reconstruction", check, flush=True)
    if check["top1_agree"] < 0.94 * len(rows):
        raise ValueError("Output reconstruction disagreement")
    del native
    fitted, r2 = ridge_predict(train, test, cfg["ridge"], nval)
    del train
    # All label-free model forward passes and fitting are complete. Now evaluate.
    bank = relation_bank(bank_data, lambda a: first_after(tok, texts[0], prompts[0], a, raw))
    items, selected = [], []
    for i, (r, text, prompt, win) in enumerate(zip(rows, texts, prompts, winners)):
        candidates = generated[i]["candidates"] if raw else r["candidates"]
        item = item_bank(r, tok, text, prompt, raw, bank, is_content, win, candidates)
        ids = set(item["native"] + item["same"] + item["other"] + [win])
        if not raw:
            ids.add(r["trace"]["foil"])
        selected.append([item["target"]] + sorted(ids - {item["target"]}))
        items.append(item)
    width = max(map(len, selected))
    idx = torch.tensor([s + [s[0]] * (width - len(s)) for s in selected], device=DEVICE)
    final_scores = final.log_softmax(-1).gather(1, idx)
    del final
    scores = {}
    for name, states in (("raw", test[:, :-1]), ("ridge", fitted)):
        # log-softmax over the entire vocabulary, never a shortlist.
        parts = []
        for start in range(0, len(items), 16):
            h = states[start:start + 16]
            ix = idx[start:start + 16, None, :].expand(-1, len(band), -1)
            logits = norm(h).float() @ W.T
            parts.append(logits.log_softmax(-1).gather(2, ix).cpu())
        seq = torch.cat(parts).numpy()
        scores[name + "_peak"] = seq.max(axis=1)
        scores[name + "_mean"] = seq.mean(axis=1)
        if name == "raw" and not raw:
            errors = []
            for i, r in enumerate(rows):
                tr = r["trace"]
                for key, token in (("cw", tr["winner"]), ("cf", tr["foil"])):
                    measured = seq[i, :, 0] - seq[i, :, selected[i].index(token)]
                    expected = np.array(tr["raw_" + key])[np.array(band) - 1]
                    errors.append(np.abs(measured - expected))
            check["max_archived_delta"] = float(np.max(errors))
            print("archive agreement", check, flush=True)
            if check["max_archived_delta"] > 0.02:
                raise ValueError("Recomputed raw logit gaps disagree with archive")
    emit(args.out / (args.stage + "_items.json"), items)
    inputs = [args.model / f for f in ("config.json", "tokenizer.json", "tokenizer_config.json",
                                        "model.safetensors.index.json")]
    if not raw:
        inputs.extend([args.archive / args.model.name / f"{f}_{s}.jsonl"
                       for f in ("pools", "trace") for s in ("validation", "confirmation")])
        inputs.extend([Path("data/popqa/frozen_v2/discovery_questions.jsonl")] +
                      [Path(f"data/flip_supp/popqa_{s}.jsonl")
                       for s in ("discovery", "validation", "confirmation")])
    else:
        inputs.extend([Path("data/popqa/test.tsv"), args.out / "generation.jsonl"])
    metadata = dict(model=args.model.name, arm=args.stage, layers=band, precision=str(model.dtype),
                    revision={str(path.name): sha(path) for path in inputs},
                    shard_bytes={f.name: f.stat().st_size for f in args.model.glob("*.safetensors")},
                    torch=torch.__version__, transformers=transformers.__version__,
                    python=platform.python_version(), numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                    code_sha256=sha(__file__), library_sha256=sha("src/trace_qa/popqa_decoys.py"),
                    protocol_sha256=sha(args.protocol), fit_n=len(fits) - nval, val_n=nval,
                    reconstruction=check, r2=r2)
    emit(args.out / (args.stage + "_metadata.json"), metadata)
    np.savez_compressed(target_file, ids=idx.cpu().numpy(), final=final_scores.cpu().numpy(), **scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "chat", "reference"])
    parser.add_argument("model", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("configs/popqa_decoys_20261227.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("outputs/flip_popqa"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = json.loads(args.protocol.read_text())
    assert args.model.name in cfg["models"]
    args.out = args.out / args.model.name
    d0 = json.loads((args.out / "d0.json").read_text())
    assert d0["passed"] and d0["n"] == 24 and d0["model"] == args.model.name
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    print(args.stage, args.model.name, time.ctime(), flush=True)
    if args.stage == "generate":
        prepare_raw(args, cfg, tok)
    else:
        run_readout(args, cfg, tok)
    print("finished", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
