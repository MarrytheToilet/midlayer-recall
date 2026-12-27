"""Additional contrastive and random-label readers on the fixed 500-question run."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from run_popqa_decoys import (
    DEVICE, collect, emit, encode, first_after, get_model, layers, pad_id, raw_inputs, token_sets,
)
from trace_qa.popqa_decoys import relation_bank, sha, three_shot


def candidate_sets(rows, cfg, tok, active, seed):
    prefix, _ = three_shot(rows, cfg)
    train = rows[cfg["n_eval"]:cfg["n_eval"] + cfg["n_fit"]]
    texts = [prefix + "Question: " + r["question"] + "\nAnswer:" for r in train]
    ids = [encode(tok, t, True) for t in texts]
    bank = relation_bank(train[:-cfg["n_validation"]],
                         lambda a: first_after(tok, texts[0], ids[0], a, True))
    out, keep, excluded = [], [], []
    for i, (r, text, prompt) in enumerate(zip(train, texts, ids)):
        aliases = [first_after(tok, text, prompt, a, True) for a in r["accepted_answers"]]
        others = sorted(t for t in bank[r["relation"]] - set(aliases) if active[t])
        if not active[aliases[0]] or not others:
            excluded.append(dict(id=r["question_id"], reason="no rivals" if not others else "noncontent"))
            continue
        keep.append(i)
        rng = random.Random(f'{seed}:{r["question_id"]}:train')
        draw = rng.sample(others, min(8, len(others)))
        out.append(dict(id=r["question_id"], candidates=[aliases[0]] + draw))
    assert keep[-cfg["n_validation"]:] == list(range(len(train) - cfg["n_validation"], len(train)))
    return out, keep, excluded


@torch.inference_mode()
def features(args, cfg, setup, folder, meta):
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows, _, _, prompts, fits = raw_inputs(tok, cfg)
    model = get_model(args.model, True)
    band = layers(len(model.model.layers), cfg["band"])
    assert band == meta["layers"]
    active, _ = token_sets(tok, model.config.vocab_size)
    examples, keep, excluded = candidate_sets(rows, cfg, tok, active.tolist(), setup["sampling_seed"])
    pad = pad_id(tok)
    train, unused = collect(model, [fits[i] for i in keep], band, pad)
    del unused
    batch = json.loads((folder / "gate.json").read_text())["batch_size"]
    test, _ = collect(model, prompts, band, pad, batch)
    saved = np.load(folder / "reference.npz")
    items = json.loads((folder / "reference_items.json").read_text())
    assert all(r["question_id"] == t["id"] for r, t in zip(rows, items))
    assert not {x["id"] for x in examples} & {x["id"] for x in items}
    ids = torch.tensor(saved["ids"], device=DEVICE)
    final = model.model.norm(test[:, -1]).float() @ model.lm_head.weight.float().T
    delta = (final.log_softmax(-1).gather(1, ids) -
             torch.tensor(saved["final"], device=DEVICE)).abs().max().item()
    assert delta < 0.0001, delta
    print("replay", len(test), "max error", delta, flush=True)
    return (train[:, :-1].contiguous(), test[:, :-1].contiguous(), examples,
            model.get_input_embeddings().weight.detach().float(), ids, delta, excluded)


def rms(x):
    x = x.float()
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


def fit(train, test, examples, embed, ids, setup, nval, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    seq = [r["candidates"] for r in examples]
    n, depth, width = train.shape
    rank, bs = setup["rank"], setup["batch"]
    size = max(map(len, seq))
    lengths = torch.tensor(list(map(len, seq)), device=DEVICE)
    mask = torch.arange(size, device=DEVICE)[None] >= lengths[:, None]
    tokens = torch.tensor([r + [0] * (size - len(r)) for r in seq], device=DEVICE)
    random_y = torch.tensor([rng.randrange(len(r)) for r in seq], device=DEVICE)
    y = torch.stack([torch.zeros_like(random_y), random_y]).repeat_interleave(depth, dim=0)
    x = rms(train).transpose(0, 1).contiguous()
    x_eval = rms(test).transpose(0, 1).contiguous()
    layers2 = depth * 2

    def init():
        w = torch.empty(depth, width, rank, device=DEVICE)
        for layer in w:
            torch.nn.init.xavier_uniform_(layer)
        return torch.nn.Parameter(w.repeat(2, 1, 1))

    u, v = init(), init()
    opt = torch.optim.AdamW([u, v], lr=setup["learning_rate"],
                            weight_decay=setup["weight_decay"], fused=True)
    best = torch.full((layers2,), torch.inf, device=DEVICE)
    best_u, best_v = torch.zeros_like(u), torch.zeros_like(v)
    best_epoch = torch.zeros(layers2, device=DEVICE, dtype=torch.long)
    valid = torch.arange(n - nval, n, device=DEVICE)

    def loss(idx):
        h = torch.bmm(x.index_select(1, idx).repeat(2, 1, 1), u)
        candidates = embed[tokens[idx]].reshape(-1, width)
        e = torch.matmul(candidates, v).view(layers2, -1, size, rank)
        logits = (h.unsqueeze(2) * e).sum(-1).masked_fill(mask[idx].unsqueeze(0), -torch.inf)
        return -logits.log_softmax(-1).gather(-1, y[:, idx, None]).squeeze(-1).mean(1)

    for epoch in range(1, setup["epochs"] + 1):
        for idx in torch.randperm(n - nval, device=DEVICE).split(bs):
            opt.zero_grad(set_to_none=True)
            loss(idx).sum().backward()
            opt.step()
        with torch.no_grad():
            val = loss(valid)
            take = val < best
            best = torch.minimum(val, best)
            best_epoch[take] = epoch
            for buf, src in ((best_u, u), (best_v, v)):
                buf[take] = src[take]
        if epoch in (1, 10, 20, 30):
            print("seed", seed, "epoch", epoch, "best loss",
                  best.reshape(2, depth).mean(1).tolist(), flush=True)
    assert best.isfinite().all() and (best_epoch > 0).all()
    # Each head uses its own peak. Every score is independent of its rival set.
    with torch.no_grad():
        unique, locations = torch.unique(ids, return_inverse=True)
        h = torch.bmm(x_eval.repeat(2, 1, 1), best_u)
        e = torch.matmul(embed[unique], best_v)
        scores = torch.bmm(h, e.transpose(1, 2)).view(2, depth, len(test), -1)
        peaks = scores.amax(1).gather(2, locations[None].expand(2, -1, -1))
        assert peaks.isfinite().all()
    return peaks.cpu().numpy(), dict(seed=seed, loss=best.reshape(2, depth).tolist(),
                                     epoch=best_epoch.reshape(2, depth).tolist(),
                                     random_positive=random_y.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--protocol", type=Path, default=Path("configs/popqa_decoys_20261227.json"))
    p.add_argument("--followup", type=Path, default=Path("configs/popqa_decoys_followup_20261227.json"))
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg, setup = (json.loads(f.read_text()) for f in (args.protocol, args.followup))
    folder = args.out / args.model.name
    meta = json.loads((folder / "reference_metadata.json").read_text())
    assert meta["protocol_sha256"] == setup["parent_sha256"] == sha(args.protocol)
    assert meta["code_sha256"] == sha(Path(__file__).with_name("run_popqa_decoys.py"))
    assert meta["library_sha256"] == sha("src/trace_qa/popqa_decoys.py")
    assert json.loads((folder / "d0.json").read_text())["passed"]
    output = folder / "probe.npz"
    if output.exists():
        raise FileExistsError(output)
    train, test, examples, embed, ids, delta, excluded = features(args, cfg, setup, folder, meta)
    embed = embed.clone()
    all_scores, runs = [], []
    for seed in setup["seeds"]:
        scores, run = fit(train, test, examples, embed, ids, setup, cfg["n_validation"], seed)
        all_scores.append(scores)
        runs.append(run)
    emit(folder / "probe_metadata.json",
         dict(model=args.model.name, setup_sha256=sha(args.followup), code_sha256=sha(__file__),
              reference_sha256=sha(folder / "reference.npz"), delta=delta, examples=examples,
              excluded=excluded,
              runs=runs, heads=["trained", "random"], layers=meta["layers"]))
    np.savez_compressed(output, peaks=np.stack(all_scores))
    print("done", args.model.name, flush=True)


if __name__ == "__main__":
    main()
