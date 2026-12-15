"""Stream a frozen Qwen3-4B checkpoint on CPU for a paired, prompt-only audit.

Each layer shares the common prefix KV states. Padding is on the right.
No generated token enters the prompt. Only last-position states are saved.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def read_records(section):
    for dataset, root in [
        ("TriviaQA", "outputs/flip"),
        ("PopQA", "outputs/flip_popqa"),
    ]:
        run = Path(root) / "Qwen3-4B"
        for split in (
            ["discovery"] if section == "discovery" else ["validation", "confirmation"]
        ):
            groups = {}
            if split != "discovery":
                with (run / f"trace_{split}.jsonl").open() as file:
                    groups = {
                        r["question_id"]: r["group"] for r in map(json.loads, file)
                    }
            with (run / f"pools_{split}.jsonl").open() as file:
                for index, row in enumerate(map(json.loads, file)):
                    key = row["question_id"]
                    if split == "discovery" or groups.get(key) == section:
                        yield (dataset, split, index, key), row["prompt_token_ids"]


def normalize(x, gain):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gain


@torch.inference_mode()
def collect(model, target, section, threads):
    torch.set_num_threads(threads)
    t = time.monotonic()
    keys, ids = zip(*read_records(section))
    prefix = os.path.commonprefix(ids)
    n = len(prefix)
    assert 0 < n < min(map(len, ids))
    weights = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    config = json.loads((model / "config.json").read_text())
    assert (config["hidden_size"], config["num_hidden_layers"], config["head_dim"]) == (
        2560,
        36,
        128,
    )
    assert (
        config["tie_word_embeddings"]
        and config["rms_norm_eps"] == 1e-6
        and not config["use_sliding_window"]
    )

    def weight(name):
        with safe_open(model / weights[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name).float()

    # Preserve the original order for output and discovery holdout selection.
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
    inputs = [torch.tensor([prefix])]
    last = []
    for i in range(0, len(order), 32):
        batch = [torch.tensor(ids[j][n:]) for j in order[i : i + 32]]
        inputs.append(torch.nn.utils.rnn.pad_sequence(batch, batch_first=True))
        last.append(torch.tensor([len(x) - 1 for x in batch]))
    emb = weight("model.embed_tokens.weight")
    h = [F.embedding(x, emb) for x in inputs]
    del emb
    inv = 1.0 / (config["rope_theta"] ** (torch.arange(0, 128, 2).float() / 128))
    angles = torch.outer(torch.arange(max(map(len, ids))).float(), inv).repeat(1, 2)
    cos, sin = angles.cos(), angles.sin()
    masks = {
        x.shape[1]: torch.ones(x.shape[1], n + x.shape[1], dtype=torch.bool).tril(
            diagonal=n
        )
        for x in inputs[1:]
    }
    selected = []
    states = []
    print(
        section,
        "prompts",
        len(keys),
        "prefix",
        n,
        "tokens",
        sum(x.numel() for x in inputs),
        flush=True,
    )
    for layer in range(25 if section == "flip" or section == "control" else 36):

        def get(s):
            return weight(f"model.layers.{layer}.{s}.weight")

        pre, post = get("input_layernorm"), get("post_attention_layernorm")
        qnorm, knorm = get("self_attn.q_norm"), get("self_attn.k_norm")
        wq, wk, wv, wo = [get(f"self_attn.{x}_proj") for x in ["q", "k", "v", "o"]]
        wg, wu, wd = [get(f"mlp.{x}_proj") for x in ["gate", "up", "down"]]
        for i, x in enumerate(h):
            batch, length, dim = x.shape
            begin = n if i else 0
            z = normalize(x, pre)

            def rotated(weight_matrix, gain):
                a = (
                    F.linear(z, weight_matrix)
                    .view(batch, length, -1, 128)
                    .transpose(1, 2)
                )
                a = normalize(a, gain)
                b = torch.cat((-a[..., 64:], a[..., :64]), dim=-1)
                return a * cos[begin : begin + length] + b * sin[begin : begin + length]

            q = rotated(wq, qnorm)
            k = rotated(wk, knorm)
            v = F.linear(z, wv).view(batch, length, -1, 128).transpose(1, 2)
            if not i:
                pk, pv = k, v
            else:
                k = torch.cat((pk.expand(batch, -1, -1, -1), k), dim=2)
                v = torch.cat((pv.expand(batch, -1, -1, -1), v), dim=2)
            a = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(4, dim=1),
                v.repeat_interleave(4, dim=1),
                is_causal=(i == 0),
                attn_mask=masks[length] if i else None,
            )
            x = x + F.linear(a.transpose(1, 2).reshape(batch, length, -1), wo)
            z = normalize(x, post)
            h[i] = x + F.linear(F.silu(F.linear(z, wg)) * F.linear(z, wu), wd)
        if 14 <= layer <= 24 or layer == 35:
            ordered = torch.empty(len(keys), 2560)
            ordered[order] = torch.cat(
                [x[torch.arange(len(x)), end] for x, end in zip(h[1:], last)]
            )
            selected.append(layer)
            states.append(ordered)
        del wq, wk, wv, wo, wg, wu, wd
        print(section, layer + 1, f"{time.monotonic() - t:.2f}s", flush=True)
    torch.save(
        dict(
            keys=keys,
            layers=selected,
            states=torch.stack(states),
            gain=weight("model.norm.weight"),
        ),
        target / f"{section}.pt",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument(
        "--section", choices=["flip", "control", "discovery"], required=True
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    args.target.mkdir(exist_ok=True, parents=True)
    collect(args.model, args.target, args.section, args.threads)
