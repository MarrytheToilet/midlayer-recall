"""Supplementary S3: DoLa decoding on the parent confirmatory questions (configs/flip_supp_protocol_20261203.json).

Uses the official HF hub port (transformers-community/dola, custom_generate/generate.py), batch size 1,
the parent prompts (prompt_token_ids from the parent pools) and the parent grader.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from trace_qa.flip import Model, select_item
from trace_qa.protocol import answer_metrics


def read(path):
    return [json.loads(line) for line in open(path)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/flip_supp_protocol_20261203.json")
    parser.add_argument("--parent", default="configs/flip_protocol_20261203.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", required=True, help="parent run dir with confirmatory pools")
    parser.add_argument("--output", required=True)
    parser.add_argument("--dola-impl", default="baselines/dola_hub.py")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    protocol, parent = json.load(open(args.protocol)), json.load(open(args.parent))
    spec = importlib.util.spec_from_file_location("dola_hub", args.dola_impl)
    dola = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dola)
    model = Model(args.model, torch.float32)
    records = [r for s in parent["confirmatory_splits"] for r in read(Path(args.test) / f"pools_{s}.jsonl")]
    records = records[:args.limit]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "dola_generations.jsonl"
    done = {(r["question_id"], r["setting"]) for r in read(target)} if target.exists() else set()
    settings = protocol["dola"]["settings"]
    eos = sorted(model.eos)
    with open(target, "a") as f:
        for qi, r in enumerate(records):
            ids = torch.tensor([r["prompt_token_ids"]], device=model.device)
            for name, cfg in settings.items():
                if (r["question_id"], name) in done:
                    continue
                kwargs = dict(attention_mask=torch.ones_like(ids), max_new_tokens=protocol["max_answer_tokens"],
                              do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                              repetition_penalty=cfg["repetition_penalty"], pad_token_id=eos[0], eos_token_id=eos)
                with torch.inference_mode():
                    if cfg["dola_layers"] is None:
                        seq = model.model.generate(ids, **kwargs)
                    else:
                        # transformers v5 forwards hidden states only when requested (the 4.x DoLa forced them).
                        seq = dola.generate(model.model, ids, dola_layers=cfg["dola_layers"],
                                            output_hidden_states=True, **kwargs)
                    seq = seq.sequences if hasattr(seq, "sequences") else seq
                tokens = [int(t) for t in seq[0, ids.shape[1]:]]
                tokens = tokens[:next((i for i, t in enumerate(tokens) if t in model.eos), len(tokens))]
                text = model.tokenizer.decode(tokens, skip_special_tokens=True)
                f.write(json.dumps({"question_id": r["question_id"], "setting": name, "tokens": tokens, "text": text,
                                    **answer_metrics(text, r["accepted_answers"])}) + "\n")
                f.flush()
            if qi % 100 == 0:
                print(f"dola {qi}/{len(records)}", flush=True)
    gens = {}
    for g in read(target):
        gens.setdefault(g["setting"], {})[g["question_id"]] = g
    summary = {"model": Path(args.model).name, "n_questions": len(records),
               "greedy_rep1.0_em": float(np.mean([bool(r["candidates"][0]["em"]) for r in records]))}
    items = {}
    for r in records:
        item, _ = select_item(r)
        if item is not None:
            items[r["question_id"]] = item["group"]
    for name in settings:
        g = gens.get(name, {})
        qs = [r["question_id"] for r in records if r["question_id"] in g]
        flip = [q for q in qs if items.get(q) == "flip"]
        control = [q for q in qs if items.get(q) == "control"]
        gained = sum(bool(g[q]["em"]) for q in flip)
        lost = sum(not g[q]["em"] for q in control)
        summary[name] = {"n": len(qs), "em": float(np.mean([bool(g[q]["em"]) for q in qs])) if qs else float("nan"),
                         "n_flip": len(flip), "flip_gained": gained, "n_control": len(control),
                         "control_lost": lost, "net": gained - lost}
    json.dump(summary, open(out / "dola_results.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
