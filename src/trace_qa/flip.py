"""First-divergence competition between greedy and pool candidates.

Pools are built without labels (greedy plus 36 forced-first-character branches, batched).
Items compare first tokens: the winner chosen by greedy decoding, the best correct pool
candidate, and an unselected wrong pool candidate used as a within-question control.
"""

import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from trace_qa.e1 import CHARACTERS
from trace_qa.protocol import SYSTEM_PROMPT, likelihood_summary


def late_layers(n_layers, fraction):
    count = max(1, math.ceil(fraction * n_layers))
    return list(range(n_layers - count, n_layers))


def band_layers(n_layers, low, high):
    """Layers whose output depth (l + 1) / n_layers lies in [low, high)."""
    return [l for l in range(n_layers) if low <= (l + 1) / n_layers < high]


class Model:
    def __init__(self, path, dtype=torch.float32, device="cuda:0"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, device_map={"": device}).eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos]) - {None}
        self._groups = None

    def groups(self):
        if self._groups is None:
            special = set(self.tokenizer.all_special_ids)
            groups = {c: [] for c in CHARACTERS}
            for token in range(min(len(self.tokenizer), self.model.config.vocab_size)):
                if token in special:
                    continue
                text = self.tokenizer.decode([token], clean_up_tokenization_spaces=False).lstrip().upper()
                if text and text[0] in groups:
                    groups[text[0]].append(token)
            self._groups = {c: torch.tensor(t, device=self.device) for c, t in groups.items()}
        return self._groups

    def prompt(self, question):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def pool(self, prompt, budget=50):
        ids = torch.tensor([prompt], device=self.device)
        first = self.model(ids).logits[0, -1].float().log_softmax(-1)
        cues = {c: int(t[first[t].argmax()]) for c, t in self.groups().items()}
        starts = list(dict.fromkeys([int(first.argmax()), *cues.values()]))
        live = [s for s in starts if s not in self.eos]
        seqs = {s: ([s], [float(first[s])], "length_limit", None) for s in live}
        if live and budget > 1:
            batch = torch.tensor([prompt + [s] for s in live], device=self.device)
            gen = self.model.generate(batch, attention_mask=torch.ones_like(batch), max_new_tokens=budget - 1,
                                      do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.0, return_dict_in_generate=True, output_logits=True,
                                      pad_token_id=next(iter(self.eos)), eos_token_id=sorted(self.eos))
            for row, s in enumerate(live):
                tokens, logprobs, stop, stop_lp = [s], [float(first[s])], "length_limit", None
                for step, logits in enumerate(gen.logits):
                    lp = logits[row].float().log_softmax(-1)
                    token = int(gen.sequences[row, len(prompt) + 1 + step])
                    if token in self.eos:
                        stop, stop_lp = "eos", float(lp[token])
                        break
                    tokens.append(token)
                    logprobs.append(float(lp[token]))
                seqs[s] = (tokens, logprobs, stop, stop_lp)
        candidates, index = [], {}
        branches = [("greedy", None, starts[0])] + [("char36", c, cues[c]) for c in CHARACTERS]
        for kind, char, start in branches:
            if start in self.eos:
                tokens, logprobs, stop, stop_lp = [], [], "eos", float(first[start])
            else:
                tokens, logprobs, stop, stop_lp = seqs[start]
            source = {"kind": kind, "character": char, "cue_token_id": None if char is None else start}
            key = tuple(tokens)
            if key in index:
                candidates[index[key]]["sources"].append(source)
                continue
            index[key] = len(candidates)
            candidates.append({"answer_token_ids": tokens, "token_logprobs": logprobs, "stop_reason": stop,
                               "eos_logprob": stop_lp, **likelihood_summary(logprobs),
                               "text": self.tokenizer.decode(tokens, skip_special_tokens=True),
                               "sources": [source]})
        return candidates


def select_item(record):
    """Return a first-token competition item or (None, exclusion reason). Uses labels."""
    cands = record["candidates"]
    greedy = cands[0]
    if not greedy["answer_token_ids"] or not greedy["scorable"]:
        return None, "greedy_unscorable"
    ok = [c for c in cands[1:] if c["scorable"] and c["answer_token_ids"]]
    correct = [c for c in ok if c["em"]]
    wrong = [c for c in ok if not c["em"]]
    correct_firsts = {c["answer_token_ids"][0] for c in correct} | ({greedy["answer_token_ids"][0]} if greedy["em"] else set())
    g = greedy["answer_token_ids"][0]
    if greedy["em"]:
        group, target = "control", g
        winner = g
    else:
        if not correct:
            return None, "not_covered"
        best = max(correct, key=lambda c: c["ll_mean"])
        target = best["answer_token_ids"][0]
        if target == g:
            return None, "divergence_after_first_token"
        group, winner = "flip", g
    others = [c for c in wrong if c["answer_token_ids"][0] not in correct_firsts | {g}]
    if not others:
        return None, "no_unselected_wrong"
    foil = max(others, key=lambda c: c["ll_mean"])["answer_token_ids"][0]
    return {"group": group, "question_id": record["question_id"], "prefix": record["prompt_token_ids"],
            "winner": winner, "correct": target, "foil": foil}, None


class Recorder:
    """Capture answer-position attention, MLP and block outputs for every layer."""

    def __init__(self, model):
        self.model = model
        self.out = {}
        self.edit = {}

    def __enter__(self):
        self.hooks = []
        for i, layer in enumerate(self.model.layers):
            self.hooks.append(layer.self_attn.register_forward_hook(self._attn(i)))
            self.hooks.append(layer.mlp.register_forward_hook(self._mlp(i)))
        return self

    def _attn(self, i):
        def hook(module, inputs, output):
            self.out[("attn", i)] = output[0][:, -1].float()
        return hook

    def _mlp(self, i):
        def hook(module, inputs, output):
            if i in self.edit:
                output = output.clone()
                output[:, -1] -= self.edit[i].to(output.dtype)
            self.out[("mlp", i)] = output[:, -1].float()
            return output
        return hook

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()

    def residuals(self, embedding):
        """Residual after each block at the last position, shape [batch, layers, d]."""
        resid, states = embedding, []
        for i in range(self.model.n_layers):
            resid = resid + self.out[("attn", i)] + self.out[("mlp", i)]
            states.append(resid)
        return torch.stack(states, 1)
