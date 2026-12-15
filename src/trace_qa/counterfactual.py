"""One-position interventions and consistent FP32 scoring of fixed token sequences."""

from contextlib import contextmanager
from dataclasses import dataclass
import re

import torch

from trace_qa.protocol import likelihood_summary, stable_hash


@dataclass(frozen=True)
class Component:
    layer: int
    kind: str

    @property
    def key(self):
        return f"layer_{self.layer:02d}_{self.kind}"


class PositionHook:
    """Participates in LocalRunner.forward's explicit position layout contract."""

    def __init__(self, module, position, delta=None, alpha=0.5, input_hook=False):
        self.position, self.delta, self.alpha = position, delta, alpha
        self.positions = self.valid = None
        self.before = self.after = None
        self.events = []
        self.calls = 0
        self.handle = (module.register_forward_pre_hook(self._pre_hook) if input_hook
                       else module.register_forward_hook(self._hook))

    def _pre_hook(self, module, args):
        changed = self._hook(module, args, args[0])
        return (changed, *args[1:])

    def _hook(self, module, args, output):
        self.calls += 1
        tensor = output[0] if isinstance(output, tuple) else output
        if tensor.shape[0] != 1 or self.positions is None or tensor.shape[:2] != self.positions.shape:
            raise RuntimeError("Counterfactual hooks require one example and an explicit matching position layout")
        if self.events:
            return output
        found = ((self.positions[0] == self.position) & self.valid[0]).nonzero().flatten()
        if not len(found):
            return output
        if len(found) != 1:
            raise RuntimeError("Cue position is not unique")
        index = int(found[0])
        self.before = tensor[0, index].detach().clone()
        self.events.append({"position": self.position, "local_index": index, "call": self.calls})
        if self.delta is None:
            self.after = self.before
            return output
        value = self.delta(self.before) if callable(self.delta) else self.delta
        delta = value.to(device=tensor.device, dtype=tensor.dtype)
        if delta.shape != self.before.shape or not torch.isfinite(delta).all():
            raise RuntimeError("Invalid intervention vector")
        self.after = (self.before + self.alpha * delta).detach().clone()
        changed = tensor.clone()
        changed[0, index] = self.after
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    def close(self):
        self.handle.remove()


def component_module(runner, component):
    layer = runner.model.model.layers[component.layer]
    if component.kind == "attention":
        return layer.self_attn.o_proj
    if component.kind == "mlp":
        return layer.mlp
    raise ValueError(component.kind)


@contextmanager
def component_hook(runner, component, position, delta=None, alpha=0.5):
    hook = PositionHook(component_module(runner, component), position, delta, alpha)
    runner.active_hooks.append(hook)
    try:
        yield hook
    finally:
        runner.active_hooks.remove(hook)
        hook.close()


@contextmanager
def mlp_activation_hook(runner, layer, position, delta=None, alpha=0.5):
    """Patch gated MLP features before down_proj at one actual token position."""
    module = runner.model.model.layers[layer].mlp.down_proj
    hook = PositionHook(module, position, delta, alpha, input_hook=True)
    runner.active_hooks.append(hook)
    try:
        yield hook
    finally:
        runner.active_hooks.remove(hook)
        hook.close()


@torch.inference_mode()
def capture_components(runner, prompt_ids, cue, components):
    hooks = []
    try:
        for component in components:
            hook = PositionHook(component_module(runner, component), len(prompt_ids))
            hooks.append((component, hook))
            runner.active_hooks.append(hook)
        runner.forward(prompt_ids + [cue], use_cache=False, last_only=True)
        if any(len(hook.events) != 1 for _, hook in hooks):
            raise RuntimeError("A component capture missed its cue")
        return {component.key: hook.before for component, hook in hooks}
    finally:
        for _, hook in hooks:
            runner.active_hooks.remove(hook)
            hook.close()


@torch.inference_mode()
def score_sequence(runner, prompt_ids, answer_ids):
    """Whole-sequence FP32 teacher forcing; all comparison branches use this path."""
    output = runner.forward(prompt_ids + answer_ids, use_cache=False)
    logits = output.logits[0]
    if answer_ids:
        selected = logits[len(prompt_ids) - 1:len(prompt_ids) - 1 + len(answer_ids)].float()
        ids = torch.tensor(answer_ids, device=runner.device)
        logprobs = selected.log_softmax(-1).gather(-1, ids[:, None]).squeeze(-1).tolist()
    else:
        logprobs = []
    terminal = logits[-1].float()
    eos = torch.tensor(sorted(runner.eos_ids), dtype=torch.long, device=runner.device)
    stop_logprob = float(terminal[eos].logsumexp(0) - terminal.logsumexp(0)) if len(eos) else None
    summary = likelihood_summary(logprobs)
    return {"token_logprobs": logprobs, **summary, "stop_logprob": stop_logprob,
            "ll_sum_with_stop": summary["ll_sum"] + stop_logprob if answer_ids and stop_logprob is not None else None,
            "ll_mean_with_stop": (summary["ll_sum"] + stop_logprob) / (len(answer_ids) + 1)
                                 if answer_ids and stop_logprob is not None else None}


@torch.inference_mode()
def score_sequence_incremental(runner, prompt_ids, answer_ids):
    """Independent cache-path check for the full-forward intervention implementation."""
    output = runner.forward(prompt_ids, last_only=True)
    from trace_qa.runtime import cache_tensors
    prefix = [(key.clone(), value.clone()) for key, value in cache_tensors(output.past_key_values)]
    prefix_unchanged = True
    logprobs = []
    for index, token in enumerate(answer_ids):
        logprobs.append(float(output.logits[0, -1].float().log_softmax(-1)[token]))
        output = runner.forward([token], past=output.past_key_values, last_only=True)
        if index == 0:
            prefix_unchanged = all(torch.equal(old_k, key[:, :, :len(prompt_ids)]) and torch.equal(old_v, value[:, :, :len(prompt_ids)])
                                   for (old_k, old_v), (key, value) in zip(prefix, cache_tensors(output.past_key_values)))
    terminal = output.logits[0, -1].float()
    eos = torch.tensor(sorted(runner.eos_ids), dtype=torch.long, device=runner.device)
    stop = float(terminal[eos].logsumexp(0) - terminal.logsumexp(0)) if len(eos) else None
    summary = likelihood_summary(logprobs)
    return {"token_logprobs": logprobs, **summary, "stop_logprob": stop, "prompt_kv_unchanged": prefix_unchanged}


def build_pair_inventory(records, minimum_index=0, maximum_index=None):
    pairs, excluded = [], []
    for index, row in enumerate(records):
        if index < minimum_index or maximum_index is not None and index >= maximum_index or row.get("excluded"):
            continue
        pool, evaluation = row["candidates"], row["evaluation"]
        if evaluation["H_clean"]:
            positive, negative, stratum = evaluation["best_correct_index"], 0, "H_clean"
        elif pool[0]["em"]:
            wrong = [i for i, c in enumerate(pool) if not c["em"] and c["scorable"]]
            if not wrong:
                continue
            positive, negative, stratum = 0, max(wrong, key=lambda i: pool[i]["ll_mean"]), "native_correct_control"
        else:
            continue
        pos, neg = pool[positive], pool[negative]
        if not pos["suffix_length"] or not neg["suffix_length"]:
            excluded.append({"question_id": row["question_id"], "stratum": stratum, "reason": "empty_suffix",
                             "positive_index": positive, "negative_index": negative})
            continue
        from trace_qa.protocol import normalize_trivia_answer
        pairs.append({"question_id": row["question_id"], "source_index": index, "stratum": stratum,
                      "positive_index": positive, "negative_index": negative,
                      "positive_is_canonical": normalize_trivia_answer(pos["text"]) == normalize_trivia_answer(row["canonical_answer"]),
                      "positive_suffix_length": pos["suffix_length"], "negative_suffix_length": neg["suffix_length"],
                      "tail_eligible": min(pos["suffix_length"], neg["suffix_length"]) >= 2,
                      "same_cue": pos["answer_token_ids"][0] == neg["answer_token_ids"][0],
                      "LL_margin": pos["ll_mean"] - neg["ll_mean"]})
    return {"pairs": pairs, "excluded_pairs": excluded,
            "selection_uses_labels": True, "foil_selection_uses_labels": False,
            "rule": "Fixed original a_plus/a0 for H_clean; original greedy versus highest-mean-LL wrong for correct controls; never replace an ineligible a_plus"}


def evidence(natural, intervened):
    if len(natural["token_logprobs"]) != len(intervened["token_logprobs"]):
        raise ValueError("Evidence branches must score the identical original token sequence")
    delta = [a - b for a, b in zip(natural["token_logprobs"][1:], intervened["token_logprobs"][1:])]
    length = len(delta)
    return {"E": sum(delta) / length if length else 0.0,
            "E_first": delta[0] / length if length else 0.0,
            "E_tail": sum(delta[1:]) / length if length else 0.0,
            "E_tail_mean": sum(delta[1:]) / (length - 1) if length > 1 else None,
            "suffix_length": length, "suffix_logprob_deltas": delta,
            "stop_effect": natural["stop_logprob"] - intervened["stop_logprob"]
                           if natural["stop_logprob"] is not None and intervened["stop_logprob"] is not None else None}


def matched_random_delta(delta, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(delta.shape, generator=generator, dtype=torch.float32).to(delta.device)
    return noise * (delta.float().norm() / noise.norm().clamp_min(1e-12))


def question_class(question):
    first = re.match(r"\w+", question.lstrip(" \t\r\n\"'“‘("))
    word = first.group().casefold() if first else "other"
    return word if word in ("who", "where", "when", "what", "which", "how") else "other"


def choose_foil(recipient, bank, seed=20261030):
    text_key = lambda text: " ".join(text.casefold().split())
    eligible = [row for row in bank if text_key(row["question"]) != text_key(recipient["question"])]
    same_class = [row for row in eligible if question_class(row["question"]) == question_class(recipient["question"])]
    if not same_class:
        raise ValueError("No distinct foil in the recipient's predefined question class")
    return min(same_class, key=lambda row: (abs(len(row["prompt_token_ids"]) - len(recipient["prompt_token_ids"])),
                                           stable_hash("foil", [recipient["question_id"], row["question_id"]], seed)))


def candidate_flags(candidate):
    ids = candidate["answer_token_ids"]
    maximum_run, run = 0, 0
    previous = None
    for token in ids:
        run = run + 1 if token == previous else 1
        maximum_run = max(maximum_run, run)
        previous = token
    grams = [tuple(ids[i:i + 4]) for i in range(max(0, len(ids) - 3))]
    repetition = 1 - len(set(grams)) / len(grams) if grams else 0.0
    return {"empty": not ids, "length_limit": candidate["stop_reason"] == "length_limit",
            "over_20_tokens": len(ids) > 20, "repeated_token_run": maximum_run >= 8,
            "repeated_4grams": len(ids) >= 12 and repetition >= 0.5,
            "short_answer_eligible": bool(ids) and len(ids) <= 8 and candidate["stop_reason"] != "length_limit"
                                     and maximum_run < 8 and not (len(ids) >= 12 and repetition >= 0.5)}
