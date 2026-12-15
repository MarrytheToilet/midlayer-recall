"""Independent implementation checks against full forwards and HF generate."""

import torch

from trace_qa.runtime import cache_tensors


def maximum_delta(first, second):
    if len(first) != len(second):
        return None
    return max((abs(a - b) for a, b in zip(first, second)), default=0.0)


@torch.inference_mode()
def hf_greedy(runner, prompt, budget):
    config = runner.greedy_config(budget)
    ids = torch.tensor([prompt], device=runner.device)
    output = runner.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
    answer = output[0, len(prompt):].tolist()
    for index, token in enumerate(answer):
        if token in runner.eos_ids:
            return answer[:index]
    return answer


@torch.inference_mode()
def cache_check(runner, prompt, cue, logit_tolerance):
    prefill = runner.forward(prompt, last_only=True)
    cache = prefill.past_key_values
    old_prefix = [(key.clone(), value.clone()) for key, value in cache_tensors(cache)]
    incremental = runner.forward([cue], past=cache, last_only=True).logits[0, -1].float()
    prefix_unchanged = all(
        torch.equal(old_k, new_k[:, :, :len(prompt)]) and torch.equal(old_v, new_v[:, :, :len(prompt)])
        for (old_k, old_v), (new_k, new_v) in zip(old_prefix, cache_tensors(cache))
    )
    del old_prefix, prefill, cache
    full = runner.forward(prompt + [cue], last_only=True, use_cache=False).logits[0, -1].float()
    delta = float((full - incremental).abs().max())
    argmax_equal = int(full.argmax()) == int(incremental.argmax())
    return {"max_abs_logit_delta": delta, "tolerance": logit_tolerance,
            "argmax_equal": argmax_equal, "prompt_kv_unchanged": prefix_unchanged,
            "passed": delta <= logit_tolerance and argmax_equal and prefix_unchanged}


@torch.inference_mode()
def check_case(runner, row, budget=50, logprob_tolerance=0.125, logit_tolerance=0.25):
    text, prompt = runner.prompt(row["question"])
    canonical = runner.canonical_tokens(text, prompt, row["canonical_answer"])
    baseline = runner.generate(prompt, budget)
    teacher = runner.teacher_logprobs(prompt, baseline.answer_token_ids)
    full_teacher = runner.full_teacher_logprobs(prompt, baseline.answer_token_ids)
    delta = maximum_delta(teacher, baseline.token_logprobs)
    checks = {"teacher_forcing": {"passed": delta is not None and delta <= logprob_tolerance,
                                   "max_abs_logprob_delta": delta, "tolerance": logprob_tolerance},
              "hf_generate": {"passed": baseline.answer_token_ids == hf_greedy(runner, prompt, budget)},
              "canonical_prefix": {"passed": canonical["prefix_stable"]}}
    cue = baseline.answer_token_ids[0] if baseline.answer_token_ids else canonical["cue_token_id"]
    if baseline.answer_token_ids:
        selfcue = runner.generate(prompt, budget, forced_cue=cue)
        checks["self_cue"] = {"passed": selfcue.answer_token_ids == baseline.answer_token_ids,
                               "max_abs_logprob_delta": maximum_delta(selfcue.token_logprobs, baseline.token_logprobs)}
        if budget >= 2:
            layer = len(runner.model.model.layers) // 2
            for mode in ("noop", "identity"):
                with runner.cue_hook(layer, "attention", [len(prompt)], mode) as attention:
                    with runner.cue_hook(layer, "mlp", [len(prompt)], mode) as mlp:
                        patched = runner.generate(prompt, budget, forced_cue=cue)
                hook_delta = maximum_delta(patched.token_logprobs, baseline.token_logprobs)
                events = {"attention": attention.events, "mlp": mlp.events}
                once = all(len(value) == 1 and value[0]["position"] == len(prompt) for value in events.values())
                checks[f"{mode}_hooks"] = {
                    "passed": patched.answer_token_ids == baseline.answer_token_ids and once
                              and hook_delta is not None and hook_delta <= logprob_tolerance,
                    "events": events, "layer_zero_based": layer, "max_abs_logprob_delta": hook_delta,
                    "forward_calls": {"attention": attention.calls, "mlp": mlp.calls},
                }
    else:
        checks["self_cue"] = {"passed": True, "skipped": "baseline is empty; no answer cue"}
        checks["noop_hooks"] = checks["identity_hooks"] = {"passed": True, "skipped": "baseline is empty"}
    if cue is not None and cue not in runner.eos_ids:
        checks["cache"] = cache_check(runner, prompt, cue, logit_tolerance)
    else:
        checks["cache"] = {"passed": True, "skipped": "no nonterminal cue"}
    if runner.eos_ids:
        empty = runner.generate(prompt, budget, forced_cue=min(runner.eos_ids))
        checks["empty_answer"] = {"passed": empty.answer_token_ids == [] and empty.stop_reason == "eos"
                                  and runner.teacher_logprobs(prompt, []) == []}
    return {"question_id": row["question_id"], "fixture_only": row.get("fixture_only", False),
            "prompt_length": len(prompt), "prompt_token_ids": prompt, "canonical": canonical,
            "baseline": baseline.asdict(), "decoded_answer": runner.tokenizer.decode(baseline.answer_token_ids, skip_special_tokens=True),
            "numerical_diagnostics": {"full_forward_teacher_max_abs_logprob_delta": maximum_delta(full_teacher, baseline.token_logprobs),
                                      "scoring_backend": "HF teacher forcing, raw logits, incremental cache"},
            "checks": checks, "passed": all(check["passed"] for check in checks.values())}


@torch.inference_mode()
def check_batch(runner, rows, tolerance=0.25):
    """Two differently padded full sequences; compare cue logits to single runs."""
    sequences, prompts = [], []
    for row in rows:
        text, prompt = runner.prompt(row["question"])
        canonical = runner.canonical_tokens(text, prompt, row["canonical_answer"])
        if canonical["prefix_stable"] and canonical["answer_token_ids"]:
            sequences.append(prompt + canonical["answer_token_ids"])
            prompts.append(prompt)
        if len(sequences) == 2:
            break
    if len(sequences) != 2:
        return {"passed": False, "error": "Need two canonical answers with stable nonempty tokens"}
    width = max(map(len, sequences))
    pad = runner.tokenizer.pad_token_id
    if pad is None:
        pad = runner.tokenizer.eos_token_id
    ids = torch.tensor([[pad] * (width - len(seq)) + seq for seq in sequences], device=runner.device)
    mask = torch.tensor([[0] * (width - len(seq)) + [1] * len(seq) for seq in sequences], device=runner.device)
    cue_positions = [len(prompt) for prompt in prompts]
    physical = [width - len(seq) + cue for seq, cue in zip(sequences, cue_positions)]
    unpatched = runner.forward(ids, attention_mask=mask, use_cache=False).logits
    reference = [unpatched[i, index].float().clone() for i, index in enumerate(physical)]
    del unpatched
    deltas, argmaxes, selected_lp_deltas, total_variations = [], [], [], []
    for sequence, prompt, target in zip(sequences, prompts, reference):
        single = runner.forward(sequence, use_cache=False).logits[0, len(prompt)].float()
        deltas.append(float((single - target).abs().max()))
        argmaxes.append(int(single.argmax()) == int(target.argmax()))
        selected = int(single.argmax())
        single_lp, batch_lp = single.log_softmax(-1), target.log_softmax(-1)
        selected_lp_deltas.append(float((single_lp[selected] - batch_lp[selected]).abs()))
        total_variations.append(float((single_lp.exp() - batch_lp.exp()).abs().sum() / 2))
    layer = len(runner.model.model.layers) // 2
    with runner.cue_hook(layer, "mlp", cue_positions, "identity") as hook:
        patched = runner.forward(ids, attention_mask=mask, use_cache=False).logits
    hook_deltas = [float((patched[i, index].float() - target).abs().max())
                   for i, (index, target) in enumerate(zip(physical, reference))]
    expected = {(i, physical[i], cue_positions[i]) for i in range(2)}
    observed = {(event["row"], event["local_index"], event["position"]) for event in hook.events}
    return {"passed": expected == observed and len(hook.events) == 2 and all(argmaxes)
                      and max(deltas + hook_deltas) <= tolerance,
            "batch_size": 2, "prompt_lengths": cue_positions, "physical_cue_indices": physical,
            "sequence_lengths": list(map(len, sequences)), "events": hook.events,
            "single_batch_max_abs_logit_deltas": deltas, "argmax_equal": argmaxes,
            "selected_token_logprob_deltas": selected_lp_deltas,
            "distribution_total_variations": total_variations,
            "identity_max_abs_logit_deltas": hook_deltas, "tolerance": tolerance}
