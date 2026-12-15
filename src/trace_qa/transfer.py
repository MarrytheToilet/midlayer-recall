"""Same-cue entity competition at the first differing canonical suffix token."""

import torch

from trace_qa.counterfactual import component_hook


def first_divergence(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return {"index": index, "common_prefix": left[:index], "left_token": a, "right_token": b}
    return None  # Exact-prefix pairs have no shared non-EOS divergence event.


@torch.inference_mode()
def competition(runner, prompt, shared_prefix, own_token, other_token):
    output = runner.forward(prompt + shared_prefix, use_cache=False, last_only=True)
    logits = output.logits[0, -1].float()
    return {"own_minus_other_logodds": float(logits[own_token] - logits[other_token]),
            "own_logprob": float(logits.log_softmax(-1)[own_token]),
            "other_logprob": float(logits.log_softmax(-1)[other_token])}


@torch.inference_mode()
def capture_at(runner, prompt, position, component):
    with component_hook(runner, component, position) as hook:
        runner.forward(prompt, use_cache=False, last_only=True)
    if len(hook.events) != 1:
        raise RuntimeError("A natural-pair capture missed the requested position")
    return hook.before
