"""Position-scoped upstream perturbations and downstream response tracing."""

from contextlib import ExitStack, contextmanager

import torch

from trace_qa.counterfactual import Component, PositionHook, component_hook, mlp_activation_hook


def restoration_delta(target):
    def delta(before):
        if target.shape != before.shape:
            raise RuntimeError("Invalid intervention restoration shape")
        return target.to(device=before.device, dtype=before.dtype)-before
    return delta


@contextmanager
def position_capture(runner, module, position, input_hook=False, delta=None, alpha=1.0):
    hook = PositionHook(module, position, delta=delta, alpha=alpha, input_hook=input_hook)
    runner.active_hooks.append(hook)
    try:
        yield hook
    finally:
        runner.active_hooks.remove(hook)
        hook.close()


@contextmanager
def path_hooks(runner, upstream_layer, downstream_layer, position, upstream_delta=None,
               upstream_alpha=0.5, mlp_restore=None, mlp_response=None,
               gate_restore=None, up_restore=None, feature_restore=None, feature_response=None, middle_delta=None):
    if mlp_restore is not None and mlp_response is not None:
        raise ValueError("Choose downstream restoration or response injection")
    if feature_restore is not None and feature_response is not None:
        raise ValueError("Choose feature restoration or response injection")
    branch_active = any(value is not None for value in (gate_restore, up_restore, feature_restore, feature_response))
    if branch_active and (mlp_restore is not None or mlp_response is not None):
        raise ValueError("Use branch/feature interventions separately from MLP-output interventions")
    delta = restoration_delta(mlp_restore) if mlp_restore is not None else mlp_response
    with ExitStack() as stack:
        attention = stack.enter_context(component_hook(runner, Component(upstream_layer, "attention"), position,
                                                       upstream_delta, upstream_alpha))
        mlp = stack.enter_context(component_hook(runner, Component(downstream_layer, "mlp"), position, delta, 1.0))
        mlp.branch_hooks = {}
        block = runner.model.model.layers[downstream_layer].mlp
        if middle_delta is not None:
            mlp.branch_hooks["middle"] = stack.enter_context(component_hook(
                runner, Component(downstream_layer, "attention"), position, middle_delta, 1.0))
        if gate_restore is not None:
            mlp.branch_hooks["gate"] = stack.enter_context(position_capture(
                runner, block.act_fn, position, delta=restoration_delta(gate_restore)))
        if up_restore is not None:
            mlp.branch_hooks["up"] = stack.enter_context(position_capture(
                runner, block.up_proj, position, delta=restoration_delta(up_restore)))
        if feature_restore is not None or feature_response is not None:
            feature_delta = restoration_delta(feature_restore) if feature_restore is not None else feature_response
            mlp.branch_hooks["feature"] = stack.enter_context(mlp_activation_hook(
                runner, downstream_layer, position, feature_delta, 1.0))
        yield attention, mlp


@torch.inference_mode()
def capture_path(runner, ids, position, upstream_layer, downstream_layer, **intervention):
    """Capture actual MLP inputs/outputs and raw residual, including active patches."""
    if runner.active_hooks or position != len(ids)-1:
        raise ValueError("A path capture needs a clean runner and the final input position")
    block = runner.model.model.layers[downstream_layer]
    if downstream_layer != len(runner.model.model.layers)-1:
        raise ValueError("This reconstruction requires the final decoder MLP")
    with ExitStack() as stack:
        attention, mlp = stack.enter_context(path_hooks(runner, upstream_layer, downstream_layer, position, **intervention))
        middle = stack.enter_context(position_capture(runner, block.post_attention_layernorm, position, input_hook=True))
        gate = stack.enter_context(position_capture(runner, block.mlp.act_fn, position))
        up = stack.enter_context(position_capture(runner, block.mlp.up_proj, position))
        feature = stack.enter_context(mlp_activation_hook(runner, downstream_layer, position))
        residual = stack.enter_context(position_capture(runner, runner.model.model.norm, position, input_hook=True))
        output = runner.forward(ids, use_cache=False, last_only=True)
    captures = (attention, mlp, middle, gate, up, feature, residual)
    if any(len(hook.events) != 1 for hook in captures):
        raise RuntimeError("A path capture missed its single intended position")
    gated = gate.before
    feature_hook = mlp.branch_hooks.get("feature")
    native_features = feature_hook.before if feature_hook is not None else feature.before
    residual_error = float((middle.before+mlp.after-residual.before).abs().max())
    feature_error = float((gated*up.before-native_features).abs().max())
    if residual_error > 1e-5 or feature_error > 1e-5:
        raise RuntimeError("Path capture does not reconstruct the installed gated decoder")
    return {"attention_before": attention.before, "attention_after": attention.after,
            "middle": middle.before, "gate": gated, "up": up.before, "features": feature.before,
            "features_before": native_features,
            "mlp_before": mlp.before, "mlp_output": mlp.after, "residual": residual.before,
            "logits": output.logits[0, -1].float(), "residual_error": residual_error,
            "feature_error": feature_error, "attention_events": attention.events, "mlp_events": mlp.events,
            "branch_events": {name: hook.events for name, hook in mlp.branch_hooks.items()}}


@contextmanager
def cached_path_capture(runner,downstream_layer,position):
    block=runner.model.model.layers[downstream_layer]
    with position_capture(runner,block.post_attention_layernorm,position,input_hook=True) as middle:
        with position_capture(runner,runner.model.model.norm,position,input_hook=True) as residual:
            yield middle,residual


@torch.inference_mode()
def cached_path_diagnostics(runner,state,mlp,middle,residual,generated=None,readouts=None,
                            mlp_atol=1e-3,mlp_rtol=1e-5,logit_atol=1e-3):
    cached_logits=runner.model.lm_head(runner.model.model.norm(residual.before)).float()
    difference=mlp.before-state["mlp_before"]
    abs_error=float(difference.abs().max())
    relative=float(difference.norm()/state["mlp_before"].norm().clamp_min(1e-12))
    logit_error=float((cached_logits-state["logits"]).abs().max())
    residual_error=float((middle.before+mlp.after-residual.before).abs().max())
    top_equal=int(cached_logits.argmax())==int(state["logits"].argmax())
    probability_error=0.0
    if generated is not None:
        tokens=generated.answer_token_ids
        if len(tokens)>1:
            token,observed=tokens[1],generated.token_logprobs[1]
        else:
            token,observed=generated.eos_token_id,generated.eos_logprob
        if token is None or observed is None:
            raise RuntimeError("Need a generated first suffix token or EOS to validate cached probabilities")
        probability_error=abs(float(cached_logits.log_softmax(-1)[token])-observed)
        top_equal=top_equal and token==int(cached_logits.argmax())
    result={"mlp_abs_error":abs_error,"mlp_relative_error":relative,"full_vocab_logit_error":logit_error,
        "residual_sum_error":residual_error,"generated_logprob_error":probability_error,"argmax_equal":top_equal,
        "passed":(abs_error<=mlp_atol or relative<=mlp_rtol) and logit_error<=logit_atol
                 and residual_error<=mlp_atol and probability_error<=logit_atol and top_equal}
    if readouts:
        result["target_logit_error"]=float((cached_logits[readouts]-state["logits"][readouts]).abs().max())
    vectors={"cached_middle":middle.before,"cached_mlp_before":mlp.before,"cached_mlp_output":mlp.after,
             "cached_residual":residual.before,"cached_logits":cached_logits}
    return result,vectors
