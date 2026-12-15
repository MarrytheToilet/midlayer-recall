"""Capture comparable all-layer cue trajectories under the fixed attention perturbation."""

from contextlib import ExitStack
import torch

from trace_qa.hidden import StateCapture, residual_stages
from trace_qa.mediation import path_hooks


@torch.inference_mode()
def capture_cue_trajectory(runner,ids,upstream_layer,downstream_layer,target_tokens,
                           upstream_delta=None,dose=.5):
    position=len(ids)-1
    # Construct clean, then install passive hooks after the intervention hooks.
    # The attention capture consequently contains the actual patched output.
    capture=StateCapture(runner,[position],len(ids))
    events=[]
    with ExitStack() as stack:
        if upstream_delta is not None:
            attention,mlp=stack.enter_context(path_hooks(runner,upstream_layer,downstream_layer,position,
                upstream_delta=upstream_delta,upstream_alpha=dose))
        stack.enter_context(capture)
        output=runner.forward(ids,use_cache=False,last_only=True)
    embedding,states,normalized=capture.tensors()
    states=states[0]
    embedding=embedding[0]
    stages=residual_stages(embedding,states)
    prior=embedding
    error=0.
    for layer in range(len(states)):
        attention_value,middle,mlp_value,residual=states[layer].unbind(0)
        error=max(error,float((prior+attention_value-middle).abs().max()),float((middle+mlp_value-residual).abs().max()))
        prior=residual
    norm_error=float((runner.model.model.norm(states[-1,3])-normalized[0]).abs().max())
    weight=runner.model.lm_head.weight[target_tokens]
    readouts=torch.nn.functional.linear(runner.model.model.norm(stages),weight).float()
    actual=output.logits[0,-1].float()
    logit_error=float((readouts[-1]-actual[target_tokens]).abs().max())
    assert error<=1e-3 and norm_error<=1e-3 and logit_error<=1e-3,(error,norm_error,logit_error)
    if upstream_delta is not None:
        events=attention.events
        assert len(events)==len(mlp.events)==1
    assert not runner.active_hooks
    return {'embedding':embedding,'states':states,'stages':stages,'readouts':readouts,'top_token':int(actual.argmax()),
        'reconstruction_error':error,'normalization_error':norm_error,'logit_error':logit_error,'events':events}
