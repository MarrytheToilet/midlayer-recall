"""Contrast-axis decomposition and analytic local feedback of a gated MLP."""

import torch

from trace_qa.branch_predictions import silu_derivative


def split_update(update,contrast):
    if update.shape!=contrast.shape or contrast.square().sum()<=0:
        raise ValueError("Need equal nonzero contrast and update shapes")
    parallel=contrast*(update @ contrast)/contrast.square().sum()
    return parallel,update-parallel


@torch.inference_mode()
def contrast_gradient(block,middle,contrast):
    z=block.post_attention_layernorm(middle)
    a=block.mlp.gate_proj(z)
    g,u=block.mlp.act_fn(a),block.mlp.up_proj(z)
    value=block.mlp.down_proj.weight.T @ contrast
    norm=block.post_attention_layernorm
    rms=(middle.float().square().mean()+norm.variance_epsilon).sqrt()
    gradients={}
    for label,grad_z in (("gate",block.mlp.gate_proj.weight.T @ (value*u*silu_derivative(a))),
                         ("up",block.mlp.up_proj.weight.T @ (value*g))):
        weighted=norm.weight*grad_z
        gradients[label]=weighted/rms-middle*(middle @ weighted)/(middle.numel()*rms**3)
    gradients["full"]=gradients["gate"]+gradients["up"]
    return gradients
