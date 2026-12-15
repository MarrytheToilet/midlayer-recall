"""Predict a final gated-MLP response from natural activations and upstream input change."""

import torch


def silu_derivative(preactivation):
    sigmoid = preactivation.sigmoid()
    return sigmoid*(1+preactivation*(1-sigmoid))


@torch.inference_mode()
def linearized_response(block, natural_middle, changed_middle):
    """Use only pre-MLP measurements; no changed MLP output or target readout."""
    z0, z1 = block.post_attention_layernorm(natural_middle), block.post_attention_layernorm(changed_middle)
    dz = z1-z0
    a0 = block.mlp.gate_proj(z0)
    da = torch.nn.functional.linear(dz, block.mlp.gate_proj.weight)
    g0, u0 = block.mlp.act_fn(a0), block.mlp.up_proj(z0)
    du = torch.nn.functional.linear(dz, block.mlp.up_proj.weight)
    dg = silu_derivative(a0)*da
    linear = dg*u0+g0*du
    product = linear+dg*du
    return {"z0":z0, "dz":dz, "gate_pre0":a0, "gate_pre_delta":da,
            "linear_gate_delta":dg, "linear_up_delta":du, "linear_feature_response":linear,
            "linear_mlp_response":block.mlp.down_proj(linear),
            "gate_product_feature_response":product, "gate_product_mlp_response":block.mlp.down_proj(product)}
