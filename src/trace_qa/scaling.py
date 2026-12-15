"""Bounded-memory replications of the existing gated-response measurements."""

import torch

from trace_qa.branch_predictions import silu_derivative
from trace_qa.review_probes import activations, finite, jacobian_contrast, readout, split_batch


@torch.inference_mode()
def effective_trace(block, x):
    """Exact per-state channel traces, without forming a dense residual Jacobian."""
    base = activations(block, x)
    wg = block.mlp.gate_proj.weight
    wu = block.mlp.up_proj.weight
    wd = block.mlp.down_proj.weight
    gamma = block.post_attention_layernorm.weight
    radius = (x.square().mean(-1, keepdim=True) + block.post_attention_layernorm.variance_epsilon).sqrt()
    h = x.shape[-1]
    writer_dot_x = torch.nn.functional.linear(x, wd.T)
    gate_diagonal = (wg * gamma * wd.T).sum(-1)
    up_diagonal = (wu * gamma * wd.T).sum(-1)
    gate = base["u"] * silu_derivative(base["a"]) * (
        gate_diagonal / radius - base["a"] * writer_dot_x / (h * radius.square()))
    up = base["g"] * (
        up_diagonal / radius - base["u"] * writer_dot_x / (h * radius.square()))
    return gate + up


def as_scalar(value):
    value = float(value)
    return value if torch.isfinite(torch.tensor(value)) else None


@torch.inference_mode()
def response_record(block, x, delta, p, epsilon, random_generator=None, structured_delta=None):
    """Keep the original finite definitions and report every branch separately."""
    base = activations(block, x)
    axis, remainder = split_batch(delta, p)
    results = {}
    vectors = {}
    for name, direction in (("full", delta), ("axis", axis), ("orth", remainder)):
        result = finite(block, x, direction, p, epsilon, base)
        results[name] = {k: as_scalar(v) for k, v in result.items() if k not in ("vectors", "changed")}
        vectors[name] = result["vectors"]["full"]
    direct = float((p * axis).sum())
    feedback = float((p * vectors["axis"]).sum())
    value = {
        "effects": results,
        "finite_gain": feedback / direct if abs(direct) > 1e-8 else None,
        "counteraction": direct * feedback < 0,
        "incoming_projection": direct,
        "induced_projection": feedback,
        "local_kappa": as_scalar(jacobian_contrast(block, x, p, base)["kappa"]),
        "axis_norm_fraction": as_scalar(axis.norm() / delta.norm().clamp_min(1e-12)),
        "orth_norm_fraction": as_scalar(remainder.norm() / delta.norm().clamp_min(1e-12)),
        "projection_cosine_error": as_scalar(abs((p * remainder).sum()) / (p.norm() * remainder.norm()).clamp_min(1e-12)),
    }
    if random_generator is not None:
        controls = []
        for _ in range(3):
            noise = torch.randn(delta.shape, device=delta.device, dtype=delta.dtype, generator=random_generator)
            noise = split_batch(noise, p)[1]
            noise = noise * remainder.norm() / noise.norm().clamp_min(1e-12)
            controls.append(as_scalar(finite(block, x, noise, p, epsilon, base)["full"]))
        value["gaussian_orth_writes"] = controls
    if structured_delta is not None:
        control = split_batch(structured_delta, p)[1]
        control = control * remainder.norm() / control.norm().clamp_min(1e-12)
        value["structured_orth_write"] = as_scalar(finite(block, x, control, p, epsilon, base)["full"])
    return value, axis, vectors


@torch.inference_mode()
def binding_geometry(left, right, p, epsilon):
    """Natural pair readouts and full-space geometry; no projection is fitted."""
    # p is right-minus-left; tL/tR are left-minus-right on their respective states.
    t_left = -readout(left["h"], p, epsilon)
    t_right = -readout(right["h"], p, epsilon)
    binding = (t_left - t_right) / 2
    preference = (t_left + t_right) / 2
    a = left["states"][:, 3]
    b = right["states"][:, 3]
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    unit_p = p / p.norm().clamp_min(1e-12)
    return {
        "binding": as_scalar(binding), "preference": as_scalar(preference),
        "binding_margin": as_scalar(binding - abs(preference)),
        "unit_state_distances": (a - b).norm(dim=-1).cpu().tolist(),
        "answer_axis_cosines": ((b - a) @ unit_p / (b - a).norm(dim=-1).clamp_min(1e-12)).cpu().tolist(),
    }
