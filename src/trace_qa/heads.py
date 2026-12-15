"""Capture actual query-head values and construct head/source output updates."""

from contextlib import ExitStack

import torch

from trace_qa.mediation import capture_path


@torch.inference_mode()
def capture_head_path(runner,ids,position,upstream_layer,downstream_layer):
    """Natural full forward; retain only the cue attention row and needed value states."""
    attention=runner.model.model.layers[upstream_layer].self_attn
    n_heads=runner.model.config.num_attention_heads
    n_kv=runner.model.config.num_key_value_heads
    captured={}
    def values_hook(module,args,output):
        assert output.shape[:2]==(1,len(ids)) and "values" not in captured
        captured["values"]=output[0].detach().clone()
    def attention_hook(module,args,output):
        weights=output[1]
        assert weights is not None and weights.shape[:3]==(1,n_heads,len(ids))
        assert "attention" not in captured
        captured["attention"]=weights[0,:,position,:].detach().clone()
    def head_hook(module,args):
        assert args[0].shape[:2]==(1,len(ids)) and "head_input" not in captured
        captured["head_input"]=args[0][0,position].detach().clone()
    with ExitStack() as stack:
        stack.callback(attention.v_proj.register_forward_hook(values_hook).remove)
        stack.callback(attention.register_forward_hook(attention_hook).remove)
        stack.callback(attention.o_proj.register_forward_pre_hook(head_hook).remove)
        state=capture_path(runner,ids,position,upstream_layer,downstream_layer)
    width=captured["head_input"].numel()//n_heads
    values=captured["values"].reshape(len(ids),n_kv,width).permute(1,0,2).contiguous()
    expanded=values.repeat_interleave(n_heads//n_kv,dim=0)
    heads=captured["head_input"].reshape(n_heads,width)
    reconstructed=(captured["attention"][:,:,None]*expanded).sum(dim=1)
    projected=torch.nn.functional.linear(heads.flatten(),attention.o_proj.weight,attention.o_proj.bias)
    head_error=float((reconstructed-heads).abs().max())
    output_error=float((projected-state["attention_before"]).abs().max())
    assert torch.allclose(reconstructed,heads,atol=1e-3,rtol=1e-5)
    assert torch.allclose(projected,state["attention_before"],atol=1e-3,rtol=1e-5)
    return state,{"head_input":heads,"attention":captured["attention"],"values":values,
                  "head_error":head_error,"output_error":output_error}


def expanded_values(source):
    return source["values"].repeat_interleave(source["head_input"].shape[0]//source["values"].shape[0],dim=0)


def project_head_values(weight,head_values):
    n_heads,width=head_values.shape
    return torch.einsum("ohd,hd->ho",weight.reshape(weight.shape[0],n_heads,width),head_values)


def per_head_updates(weight,recipient,donor):
    return project_head_values(weight,donor["head_input"]-recipient["head_input"])


def source_updates(weight,recipient,donor,selected,recipient_groups,donor_groups):
    """Split selected-head donor changes into attention/value and semantic-position factors."""
    a0,a1=recipient["attention"],donor["attention"]
    v0,v1=expanded_values(recipient),expanded_values(donor)
    if a0.shape!=a1.shape or recipient_groups.shape!=donor_groups.shape:
        raise ValueError("Source transfer requires equal-length matched prompts")
    da,dv=a1-a0,v1-v0
    project=lambda value:project_head_values(weight,value)[selected].sum(dim=0)
    result={"attention_change":project((da[:,:,None]*v0).sum(dim=1)),
            "value_change":project((a0[:,:,None]*dv).sum(dim=1)),
            "interaction":project((da[:,:,None]*dv).sum(dim=1))}
    names=("subject_positions","other_question_positions","template_positions","cue_position")
    assert recipient_groups.shape==(4,a0.shape[-1])
    assert torch.all(recipient_groups.sum(dim=0)==1) and torch.all(donor_groups.sum(dim=0)==1)
    for i,name in enumerate(names):
        own=(a0[:,:,None]*v0*recipient_groups[i][None,:,None]).sum(dim=1)
        other=(a1[:,:,None]*v1*donor_groups[i][None,:,None]).sum(dim=1)
        result[name]=project(other-own)
    result["selected2"]=per_head_updates(weight,recipient,donor)[selected].sum(dim=0)
    assert torch.allclose(sum(result[k] for k in ("attention_change","value_change","interaction")),result["selected2"],atol=1e-3,rtol=1e-5)
    assert torch.allclose(sum(result[k] for k in names),result["selected2"],atol=1e-3,rtol=1e-5)
    return result
