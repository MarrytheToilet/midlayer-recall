"""Position-scoped online writer interventions and conditional transport diagnostics."""
from contextlib import ExitStack
import torch
from trace_qa.hidden import StateCapture
from trace_qa.mediation import path_hooks, position_capture
from trace_qa.review_probes import activations, readout
from trace_qa.branch_predictions import silu_derivative


def writer_transform(features, specification):
    if specification['kind']=='permutation':
        return features.index_select(-1, specification['inverse'])
    if specification['kind']=='sign':
        return features*specification['sign']
    if specification['kind']=='native':
        return features
    if specification['kind']=='mean':
        ablated=features.clone();ablated[...,specification['indices']]=specification['values'].to(features.dtype)
        return ablated
    raise ValueError(specification['kind'])


def writer_specs(width, core, device, seed=20261103):
    generator=torch.Generator(device='cpu').manual_seed(seed)
    specs={'native':{'kind':'native'}}
    for i in range(3):
        permutation=torch.randperm(width,generator=generator)
        specs[f'perm{i}']={'kind':'permutation','inverse':permutation.argsort().to(device),'permutation':permutation.to(device)}
    remaining=torch.tensor([i for i in range(width) if i not in set(core.tolist())])
    random=remaining[torch.randperm(len(remaining),generator=generator)[:len(core)]]
    for name,indices in [('flip_core16',core),('flip_random16',random)]:
        sign=torch.ones(width,device=device);sign[indices.to(device)]=-1
        specs[name]={'kind':'sign','sign':sign,'indices':indices.to(device)}
    return specs


@torch.inference_mode()
def capture(runner,ids,upstream,*,attention_delta=None,middle_delta=None,specification=None,offset=None):
    """Capture the actual forward after applying one writer transform at one position."""
    assert not runner.active_hooks
    last=len(runner.model.model.layers)-1;position=len(ids)-1
    passive=StateCapture(runner,[position],len(ids))
    writer=None
    with ExitStack() as stack:
        if specification is not None and specification['kind']!='native':
            writer=stack.enter_context(position_capture(runner,runner.model.model.layers[last].mlp.down_proj,position,input_hook=True,
                delta=lambda f:writer_transform(f,specification)-f))
        attention,mlp=stack.enter_context(path_hooks(runner,upstream,last,position,
            upstream_delta=attention_delta,upstream_alpha=1.,middle_delta=middle_delta,mlp_response=offset))
        stack.enter_context(passive)
        output=runner.forward(ids,use_cache=False,last_only=True)
    _,states,normalized=passive.tensors();states=states[0]
    assert len(attention.events)==len(mlp.events)==1
    if writer is not None:assert len(writer.events)==1
    assert not runner.active_hooks
    middle,actual_mlp,residual=states[-1,1],states[-1,2],states[-1,3]
    error=float((middle+actual_mlp-residual).abs().max())
    assert error<1e-3
    return {'states':states,'x':middle,'m':actual_mlp,'h':residual,
        'logits':output.logits[0,-1].float(),'events':len(writer.events) if writer is not None else 0,'error':error}


@torch.inference_mode()
def probability_metrics(logits,own,donor,include_range=False):
    probability=logits.softmax(-1);values,indices=logits.topk(2)
    result={'margin':float(logits[donor]-logits[own]),'own_probability':float(probability[own]),'donor_probability':float(probability[donor]),
        'top_token':int(indices[0]),'top1_probability':float(probability[indices[0]]),'top1_top2_logit_gap':float(values[0]-values[1])}
    if include_range:
        low,high=logits.quantile(torch.tensor([.05,.95],device=logits.device))
        result.update(logit_p05=float(low),logit_p95=float(high),logit_range_p05_p95=float(high-low))
    return result


@torch.inference_mode()
def transport_bases(block,x,delta,estimated_delta,seed=20261103):
    actual=block.post_attention_layernorm(x+delta)-block.post_attention_layernorm(x)
    estimated=block.post_attention_layernorm(x+estimated_delta)-block.post_attention_layernorm(x)
    error=actual-estimated
    _,singular,vh=torch.linalg.svd(error,full_matrices=False)
    generator=torch.Generator(device=error.device).manual_seed(seed)
    random=torch.randn((error.shape[-1],32),generator=generator,device=error.device)
    random=torch.linalg.qr(random,mode='reduced').Q
    return {'error_pcs':vh[:32].T.contiguous(),'random':random,'singular':singular}


def partial_measurement(estimate,actual,basis):
    return estimate+((actual-estimate)@basis)@basis.T


@torch.inference_mode()
def linear_response(block,base,dz):
    da=torch.nn.functional.linear(dz,block.mlp.gate_proj.weight)
    du=torch.nn.functional.linear(dz,block.mlp.up_proj.weight)
    df=silu_derivative(base['a'])*da*base['u']+base['g']*du
    return block.mlp.down_proj(df)


@torch.inference_mode()
def response_reader_z(block,base,h,p,epsilon):
    rms=torch.sqrt(h.square().mean()+epsilon)
    output_gradient=p/rms-h*(h*p).sum()/(len(h)*rms**3)
    values=block.mlp.down_proj.weight.T@output_gradient
    return ((values*base['u']*silu_derivative(base['a']))@block.mlp.gate_proj.weight
            +(values*base['g'])@block.mlp.up_proj.weight)


@torch.inference_mode()
def fit_ood(x):
    mean=x.mean(0);std=x.std(0,unbiased=False)
    std=std.clamp_min(max(float(std.median())*1e-3,1e-6))
    white=(x-mean)/std
    distances=torch.cdist(white,white)/len(mean)**.5
    distances.fill_diagonal_(float('inf'))
    reference=distances.min(-1).values
    return {'mean':mean,'std':std,'white':white,'unit':x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12),
        'reference':reference,'q95':reference.quantile(.95)}


@torch.inference_mode()
def ood_metrics(x,bank):
    white=(x-bank['mean'])/bank['std']
    nearest=(bank['white']-white).square().mean(-1).sqrt().min()
    cosine=(bank['unit']@(x/x.norm().clamp_min(1e-12))).max()
    return {'standardized_radius':float(white.square().mean().sqrt()),'nearest_standardized_distance':float(nearest),
        'nearest_natural_cosine':float(cosine),'above_discovery_loo_q95':bool(nearest>bank['q95'])}
