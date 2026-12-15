"""Exact finite gated responses and effective reader--writer diagnostics."""
import torch
from trace_qa.branch_predictions import silu_derivative


@torch.inference_mode()
def activations(block,x):
    z=block.post_attention_layernorm(x);a=block.mlp.gate_proj(z)
    g=block.mlp.act_fn(a);u=block.mlp.up_proj(z)
    return {'z':z,'a':a,'g':g,'u':u,'f':g*u,'m':block.mlp.down_proj(g*u)}


def readout(h,p,epsilon):
    return (h*p).sum(dim=-1)/torch.sqrt(h.square().mean(dim=-1)+epsilon)


@torch.inference_mode()
def split_batch(delta,p):
    axis=p*(delta*p).sum(dim=-1,keepdim=True)/p.square().sum(dim=-1,keepdim=True).clamp_min(1e-20)
    return axis,delta-axis


@torch.inference_mode()
def finite(block,x,delta,p,epsilon,baseline=None):
    base=activations(block,x) if baseline is None else baseline;changed=activations(block,x+delta)
    h=x+base['m'];h1=x+delta+changed['m'];den=torch.sqrt(h1.square().mean(-1)+epsilon)
    dg=changed['g']-base['g'];du=changed['u']-base['u']
    pieces={'gate':dg*base['u'],'up':base['g']*du,'interaction':dg*du,'full':changed['f']-base['f']}
    result={'direct':(delta*p).sum(-1)/den,'induced':((changed['m']-base['m'])*p).sum(-1)/den,
        'total':readout(h1,p,epsilon)-readout(h,p,epsilon),'norm':delta.norm(dim=-1)}
    result['rms']=result['total']-result['direct']-result['induced']
    result['opposed']=(result['direct']*result['induced']<0).float()
    responses={k:torch.nn.functional.linear(v,block.mlp.down_proj.weight) for k,v in pieces.items()}
    for key,response in responses.items():result[key]=readout(h+response,p,epsilon)-readout(h,p,epsilon)
    result['vectors']=responses;result['changed']=changed
    return result


@torch.inference_mode()
def jacobian_contrast(block,x,p,base=None):
    base=activations(block,x) if base is None else base
    value=torch.nn.functional.linear(p,block.mlp.down_proj.weight.T)
    r=torch.sqrt(x.square().mean(-1,keepdim=True)+block.post_attention_layernorm.variance_epsilon)
    gamma=block.post_attention_layernorm.weight
    rows={}
    for key,factor,weight in [('gate',base['u']*silu_derivative(base['a']),block.mlp.gate_proj.weight),('up',base['g'],block.mlp.up_proj.weight)]:
        raw=torch.nn.functional.linear(value*factor,weight.T)*gamma
        grad=raw/r-x*(raw*x).sum(-1,keepdim=True)/(x.shape[-1]*r**3)
        rows[key+'_gradient']=grad;rows[key+'_kappa']=(grad*p).sum(-1)/p.square().sum(-1)
    rows['gradient']=rows['gate_gradient']+rows['up_gradient'];rows['kappa']=rows['gate_kappa']+rows['up_kappa']
    return rows


@torch.inference_mode()
def cross_axis_kappa(block,x,axes,base=None):
    base=activations(block,x) if base is None else base
    gamma=block.post_attention_layernorm.weight;H=x.shape[-1]
    r=torch.sqrt(x.square().mean(-1,keepdim=True)+block.post_attention_layernorm.variance_epsilon)
    value=axes@block.mlp.down_proj.weight
    gate=torch.nn.functional.linear(axes*gamma,block.mlp.gate_proj.weight)
    up=torch.nn.functional.linear(axes*gamma,block.mlp.up_proj.weight)
    cg=base['u']*silu_derivative(base['a']);cu=base['g']
    numerator=(cg/r)@(value*gate).T+(cu/r)@(value*up).T
    numerator-=(x@axes.T)/(H*r**2)*((cg*base['a']+cu*base['u'])@value.T)
    return numerator/axes.square().sum(-1)[None,:]


@torch.inference_mode()
def channel_geometry(block,x,p,base=None,permutations=None):
    """Exact trace contributions; mean-Jacobian symmetry; target Rayleigh terms."""
    base=activations(block,x) if base is None else base
    wg,wu,wd=block.mlp.gate_proj.weight,block.mlp.up_proj.weight,block.mlp.down_proj.weight
    gamma=block.post_attention_layernorm.weight;H=x.shape[-1]
    r=torch.sqrt(x.square().mean(-1,keepdim=True)+block.post_attention_layernorm.variance_epsilon)
    cg=base['u']*silu_derivative(base['a']);cu=base['g']
    xv=torch.nn.functional.linear(x,wd.T)
    gdot=(wg*gamma*wd.T).sum(-1);udot=(wu*gamma*wd.T).sum(-1)
    trace_gate=cg*(gdot/r-base['a']*xv/(H*r**2))
    trace_up=cu*(udot/r-base['u']*xv/(H*r**2))
    trace=trace_gate+trace_up
    q=(cg*base['a']+cu*base['u'])/(H*r**2)
    mean_reader=(cg/r).mean(0)[:,None]*(wg*gamma)+(cu/r).mean(0)[:,None]*(wu*gamma)-q.T@x/len(x)
    J=wd@mean_reader;S=(J+J.T)/2
    eigenvalues=torch.linalg.eigvalsh(S)
    vdotp=torch.nn.functional.linear(p,wd.T)
    normp=p.square().sum(-1,keepdim=True)
    gread=torch.nn.functional.linear(p*gamma,wg)/r-base['a']*(x*p).sum(-1,keepdim=True)/(H*r**2)
    uread=torch.nn.functional.linear(p*gamma,wu)/r-base['u']*(x*p).sum(-1,keepdim=True)/(H*r**2)
    reader_p=cg*gread+cu*uread
    target_terms=vdotp*reader_p/normp
    result={'trace':trace,'trace_gate':trace_gate,'trace_up':trace_up,'mean_reader':mean_reader,'mean_trace':trace.mean(0),'target_terms':target_terms,
        'symmetry':(J*J.T).sum()/J.square().sum(),'negative_symmetric_energy':eigenvalues[eigenvalues<0].square().sum()/eigenvalues.square().sum(),
        'eigenvalues':eigenvalues,'mean_jacobian':J,'weight_pairing_up':(wu*wd.T).sum(-1),'weight_pairing_gate':(wg*wd.T).sum(-1)}
    if permutations is not None:
        result['permuted_kappa']=torch.stack([(vdotp[:,perm]*reader_p).sum(-1)/normp[:,0] for perm in permutations],dim=-1)
    return result
