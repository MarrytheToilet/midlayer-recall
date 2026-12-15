import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from trace_qa.review_probes import activations,finite,jacobian_contrast,channel_geometry,split_batch,cross_axis_kappa


def test_exact_reader_channel_and_finite_reconstruction():
    torch.manual_seed(43)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=40,hidden_size=12,intermediate_size=19,num_hidden_layers=2,num_attention_heads=3,num_key_value_heads=1)).double().eval()
    block=model.model.layers[-1];x=torch.randn(3,12,dtype=torch.double);p=torch.randn_like(x);delta=torch.randn_like(x)*.07
    base=activations(block,x);result=finite(block,x,delta,p,1e-6,base)
    torch.testing.assert_close(result['vectors']['gate']+result['vectors']['up']+result['vectors']['interaction'],result['vectors']['full'],atol=1e-12,rtol=1e-12)
    parallel,orthogonal=split_batch(delta,p);torch.testing.assert_close((orthogonal*p).sum(-1),torch.zeros(3,dtype=torch.double),atol=1e-12,rtol=0)
    info=channel_geometry(block,x,p,base);expected=[];traces=[];Js=[]
    for i in range(len(x)):
        J=torch.autograd.functional.jacobian(lambda v:block.mlp(block.post_attention_layernorm(v)),x[i])
        expected.append(p[i]@J@p[i]/(p[i]@p[i]));traces.append(torch.trace(J));Js.append(J)
    torch.testing.assert_close(info['target_terms'].sum(-1),torch.stack(expected),atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(info['trace'].sum(-1),torch.stack(traces),atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(info['mean_jacobian'],torch.stack(Js).mean(0),atol=1e-10,rtol=1e-10)
    local=jacobian_contrast(block,x,p,base);torch.testing.assert_close(local['kappa'],torch.stack(expected),atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(cross_axis_kappa(block,x,p,base).diag(),torch.stack(expected),atol=1e-10,rtol=1e-10)
