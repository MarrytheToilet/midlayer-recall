import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM

from trace_qa.feedback import contrast_gradient,split_update
from trace_qa.mediation import capture_path,path_hooks
from trace_qa.runtime import LocalRunner


def tiny_model():
    torch.set_num_threads(2)
    torch.manual_seed(587)
    c=Qwen2Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=3,
                  num_attention_heads=4,num_key_value_heads=2,eos_token_id=2,pad_token_id=0)
    c._attn_implementation="eager"
    return Qwen2ForCausalLM(c)


def test_split_is_orthogonal_and_reconstructs():
    x,p=torch.randn(19),torch.randn(19)
    parallel,orthogonal=split_update(x,p)
    assert torch.allclose(parallel+orthogonal,x,atol=1e-6)
    assert abs(orthogonal @ p)<1e-5
    with pytest.raises(ValueError):
        split_update(x,torch.zeros_like(p))


def test_contrast_gradient_matches_autograd():
    block=tiny_model().model.layers[-1]
    x=torch.randn(16,requires_grad=True)
    p=torch.randn(16)
    actual=torch.autograd.grad(block.mlp(block.post_attention_layernorm(x)) @ p,x)[0]
    predicted=contrast_gradient(block,x.detach(),p)
    assert torch.allclose(actual,predicted["full"],atol=1e-6)


def test_middle_injection_changes_bypass_and_mlp_and_cache_once():
    class Tokenizer:
        pad_token_id,eos_token_id=0,2
    runner=LocalRunner(tiny_model(),Tokenizer())
    ids=[3,7,11,17]
    n=capture_path(runner,ids,3,0,2)
    delta=torch.linspace(-.3,.3,16)
    a=capture_path(runner,ids,3,0,2,middle_delta=delta)
    assert torch.allclose(a["middle"],n["middle"]+delta,atol=1e-6)
    restored=capture_path(runner,ids,3,0,2,middle_delta=delta,mlp_restore=n["mlp_output"])
    assert torch.allclose(restored["residual"],n["residual"]+delta,atol=1e-6)
    with path_hooks(runner,0,2,3,middle_delta=delta) as (_,mlp):
        prefix=runner.forward(ids[:-1])
        output=runner.forward(ids[-1:],past=prefix.past_key_values)
        assert torch.allclose(output.logits[0,-1],a["logits"],atol=1e-6)
        runner.forward([19],past=output.past_key_values)
        assert len(mlp.branch_hooks["middle"].events)==1
    assert not runner.active_hooks
