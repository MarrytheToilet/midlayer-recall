from types import SimpleNamespace

import torch
from transformers import Qwen2Config,Qwen2ForCausalLM

from trace_qa.mediation import cached_path_capture,cached_path_diagnostics,capture_path,path_hooks
from trace_qa.runtime import LocalRunner


def runner():
    class Tokenizer:
        eos_token_id,pad_token_id=2,0
    torch.set_num_threads(2)
    torch.manual_seed(657)
    c=Qwen2Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                  num_attention_heads=4,num_key_value_heads=2,eos_token_id=2,pad_token_id=0)
    c._attn_implementation="eager"
    return LocalRunner(Qwen2ForCausalLM(c),Tokenizer())


def test_actual_cache_capture_and_probability_agree():
    r=runner()
    prompt=[3,7,11]
    full=capture_path(r,prompt+[17],3,0,1)
    with path_hooks(r,0,1,3) as (_,mlp):
        with cached_path_capture(r,1,3) as (middle,residual):
            generated=r.generate(prompt,4,forced_cue=17)
    diagnostic,vectors=cached_path_diagnostics(r,full,mlp,middle,residual,generated,[19,23])
    assert diagnostic["passed"] and diagnostic["generated_logprob_error"]<1e-5
    assert torch.equal(vectors["cached_middle"]+vectors["cached_mlp_output"],vectors["cached_residual"])
    assert not r.active_hooks


def test_large_activation_uses_relative_state_and_absolute_readout_checks():
    r=runner()
    full=capture_path(r,[3,7,11],2,0,1)
    for key in ("mlp_before","mlp_output","middle","residual"):
        full[key]=full[key]*1e6
    full["logits"]=r.model.lm_head(r.model.model.norm(full["residual"])).detach()
    for factor,expected in [(1+3e-6,True),(1.1,False)]:
        mid=SimpleNamespace(before=full["middle"]*factor)
        mlp=SimpleNamespace(before=full["mlp_before"]*factor,after=full["mlp_output"]*factor)
        residual=SimpleNamespace(before=mid.before+mlp.after)
        diagnostic,_=cached_path_diagnostics(r,full,mlp,mid,residual)
        assert diagnostic["mlp_abs_error"]>1e-3
        assert diagnostic["passed"]==expected
