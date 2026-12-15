import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM

from trace_qa.heads import capture_head_path,per_head_updates,source_updates
from trace_qa.mediation import capture_path
from trace_qa.runtime import LocalRunner


@pytest.mark.parametrize("config_type,model_type",[(Qwen2Config,Qwen2ForCausalLM),(Qwen3Config,Qwen3ForCausalLM)])
def test_query_heads_gqa_sources_and_actual_head_swap(config_type,model_type):
    class Tokenizer:
        eos_token_id,pad_token_id=2,0
    torch.set_num_threads(2)
    torch.manual_seed(527)
    config=config_type(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=3,
                       num_attention_heads=4,num_key_value_heads=2,head_dim=4,eos_token_id=2,pad_token_id=0)
    config._attn_implementation="eager"
    runner=LocalRunner(model_type(config),Tokenizer())
    ids=[3,7,11,17]
    n,own=capture_head_path(runner,ids,3,0,2)
    d,donor=capture_head_path(runner,[5,9,13,17],3,0,2)
    weight=runner.model.model.layers[0].self_attn.o_proj.weight
    updates=per_head_updates(weight,own,donor)
    assert torch.allclose(updates.sum(dim=0),d['attention_before']-n['attention_before'],atol=1e-6)
    masks=torch.tensor([[0,1,0,0],[0,0,1,0],[1,0,0,0],[0,0,0,1]],dtype=torch.bool)
    parts=source_updates(weight,own,donor,[1,3],masks,masks)
    assert torch.allclose(parts['selected2'],updates[[1,3]].sum(dim=0),atol=1e-6)
    hooked=capture_path(runner,ids,3,0,2,upstream_delta=parts['selected2'],upstream_alpha=.5)
    def swap(module,args):
        tensor=args[0].clone()
        for head in [1,3]:
            start=head*4
            tensor[0,3,start:start+4]+=.5*(donor['head_input'][head]-own['head_input'][head])
        return (tensor,)
    handle=runner.model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(swap)
    try:
        actual=capture_path(runner,ids,3,0,2)
    finally:
        handle.remove()
    assert torch.allclose(hooked['logits'],actual['logits'],atol=1e-6)
    assert not runner.active_hooks and not runner.model.model.layers[0].self_attn.v_proj._forward_hooks
