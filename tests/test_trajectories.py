import pytest
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM

from trace_qa.runtime import LocalRunner
from trace_qa.trajectories import capture_cue_trajectory


@pytest.mark.parametrize('config_type,model_type',[(Qwen2Config,Qwen2ForCausalLM),(Qwen3Config,Qwen3ForCausalLM)])
def test_trajectory_captures_actual_patch_and_no_pre_intervention_change(config_type,model_type):
    class Tokenizer:
        eos_token_id,pad_token_id=2,0
    torch.set_num_threads(2)
    torch.manual_seed(1102)
    config=config_type(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=4,
        num_attention_heads=4,num_key_value_heads=2,head_dim=4,eos_token_id=2,pad_token_id=0)
    config._attn_implementation='eager'
    runner=LocalRunner(model_type(config),Tokenizer())
    natural=capture_cue_trajectory(runner,[3,7,11,17],1,3,[19,23])
    donor=capture_cue_trajectory(runner,[5,9,13,17],1,3,[19,23])
    delta=donor['states'][1,0]-natural['states'][1,0]
    changed=capture_cue_trajectory(runner,[3,7,11,17],1,3,[19,23],delta,.5)
    assert torch.equal(natural['embedding'],changed['embedding'])
    assert torch.equal(natural['states'][:1],changed['states'][:1])
    assert torch.allclose(changed['states'][1,0]-natural['states'][1,0],.5*delta,atol=1e-6)
    assert not torch.equal(natural['states'][-1,3],changed['states'][-1,3])
    assert natural['stages'].shape==(9,16)
    assert len(changed['events'])==1 and not runner.active_hooks
