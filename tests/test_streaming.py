import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from trace_qa.streaming import load_streamed_model


@pytest.mark.parametrize("direct_io",[False,True])
@pytest.mark.parametrize("config_type,model_type",[(Qwen2Config,Qwen2ForCausalLM),(Qwen3Config,Qwen3ForCausalLM)])
def test_streamed_weights_ties_buffers_and_logits_match(tmp_path,config_type,model_type,direct_io):
    torch.set_num_threads(2)
    torch.manual_seed(415)
    config = config_type(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,head_dim=4,tie_word_embeddings=True,
                         eos_token_id=2,pad_token_id=0)
    config._attn_implementation="eager"
    model = model_type(config).eval()
    model.save_pretrained(tmp_path,max_shard_size="10KB")
    loaded = load_streamed_model(tmp_path,"cpu",torch.float32,direct_io=direct_io)
    assert loaded.lm_head.weight is loaded.model.embed_tokens.weight
    assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in model.state_dict().items())
    ids = torch.tensor([[3,7,11,17]])
    with torch.inference_mode():
        assert torch.equal(model(ids).logits,loaded(ids).logits)
    assert loaded.generation_config.eos_token_id==2


@pytest.mark.parametrize("direct_io",[False,True])
@pytest.mark.parametrize("config_type,model_type",[(Qwen2Config,Qwen2ForCausalLM),(Qwen3Config,Qwen3ForCausalLM)])
def test_original_bf16_storage_has_identical_fp32_values_and_computation(tmp_path,config_type,model_type,direct_io):
    torch.set_num_threads(2)
    torch.manual_seed(416)
    config=config_type(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=3,
        num_attention_heads=4,num_key_value_heads=2,head_dim=4,tie_word_embeddings=True,eos_token_id=2,pad_token_id=0)
    config._attn_implementation="eager"
    model=model_type(config).to(torch.bfloat16).eval()
    model.save_pretrained(tmp_path,max_shard_size="10KB")
    full=load_streamed_model(tmp_path,"cpu",torch.float32,direct_io=direct_io)
    compact=load_streamed_model(tmp_path,"cpu",torch.float32,linear_storage_before_layer=2,direct_io=direct_io)
    assert compact.model.layers[0].mlp.up_proj.weight.dtype==torch.bfloat16
    assert compact.model.layers[2].mlp.up_proj.weight.dtype==torch.float32
    assert compact.model.embed_tokens.weight is compact.lm_head.weight
    for name,value in full.state_dict().items():
        assert torch.equal(value,compact.state_dict()[name].float()),name
    ids=torch.tensor([[3,7,11,17]])
    with torch.inference_mode():
        assert torch.equal(full(ids).logits,compact(ids).logits)
        past_a=full(ids[:,:-1],use_cache=True).past_key_values
        past_b=compact(ids[:,:-1],use_cache=True).past_key_values
        assert torch.equal(full(ids[:,-1:],past_key_values=past_a,use_cache=True).logits,
                           compact(ids[:,-1:],past_key_values=past_b,use_cache=True).logits)


@pytest.mark.parametrize("config_type,model_type",[(Qwen2Config,Qwen2ForCausalLM),(Qwen3Config,Qwen3ForCausalLM)])
def test_duplicated_tied_checkpoint_matches_native_hf_loader(tmp_path,config_type,model_type):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.manual_seed(417)
    config=config_type(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=4,tie_word_embeddings=True,eos_token_id=2,pad_token_id=0)
    config._attn_implementation='eager'
    original=model_type(config).to(torch.bfloat16).eval()
    original.save_pretrained(tmp_path)
    save_file({k:v.detach().clone().contiguous() for k,v in original.state_dict().items()},
              tmp_path/'model.safetensors',metadata={'format':'pt'})
    native=AutoModelForCausalLM.from_pretrained(tmp_path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    streamed=load_streamed_model(tmp_path,'cpu',torch.float32,direct_io=True)
    assert native.lm_head.weight is native.model.embed_tokens.weight
    assert streamed.lm_head.weight is streamed.model.embed_tokens.weight
    for name,value in native.state_dict().items():
        assert torch.equal(value,streamed.state_dict()[name]),name
    ids=torch.tensor([[3,7,11,17]])
    with torch.inference_mode():
        assert torch.equal(native(ids).logits,streamed(ids).logits)
