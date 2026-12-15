import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.branch_predictions import linearized_response, silu_derivative


def test_silu_derivative_agrees_with_autograd():
    x = torch.linspace(-8, 8, 51, dtype=torch.float64, requires_grad=True)
    actual = torch.autograd.grad(torch.nn.functional.silu(x).sum(), x)[0]
    assert torch.allclose(silu_derivative(x), actual, atol=1e-12)


def test_local_response_is_first_order_and_uses_only_upstream_states():
    torch.set_num_threads(2)
    torch.manual_seed(98)
    config = Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2)
    block = Qwen2ForCausalLM(config).double().model.layers[-1]
    base, direction = torch.randn(16,dtype=torch.float64), torch.randn(16,dtype=torch.float64)
    for scale in [.01,.001]:
        target = base+scale*direction
        prediction = linearized_response(block,base,target)
        true = block.mlp(block.post_attention_layernorm(target))-block.mlp(block.post_attention_layernorm(base))
        error = (true-prediction['linear_mlp_response']).norm()
        if scale==.01:
            previous = error
        else:
            assert error < previous/50
    zero = linearized_response(block,base,base)
    assert torch.count_nonzero(zero['linear_mlp_response'])==0
    assert torch.count_nonzero(zero['gate_product_mlp_response'])==0
