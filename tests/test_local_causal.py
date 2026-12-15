import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from trace_qa.runtime import LocalRunner
from trace_qa.local_causal import capture,writer_transform,partial_measurement,fit_ood,ood_metrics


def tiny_runner():
    torch.manual_seed(17)
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=40,hidden_size=12,intermediate_size=19,num_hidden_layers=3,num_attention_heads=3,num_key_value_heads=1)).double().eval()
    return LocalRunner(model,None)


def test_online_permutation_matches_actual_writer_columns_and_cleans_hooks():
    runner=tiny_runner();block=runner.model.model.layers[-1];permutation=torch.randperm(19)
    spec={'kind':'permutation','inverse':permutation.argsort()}
    result=capture(runner,[2,3,4],0,specification=spec)
    original=block.mlp.down_proj.weight.detach().clone()
    try:
        with torch.no_grad():block.mlp.down_proj.weight.copy_(original[:,permutation])
        explicit=capture(runner,[2,3,4],0)
    finally:
        with torch.no_grad():block.mlp.down_proj.weight.copy_(original)
    torch.testing.assert_close(result['logits'],explicit['logits'],atol=1e-10,rtol=1e-10)
    assert result['events']==1 and not runner.active_hooks


def test_natural_output_matched_offset_keeps_native_finite_response():
    runner=tiny_runner();ids=[2,3,4];base=capture(runner,ids,0);perm=torch.randperm(19);spec={'kind':'permutation','inverse':perm.argsort()}
    altered=capture(runner,ids,0,specification=spec);offset=altered['m']-base['m'];matched=capture(runner,ids,0,offset=offset)
    torch.testing.assert_close(altered['logits'],matched['logits'],atol=1e-10,rtol=1e-10)
    delta=torch.randn(12,dtype=torch.double)*.03
    natural_shift=capture(runner,ids,0,middle_delta=delta)
    matched_shift=capture(runner,ids,0,middle_delta=delta,offset=offset)
    torch.testing.assert_close(natural_shift['m']-base['m'],matched_shift['m']-matched['m'],atol=1e-10,rtol=1e-10)


def test_partial_measurement_recovers_only_observed_coordinates():
    torch.manual_seed(7);basis=torch.linalg.qr(torch.randn(10,3,dtype=torch.double)).Q
    actual=torch.randn(10,dtype=torch.double);estimated=torch.randn_like(actual)
    hybrid=partial_measurement(estimated,actual,basis)
    torch.testing.assert_close(hybrid@basis,actual@basis,atol=1e-12,rtol=1e-12)
    orth=torch.eye(10,dtype=torch.double)-basis@basis.T
    torch.testing.assert_close(hybrid@orth,estimated@orth,atol=1e-12,rtol=1e-12)
    bank=fit_ood(torch.randn(8,10,dtype=torch.double));assert ood_metrics(torch.zeros(10,dtype=torch.double),bank)['nearest_standardized_distance']>=0
