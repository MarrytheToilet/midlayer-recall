import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.counterfactual import Component, component_hook
from trace_qa.runtime import LocalRunner
from trace_qa.transfer import capture_at, competition, first_divergence


def test_first_divergence_excludes_prefix_pairs_and_keeps_shared_cue():
    assert first_divergence([3,7,11],[3,7,17]) == {"index":2,"common_prefix":[3,7],"left_token":11,"right_token":17}
    assert first_divergence([3,7],[3,7,11]) is None


def test_divergence_odds_match_independent_sequence_score_and_identity_patch():
    class Tokenizer:
        pad_token_id,eos_token_id = 0,2
    torch.set_num_threads(2); torch.manual_seed(73)
    config = Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,eos_token_id=2,pad_token_id=0)
    config._attn_implementation = "eager"
    runner = LocalRunner(Qwen2ForCausalLM(config),Tokenizer())
    prompt,prefix = [3,7],[11,17]
    result = competition(runner,prompt,prefix,29,37)
    independent = runner.teacher_logprobs(prompt,prefix+[29])[-1] - runner.teacher_logprobs(prompt,prefix+[37])[-1]
    assert abs(result["own_minus_other_logodds"] - independent) < 1e-5
    component = Component(0,"mlp")
    original = capture_at(runner,prompt+prefix,len(prompt),component)
    with component_hook(runner,component,len(prompt),lambda before:original-before,.5):
        assert competition(runner,prompt,prefix,29,37) == result


def test_natural_pair_driver_runs_both_scoring_and_incremental_generation_on_cpu():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run_pairs", Path(__file__).resolve().parents[1]/"scripts/run_pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Tokenizer:
        pad_token_id,eos_token_id = 0,2
        def decode(self, ids, **kwargs):
            return " ".join(map(str,ids))
    torch.set_num_threads(2); torch.manual_seed(73)
    config = Qwen2Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,eos_token_id=2,pad_token_id=0)
    config._attn_implementation = "eager"
    runner = LocalRunner(Qwen2ForCausalLM(config),Tokenizer())
    own = {"question_id":"a","prompt_token_ids":[3,7],"cue_token_id":11,
           "answer_token_ids":[11,17],"accepted_answers":["11 17"]}
    other = {"question_id":"b","prompt_token_ids":[5,9],"cue_token_id":11,
             "answer_token_ids":[11,29],"accepted_answers":["11 29"]}
    cued = module.generate_result(runner,own,11)
    result = module.measure_direction(runner,own,other,Component(0,"mlp"),.5,[1729,2718,31415],cued,True)
    assert len(result["random_controls"]) == 3
    assert len(result["patch_events"]) == 1
    assert result["patched_generation"]["answer_token_ids"][0] == 11
    assert result["random_generation"]["answer_token_ids"][0] == 11
    assert abs(result["true_generation_applied_norm"]-result["random_generation_applied_norm"])<1e-5
    assert result["generation_reproduction"]["passed"]
    assert abs(result["specific_shift"] - (result["shift_to_donor"]-result["random_shift"])) < 1e-6


def test_natural_generation_empty_answer_is_incorrect_even_with_empty_normalized_alias():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from trace_qa.runtime import Generation
    spec=importlib.util.spec_from_file_location("run_pairs_empty",Path(__file__).resolve().parents[1]/"scripts/run_pairs.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    runner=SimpleNamespace(generate=lambda *args,**kwargs:Generation([],[],"eos",2,-.1),
                           tokenizer=SimpleNamespace(decode=lambda *args,**kwargs:""))
    result=module.generate_result(runner,{"prompt_token_ids":[3,7],"accepted_answers":["a"]})
    assert result["em"]==0 and result["f1"]==0
