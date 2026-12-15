import copy

from trace_qa.reranking import freeze_selection, rank_variants


def test_beta_zero_preserves_base_singletons_have_zero_suffix_evidence_and_labels_are_unused():
    pool = [{"scorable": True, "suffix_length": 0, "em": 1},
            {"scorable": True, "suffix_length": 2, "em": 0},
            {"scorable": False, "suffix_length": 0, "em": 1}]
    def score(mean, total, suffix, foil_mean, foil_suffix, effect):
        return {"natural": {"ll_mean": mean, "ll_sum_with_stop": total, "suffix_ll_mean": suffix},
                "foil": {"ll_mean": foil_mean, "ll_sum_with_stop": -20, "suffix_ll_mean": foil_suffix},
                "components": {"c": {"true": {"E": effect, "E_tail": 0}, "random": {"E": 0}}}}
    scores = [score(-1, -1.5, None, -10, None, 0), score(-2, -7, -2, -3, -5, 2),
              score(None, None, None, None, None, 0)]
    winners, specs = rank_variants(pool, scores, ["c"], [0, 1])
    assert winners["mean_LL+local_E/c/beta=0"] == winners["mean_LL"] == 0
    assert winners["stop_sum+local_E/c/beta=0"] == winners["stop_sum"] == 0
    assert winners["mean_LL+suffix_PMI/beta=1"] == 1
    assert winners["mean_LL+local_E/c/beta=1"] == 1
    changed = copy.deepcopy(pool)
    for c in changed:
        c["em"] = 1 - c["em"]
    assert rank_variants(changed, scores, ["c"], [0, 1]) == (winners, specs)
    assert 2 not in winners.values()


def test_development_ties_prefer_fewer_changes_then_lower_beta():
    records = [{"selectors": {"a": {"em": 1, "index": 0}, "b": {"em": 1, "index": 1},
                               "c": {"em": 1, "index": 0}}}]
    specs = {"a": {"family": "f", "beta": 1}, "b": {"family": "f", "beta": 0},
             "c": {"family": "f", "beta": 0}}
    assert freeze_selection(records, specs)["f"]["method"] == "c"
