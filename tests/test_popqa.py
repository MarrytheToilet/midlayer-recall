from trace_qa.popqa import compatible, contains_own_answer, natural_pairs


def test_pairs_reject_alias_overlap_even_when_object_ids_differ():
    a = {"subj_id": "1", "prop_id": "p", "obj_id": "x", "normalized_answers": ["new york"],
         "cue_token_id": 17, "prompt_token_ids": [1,2]}
    b = {**a, "subj_id": "2", "obj_id": "y", "normalized_answers": ["nyc", "new york"]}
    assert not compatible(a, b)
    b["normalized_answers"] = ["new jersey"]
    assert compatible(a, b)
    b["all_obj_ids"] = ["x", "y"]
    assert not compatible(a, b)
    b["all_obj_ids"] = ["y"]
    b["prompt_token_ids"] = [1,2,3]
    assert not compatible(a, b)


def test_pairing_is_deterministic_disjoint_and_reports_concentration():
    rows = [{"question_id": str(i), "subj_id": str(i), "prop_id": "p", "obj_id": str(i),
             "normalized_answers": [str(i)], "cue_token_id": 17, "prompt_token_ids": [1,2]}
            for i in range(8)]
    result = natural_pairs(rows)
    assert result == natural_pairs(list(reversed(rows)))
    ids = [p[k] for p in result["all_pairs"] for k in ("left_id", "right_id")]
    assert len(ids) == len(set(ids)) == 8
    assert result["summary"]["max_cue_fraction"] == 1
    assert not result["summary"]["twenty_percent_cap_satisfied"]
    assert contains_own_answer("Where is New York located?", ["new york"])
    assert not contains_own_answer("Where is Yorkshire?", ["york"])
