from trace_qa.check_stats import question_auc


def test_question_auc_counts_ties_and_requires_both_classes():
    assert question_auc([0,0,1],[1,0,0])==.25
    assert question_auc([1,0,0],[1,0,0])==1
    assert question_auc([0,1],[1,0])==0
    assert question_auc([1,2],[1,1]) is None
    assert question_auc([0,0.0000001],[1,0])==.5
