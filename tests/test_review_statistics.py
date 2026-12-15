import numpy as np
from trace_qa.review_statistics import ComponentStatistics,holm


def test_duplicate_observations_do_not_create_new_components_or_precision():
    pairs=[{'left':{'subj_id':a},'right':{'subj_id':b}} for a,b in [('a','b'),('b','c'),('d','e')]]
    values=np.array([1.,2.,3.,4.,-2.,-1.])
    original=ComponentStatistics(pairs);duplicate=ComponentStatistics(pairs+pairs)
    a=original.summarize(values);b=duplicate.summarize(np.r_[values,values])
    assert a['components']==b['components']==2
    np.testing.assert_allclose(a['ci95'],b['ci95'],atol=1e-12)
    assert abs(a['cluster_se']-b['cluster_se'])<1e-12


def test_holm_fixed_family():
    np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
