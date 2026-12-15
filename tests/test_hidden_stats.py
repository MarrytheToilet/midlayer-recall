import numpy as np
import pytest

from trace_qa.hidden_stats import curve_stats, normalized_state


def test_curve_bootstrap_preserves_question_weighting_with_unequal_cluster_sizes():
    result = curve_stats([[1,0],[3,2],[5,4]],['a','a','b'])
    assert result['mean'] == [3,2]
    assert result['ci95_low'] == [2,1] and result['ci95_high'] == [5,4]
    assert curve_stats([],[])['count'] == 0


def test_shared_rms_readout_keeps_pairwise_sign_without_bias():
    vector = np.array([2.,-1.]);gamma=np.array([3.,.5]);weight=np.array([1.,-2.])
    score = normalized_state(vector,gamma,1e-6)@weight
    assert np.sign(score)==np.sign(vector@(gamma*weight))
    assert score == pytest.approx((vector@(gamma*weight))/np.sqrt(np.mean(vector**2)+1e-6))
