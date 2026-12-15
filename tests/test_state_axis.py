import importlib.util
from pathlib import Path

import numpy as np

spec=importlib.util.spec_from_file_location('state_axis',Path(__file__).resolve().parents[1]/'scripts/analyze_state_axis.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_state_axis_comparison_cancels_marginals_and_detects_pair_interaction():
    additive=np.array([1.,2.,4.])[:,None]+np.array([.2,-.4,.7])[None,:]
    blocks=[(1,'relation')]*3
    neutral=module.comparison(additive,[0,1,2],blocks)
    assert abs(neutral['native_minus_other'])<1e-12
    assert abs(neutral['native_minus_matched'])<1e-12
    interacting=module.comparison(additive-np.eye(3),[0,1,2],blocks)
    assert np.isclose(interacting['native_minus_other'],-1)
    assert np.isclose(interacting['native_minus_matched'],-1)
