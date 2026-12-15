import numpy as np
import torch

from trace_qa.axis_controls import derivative_context,exact_trace,jacobian_action,mlp,trace_coefficients


def test_gated_rms_actions_and_trace_match_autograd():
    rng=np.random.default_rng(17)
    h,k=5,7
    w={"gate":rng.normal(size=(k,h)),"up":rng.normal(size=(k,h)),"down":rng.normal(size=(h,k)),
       "post_norm":rng.uniform(.7,1.3,size=h),"post_epsilon":1e-5}
    x=rng.normal(size=h)
    wt={key:torch.tensor(value,dtype=torch.float64) for key,value in w.items()}
    def forward(t):
        z=t*wt["post_norm"]/torch.sqrt(torch.mean(t*t)+wt["post_epsilon"])
        return wt["down"] @ (torch.nn.functional.silu(wt["gate"] @ z)*(wt["up"] @ z))
    actual=torch.autograd.functional.jacobian(forward,torch.tensor(x,dtype=torch.float64)).numpy()
    c=derivative_context(x,w)
    gate,up=jacobian_action(np.eye(h),c,w)
    assert np.allclose((gate+up).T,actual,atol=1e-10)
    trace=exact_trace(c,w,trace_coefficients(w))
    assert np.allclose(sum(trace.values()),np.trace(actual),atol=1e-10)
    assert np.allclose(mlp(x,w),forward(torch.tensor(x)).numpy(),atol=1e-10)
