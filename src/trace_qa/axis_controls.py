"""Offline Jacobian actions and exact trace of an RMS-normalized gated MLP."""

import numpy as np


def mlp(values, weights):
    x=np.asarray(values,dtype=float)
    scale=np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+weights["post_epsilon"])
    z=x*weights["post_norm"]/scale
    a=z @ weights["gate"].T
    gate=a/(1+np.exp(-a))
    up=z @ weights["up"].T
    return (gate*up) @ weights["down"].T


def derivative_context(x, weights):
    x=np.asarray(x,dtype=float)
    rms=np.sqrt(np.mean(x*x)+weights["post_epsilon"])
    z=weights["post_norm"]*x/rms
    a=weights["gate"] @ z
    sigmoid=1/(1+np.exp(-a))
    return {"x":x,"rms":rms,"gate":a*sigmoid,"up":weights["up"] @ z,
            "slope":sigmoid*(1+a*(1-sigmoid))}


def jacobian_action(directions, context, weights):
    q=np.asarray(directions,dtype=float)
    x,r=context["x"],context["rms"]
    dz=weights["post_norm"]*(q/r-(q @ x)[:,None]*x/(len(x)*r**3))
    gate=((dz @ weights["gate"].T)*context["slope"]*context["up"]) @ weights["down"].T
    up=((dz @ weights["up"].T)*context["gate"]) @ weights["down"].T
    return gate,up


def trace_coefficients(weights):
    return {name:np.einsum("ik,ki,i->k",weights["down"],weights[name],weights["post_norm"])
            for name in ("gate","up")}


def exact_trace(context, weights, coefficients):
    x,r=context["x"],context["rms"]
    wx=weights["post_norm"]*x
    radial_gate=weights["down"] @ ((weights["gate"] @ wx)*context["slope"]*context["up"])
    radial_up=weights["down"] @ ((weights["up"] @ wx)*context["gate"])
    return {"gate":float(coefficients["gate"] @ (context["slope"]*context["up"])/r-x @ radial_gate/(len(x)*r**3)),
            "up":float(coefficients["up"] @ context["gate"]/r-x @ radial_up/(len(x)*r**3))}
