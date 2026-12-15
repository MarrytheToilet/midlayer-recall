"""Evaluate all natural-state/actual-answer-axis combinations without changing marginals."""

import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from trace_qa.axis_controls import derivative_context,jacobian_action
from trace_qa.io import file_sha256,read_jsonl,release_file_cache,write_json
from trace_qa.resources import snapshot,violation


def comparison(matrix,ids,blocks):
    ids=np.asarray(ids,dtype=int)
    own=matrix[ids,ids]
    other=ids[:,None]!=ids[None,:]
    numbers=matrix[np.ix_(ids,ids)]
    global_means=(numbers*other).sum(axis=1)/other.sum(axis=1)
    match=np.array([[blocks[a]==blocks[b] for b in ids] for a in ids]) & other
    legal=match.sum(axis=1)>0
    matched=(numbers[legal]*match[legal]).sum(axis=1)/match[legal].sum(axis=1)
    return {"native":float(own.mean()),"other_axes":float(global_means.mean()),"native_minus_other":float(np.mean(own-global_means)),
            "matched_native":float(own[legal].mean()) if legal.any() else None,
            "matched_other":float(matched.mean()) if legal.any() else None,
            "native_minus_matched":float(np.mean(own[legal]-matched)) if legal.any() else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--inventory-audit",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run=args.run
    manifest=json.loads((run/"manifest.json").read_text())
    assert manifest["status"]=="complete" and json.loads((run/"feedback_audit.json").read_text())["passed"]
    inventory=json.loads(args.inventory_audit.read_text())
    assert inventory["passed"]
    args.output.mkdir(parents=True,exist_ok=False)
    with np.load(run/"weights.npz") as bank:
        w={k:bank[k].astype(float) for k in bank.files}
    assert file_sha256(run/"weights.npz",release_cache=True)==manifest["output_sha256"]["weights.npz"]
    head={int(t):v for t,v in zip(w["token_ids"],w["head"])}
    pairs=read_jsonl(run/"pairs.jsonl")
    rows=read_jsonl(run/"interventions.jsonl")
    target={(r["pair_id"],r["side"]):(r["own_token"],r["other_token"]) for r in rows if r["condition"]=="N"}
    blocks=[(p["contexts"][0]["cue_token_id"],p["relation"]) for p in pairs]
    axes=np.stack([w["gamma"]*(head[target[p["pair_id"],"left"][1]]-head[target[p["pair_id"],"left"][0]]) for p in pairs])
    axes/=np.linalg.norm(axes,axis=1)[:,None]
    matrix=np.empty((len(pairs),2,len(pairs),2))
    max_diagonal_error=0.
    resources=[]
    for i,pair in enumerate(pairs):
        if i%4==0:
            state=snapshot(windows=True)
            assert violation(state,min_gpu_gib=6) is None,state
            resources.append(state)
        path=run/f"states_{i:03d}.npz"
        assert file_sha256(path,release_cache=True)==manifest["output_sha256"][path.name]
        with np.load(path) as bank:
            inputs=bank["middle"][:,0].astype(float)
            gradient=bank["gradient_full"].astype(float)
        release_file_cache(path)
        for j,x in enumerate(inputs):
            context=derivative_context(x,w)
            gate,up=jacobian_action(axes,context,w)
            matrix[i,j,:,0]=np.sum(axes*gate,axis=1)
            matrix[i,j,:,1]=np.sum(axes*up,axis=1)
            own,other=target[pair["pair_id"],("left","right")[j]]
            native_axis=w["gamma"]*(head[other]-head[own])
            expected=gradient[j] @ native_axis/(native_axis @ native_axis)
            max_diagonal_error=max(max_diagonal_error,abs(matrix[i,j,i].sum()-expected))
        if (i+1)%8==0:
            print(f"Completed {i+1}/{len(pairs)} states",flush=True)
    assert max_diagonal_error<1e-3,max_diagonal_error
    full=matrix.sum(axis=-1).mean(axis=1)
    blockmap=defaultdict(list)
    for i,key in enumerate(blocks):
        blockmap[key].append(i)
    ids=np.arange(len(pairs))
    observed=comparison(full,ids,blocks)
    summaries={}
    for grouping,groups in (("pair",[[i] for i in ids]),("subject_component",None)):
        if groups is None:
            mapping=defaultdict(list)
            for i,pair in enumerate(pairs):
                mapping[inventory["pair_to_subject_component"][pair["pair_id"]]].append(i)
            groups=list(mapping.values())
        rng=np.random.default_rng(20261101)
        draws=defaultdict(list)
        for _ in range(2000):
            chosen=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            for key,value in comparison(full,chosen,blocks).items():
                if value is not None:
                    draws[key].append(value)
        summaries[grouping]={key:{"mean":value,"ci95":np.quantile(draws[key],[.025,.975]).tolist(),"valid_draws":len(draws[key])} for key,value in observed.items() if value is not None}
    permutation={}
    for name,group_values in (("global",[ids]),("cue_relation",list(blockmap.values()))):
        rng=np.random.default_rng(20261101)
        values=[]
        for _ in range(2000):
            columns=ids.copy()
            for group in group_values:
                columns[group]=rng.permutation(group)
            values.append(float(full[ids,columns].mean()))
        permutation[name]={"observed_native":observed["native"],"null_mean":float(np.mean(values)),
            "null_ci95":np.quantile(values,[.025,.975]).tolist(),"lower_tail_p_exploratory":(1+sum(v<=observed["native"] for v in values))/2001}
    contrast_keys=[tuple(sorted(target[p["pair_id"],"left"])) for p in pairs]
    block_inventory=[{"cue_token_id":key[0],"relation":key[1],"pairs":len(group),"distinct_contrasts":len({contrast_keys[i] for i in group})} for key,group in blockmap.items()]
    destination=args.output/"state_axis_matrix.npz"
    np.savez(destination,branch_kappa=matrix,unit_axes=axes,pair_ids=np.array([p["pair_id"] for p in pairs]))
    release_file_cache(destination,sync=True)
    plan=Path("configs/mechanism_state_axis_plan_20261101.json")
    write_json(args.output/"state_axis_analysis.json",{"created_utc":datetime.now(timezone.utc).isoformat(),"pairs":len(pairs),"question_states":2*len(pairs),
        "results":summaries,"permutation":permutation,"blocks":block_inventory,
        "audit":{"passed":True,"native_diagonal_max_error":max_diagonal_error},"resources":resources,
        "source_sha256":{str(p):file_sha256(p) for p in (plan,args.inventory_audit,run/"manifest.json",run/"feedback_audit.json",Path(__file__),ROOT/"src/trace_qa/axis_controls.py",destination)}})
    print(json.dumps({"passed":True,"results":summaries,"permutation":permutation},indent=2))


if __name__=="__main__":
    main()
