"""Package numerical review materials and research code without text or checkpoints."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_flip_switch import data

ROOT = Path("outputs/flip_camera_revision")
SPLITS = ["validation", "confirmation"]


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def arrays(result, keys, candidates):
    """Join by question identifier locally. Publish integer row indices only."""
    run = Path(result["run"])
    mid = result["mid_layers"]
    rows = []
    for split in SPLITS:
        trace = {r["question_id"]: r for r in lines(run / f"trace_{split}.jsonl")}
        if candidates:
            ll, probe, em = data(result["model"], split)
            f1 = np.zeros_like(ll)
            length = np.zeros_like(ll, dtype=int)
            first = np.full_like(ll, -np.inf)
            stop = np.full_like(ll, -np.inf)
            original = np.full_like(length, -1)
            rival = np.full(len(ll), -1, dtype=int)
        for i, item in enumerate(lines(run / f"pools_{split}.jsonl")):
            r = trace.get(item["question_id"])
            if r:
                rows.append(
                    [
                        int(split == "confirmation"),
                        i,
                        int(r["group"] == "flip"),
                        -r["final_cw"],
                    ]
                    + [np.mean(np.asarray(r[k])[mid]) for k in keys]
                )
            if not candidates:
                continue
            pool = item["candidates"]
            ids = sorted(
                [
                    j
                    for j, c in enumerate(pool)
                    if c["scorable"] and c["answer_token_ids"]
                ],
                key=lambda j: (j != 0, -pool[j]["ll_mean"]),
            )
            for col, j in enumerate(ids):
                c = pool[j]
                assert c["ll_sum"] == ll[i, col] and c["em"] == em[i, col]
                original[i, col] = j
                length[i, col] = len(c["answer_token_ids"])
                first[i, col] = c["token_logprobs"][0]
                f1[i, col] = c["f1"]
                if c["eos_logprob"] is not None:
                    stop[i, col] = c["eos_logprob"]
                if (
                    r
                    and c["answer_token_ids"][0]
                    == r["winner" if r["group"] == "flip" else "foil"]
                ):
                    rival[i] = col
            assert (rival[i] != -1) == bool(r)
        if candidates:
            yield (
                split,
                dict(
                    ll=ll,
                    probe=probe,
                    em=em,
                    f1=f1,
                    length=length,
                    first=first,
                    stop=stop,
                    rival=rival,
                    original=original,
                ),
            )
    yield "margins", dict(rows=np.asarray(rows))


def build(numerics_only=False):
    report = json.loads(Path("reports/flip_confirm.json").read_text())
    archive = ROOT / ("midlayer-recall-numerics-v1.zip" if numerics_only else "TRACE-QA_replication.zip")
    keys = [f"{view}_{pair}" for view in ("lens", "raw") for pair in ("cf", "cw", "wf")]
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as dest:
        index = []
        for ds, field in (("TriviaQA", "results"), ("PopQA", "popqa")):
            for result in report[field]:
                name = result["model"]
                index.append(
                    dict(
                        model=name,
                        dataset=ds,
                        delta=result["H3"]["margin"],
                        eligible=result["holm"]["H2"] < 0.05,
                        raw_p={k: result[k]["p"] for k in result["holm"]},
                        excess=result["H6"]["excess"],
                        raw_excess=result["raw_lens"]["H6"]["excess"],
                        control=result["H2"]["mean"],
                        flip=result["H3"]["mean"],
                    )
                )
                for part, vals in arrays(result, keys, field == "results"):
                    b = io.BytesIO()
                    np.savez(b, **vals)
                    dest.writestr(f"numeric/{ds}_{name}_{part}.npz", b.getvalue())
        dest.writestr("numeric/index.json", json.dumps(index, indent=2))
        for relative in [
            "design.md",
            "full_foils.csv",
            "full_items.csv",
            "selectors.csv",
            "switch.csv",
            "switch_settings.json",
            "thresholds.csv",
            "shared_fit.csv",
        ]:
            dest.write(ROOT / "robustness" / relative, "checks/" + relative)
        dest.write(ROOT / "paired_overlap.csv", "checks/paired_overlap.csv")
        if numerics_only:
            dest.write("docs/numerics.md", "README.md")
            dest.write("scripts/verify_flip_supplement.py", "verify.py")
            for name in ("audit_flip_choices", "audit_flip_switch"):
                dest.write(f"scripts/{name}.py")
        else:
            add_research_code(dest)
    print("Created", archive, archive.stat().st_size)


def add_research_code(dest):
    paths = [
        Path(f"scripts/{name}.py")
        for name in (
            "prepare_data",
            "prepare_flip_supp_data",
            "run_flip",
            "analyze_flip_confirm",
            "analyze_flip_popqa",
            "run_flip_probe",
            "audit_flip_choices",
            "audit_flip_switch",
            "audit_flip_foils",
            "summarize_flip_overlap",
            "report_flip_audit",
            "flip_tables",
            "collect_flip_prompt_states",
        )
    ]
    paths += [
        Path(f"src/trace_qa/{name}.py")
        for name in ("io", "e1", "protocol", "flip", "__init__")
    ]
    paths += list(Path("configs").glob("flip*protocol_20261203.json"))
    for p in paths:
        content = p.read_text()
        assert "/home/" not in content and "/root/" not in content
        dest.writestr(str(p), content)
    dest.write("scripts/verify_flip_supplement.py", "verify.py")
    dest.write("paper/acl/replication.md", "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerics-only", action="store_true", help="Package scores and the standalone numerical checker")
    build(parser.parse_args().numerics_only)
