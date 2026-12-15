"""Freeze one model's PopQA TOST margin by the frozen rule, right after its PopQA discovery trace.

Refuses if the model already has a margin or if any PopQA validation/confirmation trace exists.
Usage: python scripts/freeze_popqa_margin.py --run outputs/flip_popqa/<model>
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_flip_confirm import analyze  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/flip_popqa_protocol_20261203.json")
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run, name = Path(args.run), Path(args.run).name
    protocol = json.load(open(args.protocol))
    if name in protocol["tost_margin"]:
        raise SystemExit(f"{name} already has a PopQA margin")
    if any((run / f"trace_{s}.jsonl").exists() for s in protocol["confirmatory_splits"]):
        raise SystemExit(f"{name} already has a confirmatory PopQA trace; margin can no longer be frozen")
    r = analyze(run, "discovery", protocol, None)
    margin = round(0.5 * abs(r["control_mid_lens_cf"]), 3)
    protocol["tost_margin"][name] = margin
    protocol["amendments"].append(
        f"{time.strftime('%Y-%m-%d (%H:%M %Z)')}: {name} PopQA margin {margin} by the frozen rule, set automatically by "
        f"scripts/freeze_popqa_margin.py from its discovery trace (control mid c-f {r['control_mid_lens_cf']:.2f}, "
        f"n_control={r['n_control']}, n_flip={r['n_flip']}). Added before any {name} PopQA validation/confirmation trace")
    json.dump(protocol, open(args.protocol, "w"), indent=2, ensure_ascii=False)
    print(name, margin)


if __name__ == "__main__":
    main()
