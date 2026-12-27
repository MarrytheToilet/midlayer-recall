"""Check the published scores on CPU or run the frozen experiments from checkpoints."""

import argparse
import csv
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
TRIVIA = "configs/flip_protocol_20261203.json"
POP = "configs/flip_popqa_protocol_20261203.json"
SUPP = "configs/flip_supp_protocol_20261203.json"
MODELS = [
    Path(p).name for p in json.loads((ROOT / TRIVIA).read_text())["models"].values()
]
REVISION = "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f"
ARCHIVE = "midlayer-recall-numerics-v1.zip"
DIGEST = "3fec8b944034acf93215748088ed6d37919aff940ce1818d57e71628055d913d"
PEAK_ARCHIVE = "popqa-peaks-v1.zip"
PEAK_DIGEST = "23d1a20911830ac55fca0fd00c15c1527a8954558a03ecd04fbf65f2c2e23936"
AUDIT = Path("outputs/flip_camera_revision/robustness")
STAGES = ("prepare", "d0", "infer", "foils", "analyze")


def fetch_scores(archive):
    """Resolve and verify the published scores without contacting a release server."""
    if archive is None:
        archive = ROOT / "scores" / ARCHIVE
        if not archive.is_file():
            # Older checkouts cached a copy under outputs/.
            archive = ROOT / "outputs" / ARCHIVE
            if not archive.is_file():
                raise FileNotFoundError(
                    f"Missing scores/{ARCHIVE}. Extract the complete repository ZIP "
                    "or pass --archive with a copy of the numerics-v1 ZIP."
                )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            f"Unexpected numerics-v1 SHA-256 for {archive}. "
            "Restore the original ZIP or supply it with --archive."
        )
    return archive


def run(script, *args, cwd=ROOT, stdout=None, dry=False):
    cmd = [sys.executable, str(ROOT / "scripts" / f"{script}.py"), *map(str, args)]
    print("+", shlex.join(cmd), f"> {stdout}" if stdout else "", flush=True)
    if dry:
        return
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("src", "scripts", ".")),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    # Several checks use assertions, including those in the release verifier.
    env.pop("PYTHONOPTIMIZE", None)
    if stdout:
        with stdout.open("w", encoding="utf-8") as stream:
            subprocess.run(cmd, cwd=cwd, env=env, check=True, stdout=stream)
    else:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)


def render_scores(archive, out, *, verify):
    out = out.resolve()
    with tempfile.TemporaryDirectory() as work, ZipFile(archive) as z:
        for member in z.namelist():
            if member.startswith(("numeric/", "checks/")):
                z.extract(member, work)
        if verify:
            run("verify_flip_supplement", cwd=work)
        run("plot_readme", work, "--output", out)
    print("Rebuilt charts and selectors.csv in", out)


def compare_tables(expected, actual):
    """Compare numeric fields with a tolerance for library-dependent rounding."""

    def equal(a, b):
        if a == b:
            return True
        try:
            return math.isclose(float(a), float(b), abs_tol=1e-5, rel_tol=1e-9)
        except ValueError:
            return False

    with expected.open(newline="") as a, actual.open(newline="") as b:
        for line, (ref, row) in enumerate(zip_longest(csv.reader(a), csv.reader(b)), 1):
            if (
                not ref
                or not row
                or len(ref) != len(row)
                or not all(map(equal, ref, row))
            ):
                raise ValueError(
                    f"{actual.name} differs from the release on line {line}"
                )


def check_peaks(archive, out):
    """Recompute the main eight-rival contrasts and strength figure from counts."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PEAK_DIGEST:
        raise ValueError(
            f"Unexpected SHA-256 for {archive}. Restore scores/{PEAK_ARCHIVE}."
        )
    with tempfile.TemporaryDirectory() as work, ZipFile(archive) as z:
        root = Path(work)
        reference = root / "expected"
        z.extract("counts.csv", root)
        tables = [
            Path(z.extract(name, reference))
            for name in ("comparisons.csv", "strength.csv")
        ]
        run("popqa_peak_counts", root)
        for table in tables:
            compare_tables(table, root / table.name)
        out.mkdir(parents=True, exist_ok=True)
        for table in tables:
            shutil.copyfile(root / table.name, out / table.name)
    print("Verified PopQA peak comparisons and rival strength in", out)


def run_peak_models(models_dir, out, dry):
    models_dir = models_dir.expanduser().resolve()
    models = json.loads((ROOT / "configs/popqa_decoys_20261227.json").read_text())[
        "models"
    ]
    if not dry and out.exists() and any(out.iterdir()):
        raise ValueError(
            f"Choose an empty --out directory for new model runs. Found {out}."
        )
    for model in models:
        run("check_decoy_d0", models_dir / model, out / model, dry=dry)
        for stage in ("generate", "reference", "chat"):
            run("run_popqa_decoys", stage, models_dir / model, "--out", out, dry=dry)
    run("analyze_popqa_decoys", out, dry=dry)
    for model in models:
        run("fit_popqa_decoy_probe", models_dir / model, "--out", out, dry=dry)
    run("analyze_popqa_followup", out, dry=dry)


def full(args):
    models = args.models_dir.expanduser().resolve()
    stages = STAGES if args.stage == "all" else [args.stage]
    dry = args.dry_run
    dola = args.dola_impl.expanduser().resolve()
    if "infer" in stages and not dry and not dola.is_file():
        raise ValueError(
            f"Missing DoLa implementation at {dola}. See docs/reproduction.md."
        )

    def call(*cmd, **kwargs):
        run(*cmd, dry=dry, **kwargs)

    if "prepare" in stages:
        if not dry:
            for path in (
                "data/triviaqa/manifest.json",
                "data/popqa/frozen_v2",
                "data/flip_supp",
            ):
                if (ROOT / path).exists():
                    raise ValueError(
                        f"Found {path}. Keep frozen inputs and resume with --stage d0."
                    )
        call(
            "prepare_data",
            "--download",
            "--revision",
            REVISION,
            "--model",
            models / "Qwen2.5-7B-Instruct",
        )
        call("prepare_popqa_pairs", "--model", models / "Qwen2.5-0.5B-Instruct")
        call("prepare_flip_supp_data")

    if "d0" in stages:
        checkpoint = models / "Qwen2.5-0.5B-Instruct"
        call(
            "check_environment",
            "--model",
            checkpoint,
            "--data",
            "data/triviaqa/d0.jsonl",
        )
        call(
            "run_d0",
            "--model",
            checkpoint,
            "--data-manifest",
            "data/triviaqa/manifest.json",
            "--device",
            args.d0_device,
            "--check-batch",
            "--output",
            "outputs/reproduction/d0",
        )

    trivia = [Path("outputs/flip") / m for m in MODELS]
    popqa = [Path("outputs/flip_popqa") / m for m in MODELS]
    probes = [Path("outputs/flip_supp") / m for m in MODELS]
    if "infer" in stages:
        for name, tr, pop, probe in zip(MODELS, trivia, popqa, probes):
            if args.model and args.model != name:
                continue
            model = models / name
            for protocol, out in ((TRIVIA, tr), (POP, pop)):
                call(
                    "run_flip",
                    "--protocol",
                    protocol,
                    "--model",
                    model,
                    "--output",
                    out,
                    "--splits",
                    "discovery,validation,confirmation",
                )
            call(
                "run_flip",
                "--protocol",
                SUPP,
                "--model",
                model,
                "--output",
                probe,
                "--stages",
                "pools",
                "--pool-splits",
                "probe_train",
            )
            call("run_flip_probe", "--model", model, "--train", probe, "--test", tr)
            call(
                "extract_flip_states",
                "--model",
                model,
                "--train",
                probe,
                "--test",
                tr,
                "--out",
                probe,
            )
            call(
                "run_flip_dola",
                "--model",
                model,
                "--test",
                tr,
                "--output",
                probe,
                "--dola-impl",
                dola,
            )

    if "foils" in stages:
        checkpoint = models / "Qwen3-4B"
        for group in ("discovery", "flip", "control"):
            call(
                "collect_flip_prompt_states",
                "--model",
                checkpoint,
                "--target",
                AUDIT,
                "--section",
                group,
            )
        call("audit_flip_foils", "--model", checkpoint, "--stage", "full")

    if "analyze" in stages:
        out = Path("outputs/reproduction")
        if not dry:
            (ROOT / out).mkdir(exist_ok=True, parents=True)
            (ROOT / AUDIT).mkdir(exist_ok=True, parents=True)
            if not (ROOT / AUDIT / "full_items.csv").is_file():
                raise ValueError(
                    "Missing foil scores. Run --stage foils before --stage analyze."
                )
        call(
            "analyze_flip_popqa",
            "--protocol",
            POP,
            "--runs",
            *popqa,
            "--output",
            out / "popqa.json",
        )
        call(
            "report_flip",
            "--protocol",
            TRIVIA,
            "--runs",
            *trivia,
            "--popqa-runs",
            *popqa,
            "--supp-runs",
            *probes,
            "--popqa-report",
            out / "popqa.json",
            "--paper",
            out,
            "--report",
            "reports/flip_confirm.json",
        )
        call(
            "analyze_flip_sensitivity",
            "--parent",
            TRIVIA,
            "--runs",
            *trivia,
            "--popqa",
            POP,
            "--popqa-runs",
            *popqa,
            "--bands",
            "0.30:0.60,0.35:0.65,0.45:0.75,0.50:0.80",
            "--report",
            out / "sensitivity.json",
        )
        call(
            "summarize_flip_overlap", stdout=ROOT / AUDIT.parent / "paired_overlap.csv"
        )
        call("audit_flip_choices")
        call("audit_flip_switch", "tune")
        call("audit_flip_switch", "evaluate")
        call("report_flip_audit", "--out", out / "tables")
        if not dry:
            shutil.copyfile(ROOT / "docs/robustness.md", ROOT / AUDIT / "design.md")
        call("build_flip_supplement", "--numerics-only")
        if not dry:
            # New runs may have different scores. Only quick checks published totals.
            render_scores(ROOT / AUDIT.parent / ARCHIVE, ROOT / out, verify=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fast = commands.add_parser(
        "quick", help="Verify the bundled scores offline and redraw two SVGs"
    )
    fast.add_argument(
        "--archive", type=Path, help=f"Use another copy of scores/{ARCHIVE}"
    )
    fast.add_argument("--out", type=Path, default=ROOT / "outputs/quick")
    peak = commands.add_parser(
        "peaks", help="Verify the main PopQA peak results or repeat the model runs"
    )
    inputs = peak.add_mutually_exclusive_group()
    inputs.add_argument(
        "--archive", type=Path, help=f"Use another copy of scores/{PEAK_ARCHIVE}"
    )
    inputs.add_argument(
        "--models-dir",
        type=Path,
        help="Run the three checkpoints instead of checking scores",
    )
    peak.add_argument("--out", type=Path, help="Directory for tables or new model runs")
    peak.add_argument(
        "--dry-run", action="store_true", help="Preview the checkpoint run"
    )
    slow = commands.add_parser(
        "full", help="Run all five models or one stage at a time"
    )
    slow.add_argument("--stage", choices=("all", *STAGES), default="all")
    slow.add_argument("--models-dir", type=Path, default=Path.home() / "models")
    slow.add_argument(
        "--dola-impl",
        type=Path,
        default=ROOT / "outputs/dola/custom_generate/generate.py",
    )
    slow.add_argument("--d0-device", default="cuda:0", choices=("cuda:0", "cpu"))
    slow.add_argument(
        "--model", choices=MODELS, help="Restrict --stage infer to one checkpoint"
    )
    slow.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without writing or loading models",
    )
    args = parser.parse_args()
    try:
        if args.command == "quick":
            render_scores(fetch_scores(args.archive), args.out, verify=True)
        elif args.command == "peaks":
            if args.models_dir:
                out = args.out or ROOT / "outputs/popqa_decoys_new"
                run_peak_models(args.models_dir, out.resolve(), args.dry_run)
            elif args.dry_run:
                parser.error("peaks --dry-run requires --models-dir")
            else:
                archive = args.archive or ROOT / "scores" / PEAK_ARCHIVE
                check_peaks(archive, args.out or ROOT / "outputs/quick/peaks")
        else:
            if args.model and args.stage != "infer":
                parser.error(
                    "--model requires --stage infer. The pooled analysis needs all five models."
                )
            full(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
