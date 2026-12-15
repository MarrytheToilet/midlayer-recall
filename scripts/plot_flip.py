"""Rebuild the ACL figures from the existing confirmatory report, without inference."""

import argparse
import json
from pathlib import Path

from trace_qa.flip_figures import render_figures

FIGURES = {
    "overview": "From alternative answers to a test of retrieval",
    "leads": "Lead rates by depth in Qwen3-8B",
    "hidden": "Hidden states at the first and last answer tokens",
}


def export_previews(out, preview_dir):
    """Keep the original artwork and embedded fonts in the three-page collection."""
    import fitz

    preview_dir.mkdir(parents=True, exist_ok=True)
    with fitz.open() as collection:
        bookmarks = []
        for i, (name, title) in enumerate(FIGURES.items(), 1):
            with fitz.open(out / f"flip_{name}.pdf") as doc:
                doc[0].get_pixmap(dpi=288).save(preview_dir / f"flip_{name}.png")
                collection.insert_pdf(doc)
                bookmarks.append([1, f"Figure {i}. {title}", i])
        collection.set_toc(bookmarks)
        title = "Midlayer Recall"
        manuscript = out.parent / "main.pdf"
        if manuscript.is_file():
            with fitz.open(manuscript) as doc:
                title = doc.metadata.get("title") or title
        collection.set_metadata({"title": f"{title} | Figures"})
        collection.save(preview_dir / "flip_figures.pdf", garbage=3, deflate=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/flip_confirm.json"))
    parser.add_argument("--states", type=Path, default=Path("outputs/flip_supp"))
    parser.add_argument("--out", type=Path, default=Path("paper/acl/figures"))
    parser.add_argument("--preview-dir", type=Path, help="Export 288 dpi PNG previews and a PDF collection")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    protocol = json.loads(Path("configs/flip_protocol_20261203.json").read_text())
    models = {Path(p).name for p in protocol["models"].values()}
    split = ",".join(protocol["confirmatory_splits"])
    if report["protocol"] != protocol["protocol_id"] or report["split"] != split:
        parser.error("Expected the frozen pooled confirmatory report")
    for dataset in ("results", "popqa"):
        rows = report[dataset]
        if (len(rows) != len(models) or {r["model"] for r in rows} != models
                or any(r["split"] != split for r in rows)):
            parser.error(f"Expected one pooled result per model in {dataset}")
    paths = {name: args.states / name / "hidden_states.npz" for name in models}
    for path in paths.values():
        if not path.is_file():
            parser.error(f"Missing state archive: {path}")
    render_figures(report["results"], report["popqa"], paths, args.out)
    if args.preview_dir:
        export_previews(args.out, args.preview_dir)


if __name__ == "__main__":
    main()
