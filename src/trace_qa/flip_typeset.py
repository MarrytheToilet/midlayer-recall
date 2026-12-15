"""Small fixed-size TikZ canvas for the flip paper. Coordinates are PDF points."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import fitz

COLORS = {
    "black": "000000", "ink": "172332", "muted": "485B6A", "rule": "A8B6C1", "grid": "DFE6EB",
    "neutral": "EDF2F5", "pale": "F6F8FA", "grey": "708291",
    "pink": "F6BAD0", "rose": "D86691", "berry": "9E315B", "blush": "FCE7EF",
    "blue": "ACD7F6", "sky": "569CD3", "sea": "245F8F", "ice": "E4F2FC",
    "lilac": "ECE9F7", "plum": "635689", "violet": "B3AACE",
}

PREAMBLE = r"""\documentclass[11pt,border=0bp]{standalone}
\usepackage{times}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc}
\pdfinfoomitdate=1
\pdftrailerid{}
\pdfsuppressptexinfo=15
"""


def point(x, y):
    return f"({x:.3f},{y:.3f})"


class Plate:
    """Typeset text with exactly the Times and math packages used in main.tex."""

    def __init__(self, height, width=454):
        self.width, self.height = width, height
        self.commands = []
        self.artwork = {}

    def text(self, x, y, text, size=8.5, color="ink", align="left", style=""):
        anchor = {"left": "west", "center": "center", "right": "east"}[align]
        font = rf"\fontsize{{{size}bp}}{{{size * 1.12:.2f}bp}}\selectfont{style}"
        self.commands.append(rf"\node[anchor={anchor},text={color},font={{{font}}}] "
                             rf"at {point(x, y)} {{{text}}};")

    def title(self, x, letter, title):
        self.text(x, 7, rf"({letter})\enspace {title}", 10.2, style=r"\bfseries")

    def rect(self, x, y, width, height, fill, stroke="none", lw=.5, extra=""):
        self.commands.append(rf"\path[fill={fill},draw={stroke},line width={lw}bp,{extra}] "
                             rf"{point(x,y)} rectangle {point(x+width,y+height)};")

    def line(self, x, y, end_x, end_y, color="rule", lw=.5, extra=""):
        self.route([(x, y), (end_x, end_y)], color, lw, extra)

    def route(self, vertices, color="ink", lw=.55, extra=""):
        line = " -- ".join(point(x, y) for x, y in vertices)
        self.commands.append(rf"\draw[draw={color},line width={lw}bp,{extra}] {line};")

    def key(self, x, y, text, color, stroke):
        self.rect(x, y - 3.1, 8, 6.2, color, stroke, .4)
        self.text(x + 11.5, y, text, 8.2)

    def graphic(self, x, y, width, height, name, data):
        """Insert an unlabelled vector data layer at one-to-one size."""
        self.artwork[name] = data
        self.commands.append(rf"\node[anchor=north west] at {point(x,y)} "
                             rf"{{\includegraphics[width={width}bp,height={height}bp]{{{name}.pdf}}}};")

    def source(self):
        colors = [rf"\definecolor{{{name}}}{{HTML}}{{{value}}}" for name, value in COLORS.items()]
        start = (r"\begin{tikzpicture}[x=1bp,y=-1bp,inner sep=0pt,outer sep=0pt,"
                 r"line cap=butt,line join=round,>={Stealth[length=3.4bp,width=3bp]}]")
        return "\n".join([PREAMBLE, *colors, r"\begin{document}", start,
                          rf"\path[use as bounding box] (0,0) rectangle ({self.width},{self.height});",
                          *self.commands, r"\end{tikzpicture}", r"\end{document}", ""])

    def save(self, path, *, export_source=False):
        source = self.source()
        with TemporaryDirectory(prefix="flip-tex-") as tmp:
            work = Path(tmp)
            for name, data in self.artwork.items():
                (work / f"{name}.pdf").write_bytes(data)
            (work / "figure.tex").write_text(source)
            run = subprocess.run(["pdflatex", "-no-shell-escape", "-halt-on-error",
                                  "-interaction=nonstopmode", "figure.tex"], cwd=tmp,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 env={**os.environ, "SOURCE_DATE_EPOCH": "1796256000"})
            if run.returncode:
                raise RuntimeError(run.stdout.decode(errors="replace")[-1400:])
            pdf = (work / "figure.pdf").read_bytes()
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            page = doc[0]
            if len(doc) != 1 or abs(page.rect.width - self.width) > .1 or abs(page.rect.height - self.height) > .1:
                raise ValueError(f"Artwork outside {path}: {page.rect}")
            if page.get_images():
                raise ValueError(f"Rasterized data in {path}")
            spans = [s for b in page.get_text("dict")["blocks"] for line in b["lines"]
                     for s in line["spans"] if s["text"].strip()]
            for i, s in enumerate(spans):
                box = fitz.Rect(s["bbox"])
                if not page.rect.contains(box):
                    raise ValueError(f"Text outside {path}: {s['text']}")
                for t in spans[:i]:
                    other = fitz.Rect(t["bbox"])
                    if (box & other).get_area() > .2:
                        raise ValueError(f"Text overlap in {path}: {s['text']} / {t['text']}")
        Path(path).write_bytes(pdf)
        if export_source:
            if self.artwork:
                raise ValueError("Standalone source requires native TikZ artwork")
            Path(path).with_suffix(".tex").write_text(source)
