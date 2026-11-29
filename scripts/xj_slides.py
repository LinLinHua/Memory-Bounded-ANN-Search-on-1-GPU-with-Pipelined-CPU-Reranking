#!/usr/bin/env python3
"""XJ slides in the style of the team deck (EE451 ANN Presentation.key): native shapes and text, so
every chart stays editable after the .pptx is opened in Keynote.

Style taken from the deck: 960 x 540 pt, Calibri, title 30 pt bold at (32, 22); two cream cards
(432 x 400 pt, dashed border) with a bold 16 pt label sitting on the top border; slate for baselines,
red for ours, gold for the 1-bit series, orange for the headline ratio.

Usage: python3 scripts/xj_slides.py [--results results] [--out xj_slides.pptx]
Needs python-pptx.
"""
import argparse
import csv
import math
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

INK = "1d1312"      # titles, values
MUTED = "847875"    # axis text, notes
GRID = "e6e1d8"
CARD = "fffef9"
CARD_EDGE = "ece2c6"
SLATE = "3d5b66"
RED = "923430"
GOLD = "d6a251"
CREAM = "f5e7cf"
ORANGE = "f09837"
WHITE = "ffffff"


def rgb(h):
    return RGBColor.from_string(h)


class Slide:
    def __init__(self, prs, title):
        self.s = prs.slides.add_slide(prs.slide_layouts[6])
        self.text(32, 22, 893, 54, title, 30, bold=True)

    def text(self, x, y, w, h, s, size, bold=False, color=INK, align="l", anchor="t"):
        tb = self.s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = True
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        for i, line in enumerate(s.split("\n")):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            r = p.add_run()
            r.text = line
            r.font.name = "Calibri"
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = rgb(color)
        return tb

    def box(self, x, y, w, h, fill=None, line=None, width=1.0, dash=False, shape=MSO_SHAPE.RECTANGLE,
            radius=None):
        sh = self.s.shapes.add_shape(shape, Pt(x), Pt(y), Pt(w), Pt(h))
        if radius is not None:
            sh.adjustments[0] = radius
        if fill:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = rgb(line)
            sh.line.width = Pt(width)
            if dash:
                sh.line.dash_style = MSO_LINE.DASH
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        return sh

    def line(self, x1, y1, x2, y2, color, width=1.0, dash=False):
        ln = self.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2))
        ln.line.color.rgb = rgb(color)
        ln.line.width = Pt(width)
        if dash:
            ln.line.dash_style = MSO_LINE.DASH
        return ln

    def dot(self, x, y, color, r=4.5, ring=None):
        d = self.box(x - r, y - r, 2 * r, 2 * r, fill=color, shape=MSO_SHAPE.OVAL,
                     line=ring, width=1.5 if ring else 1.0)
        return d

    def card(self, x, label, label_w, subtitle=None):
        self.box(x, 104, 432, 400, fill=CARD, line=CARD_EDGE, width=1.0, dash=True,
                 shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
        self.box(x + 22, 90, label_w, 29, fill=WHITE)
        self.text(x + 34, 96, label_w - 20, 16, label, 16, bold=True)
        if subtitle:
            self.text(x + 22, 135, 396, 15, subtitle, 14, color=INK)

    def series(self, pts, color, width=2.5, r=4.5):
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            self.line(x1, y1, x2, y2, color, width)
        for x, y in pts:
            self.dot(x, y, color, r)

    def legend(self, x, y, items, gap=110):
        for i, (name, color) in enumerate(items):
            self.line(x + i * gap, y + 7, x + i * gap + 24, y + 7, color, 3)
            self.text(x + i * gap + 30, y, 160, 15, name, 14, color=INK)


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def last_by(path, key):
    return {tuple(r[k] for k in key): r for r in rows(path)}


# ---------------------------------------------------------------- slide: rerank on the CPU
def slide_rerank(prs, res):
    br = last_by(os.path.join(res, "xj_rerank_breakdown.csv"), ("label", "bits", "C"))
    pts = sorted((int(C), r) for (lab, b, C), r in br.items() if lab == "deep10m" and b == "1")
    s = Slide(prs, "Rerank on the CPU, not the GPU")

    # left card: time against C, log-log
    s.card(32, "Rerank time vs. candidates C", 268, "DEEP10M · 1-bit candidates · 10,000 queries")
    X0, X1, Y0, Y1 = 95, 440, 430, 175           # plot area: x right, y up
    lx = lambda c: X0 + (math.log10(c) - 1) / 2 * (X1 - X0)
    ly = lambda ms: Y0 - (math.log10(ms) - math.log10(2)) / (math.log10(300) - math.log10(2)) * (Y0 - Y1)
    for t in (2, 10, 50, 250):
        s.line(X0, ly(t), X1, ly(t), GRID, 0.75)
        s.text(X0 - 40, ly(t) - 7, 32, 12, f"{t}", 12, color=MUTED, align="r")
    for c, _ in pts:
        s.text(lx(c) - 20, Y0 + 8, 40, 12, f"{c:,}", 12, color=MUTED, align="c")
    s.text(X0, Y0 + 26, X1 - X0, 14, "Candidates per query, C (log scale)", 14, color=MUTED, align="c")
    s.text(40, 158, 220, 14, "Rerank time (ms, log scale)", 12, color=MUTED)
    gpu = [(lx(c), ly(float(r["gpu_path_ms"]))) for c, r in pts]
    cpu = [(lx(c), ly(float(r["cpu_path_ms"]))) for c, r in pts]
    s.series(gpu, SLATE)
    s.series(cpu, RED)
    # crossover band: the CPU wins from C = 50 on
    s.line(lx(50), Y1 - 5, lx(50), Y0, ORANGE, 1.25, dash=True)
    s.text(lx(50) + 6, Y1 - 6, 140, 16, "C ≥ 50: CPU faster", 15, bold=True, color=ORANGE)
    s.legend(130, 478, [("CPU", RED), ("GPU (zero-copy)", SLATE)], gap=110)

    # right card: where the time goes at C = 1,000
    r = dict(pts)[1000]
    s.card(495, "Where the time goes @ C = 1,000", 288, "DEEP10M · 1-bit · 10,000 queries")
    BX0, BX1 = 575, 895
    scale = (BX1 - BX0) / 240.0
    parts = {
        "CPU": [("IDs", float(r["cpu_id_d2h_ms"]), CREAM), ("gather", float(r["cpu_gather_ms"]), GOLD),
                ("compute", float(r["cpu_compute_ms"]), SLATE)],
        "GPU": [("PCIe", float(r["gpu_pcie_ms"]), GOLD), ("compute", float(r["gpu_compute_ms"]), SLATE),
                ("results", float(r["gpu_result_d2h_ms"]), CREAM)],
    }
    for i, (name, segs) in enumerate(parts.items()):
        y = 215 + i * 105
        s.text(515, y + 10, 55, 16, name, 16, bold=True, color=RED if name == "CPU" else SLATE)
        x = BX0
        for label, ms, color in segs:
            w = ms * scale
            if w > 0.3:
                s.box(x, y, max(w - 1.5, 0.5), 36, fill=color)
            if w > 22:
                s.text(x, y + 10, w, 16, f"{label} {ms:.0f}" if w > 90 else f"{ms:.0f}", 14, bold=True,
                       color=WHITE if color == SLATE else INK, align="c")
            x += w
        total = sum(ms for _, ms, _ in segs)
        s.text(x + 6, y + 9, 60, 18, f"{total:.0f} ms", 16, bold=True)
    s.text(BX0, 262, 300, 15, "gather from DRAM: 37 GB/s", 13, color=MUTED)
    s.text(BX0, 367, 320, 15, "scattered 384 B reads over PCIe: 17 GB/s", 13, color=MUTED)
    pcie_share = parts["GPU"][0][1] / sum(ms for _, ms, _ in parts["GPU"])
    s.text(515, 405, 390, 26, f"GPU: {pcie_share:.0%} of its time on PCIe", 22, bold=True, color=ORANGE)
    s.text(515, 436, 390, 15, "Full vectors stay in CPU memory; only 1.5 ms of IDs cross PCIe.", 14)
    s.box(BX0, 480, 14, 12, fill=GOLD)
    s.text(BX0 + 20, 478, 100, 15, "move data", 14)
    s.box(BX0 + 120, 480, 14, 12, fill=SLATE)
    s.text(BX0 + 140, 478, 100, 15, "compute", 14)


# ---------------------------------------------------------------- slide: memory budget
def slide_budget(prs, res):
    rs = rows(os.path.join(res, "xj_pipeline_budget.csv"))
    fracs = [16, 8, 4, 2]
    best, smallest, budget = {}, {}, {}
    for r in rs:
        lab = r["label"]
        if not lab.startswith("deep10m@1/"):
            continue
        den, bits = int(lab.split("/")[1]), int(r["bits"])
        budget[den] = float(r["budget_mb"])
        if r["mode"] != "pipelined":
            continue
        peak = float(r["gpu_peak_mb"])
        smallest[bits] = min(smallest.get(bits, 1e9), peak)
        if peak <= budget[den] and float(r["qps"]) > best.get((bits, den), (0,))[0]:
            best[(bits, den)] = (float(r["qps"]), int(r["batch"]), peak)

    s = Slide(prs, "Under a GPU memory budget")
    s.card(32, "Throughput vs. budget", 202, "DEEP10M · FP32 = 3,662 MiB · best batch that fits")
    X = {den: 110 + i * 105 for i, den in enumerate(fracs)}
    Y0, Y1 = 430, 185
    ly = lambda k: Y0 - k / 50.0 * (Y0 - Y1)
    for t in (0, 25, 50):
        s.line(85, ly(t), 440, ly(t), GRID, 0.75)
        s.text(47, ly(t) - 7, 32, 12, str(t), 12, color=MUTED, align="r")
    for den in fracs:
        s.text(X[den] - 45, Y0 + 8, 90, 12, f"1/{den}", 12, color=MUTED, align="c")
        s.text(X[den] - 45, Y0 + 22, 90, 12, f"{budget[den]:,.0f} MiB", 12, color=MUTED, align="c")
    s.text(40, 160, 200, 14, "Throughput (K queries/s)", 12, color=MUTED)
    colors = {1: GOLD, 4: RED, 8: SLATE}
    for bits in (8, 4, 1):
        pts = [(X[d], ly(best[(bits, d)][0] / 1e3)) for d in fracs if (bits, d) in best]
        s.series(pts, colors[bits])
    q = best[(1, 8)][0] / 1e3
    s.dot(X[8], ly(q), CARD, r=13, ring=GOLD).fill.background()
    s.text(X[8] - 50, ly(q) + 18, 120, 34, f"only 1-bit fits\n{q:.1f}K", 14, bold=True, align="c")
    s.text(X[16] - 45, ly(8), 90, 30, "nothing\nfits", 14, color=MUTED, align="c")
    q8 = best[(8, 2)][0] / 1e3
    s.text(X[2] - 70, ly(q8) + 10, 90, 15, f"8-bit {q8:.1f}K", 14, color=SLATE, align="r")
    s.legend(120, 480, [("1-bit", GOLD), ("4-bit", RED), ("8-bit", SLATE)], gap=100)

    # right card: why only 1-bit fits at 1/8
    s.card(495, "Why only 1-bit fits @ 1/8", 230, "Smallest measured GPU peak (index + work buffers)")
    BX0, BX1, top = 590, 890, 205
    scale = (BX1 - BX0) / 1000.0
    for i, bits in enumerate((1, 4, 8)):
        y = top + i * 72
        mb = smallest[bits]
        s.text(515, y + 9, 70, 16, f"{bits}-bit", 16, bold=True, color=colors[bits] if bits != 1 else INK)
        s.box(BX0, y, mb * scale, 34, fill=colors[bits])
        s.text(BX0 + mb * scale + 6, y + 9, 80, 16, f"{mb:,.0f} MiB", 15, bold=True)
        if bits == 1:
            s.text(BX0, y + 38, 300, 14, f"batch {best[(1, 8)][1]} (left chart): {best[(1, 8)][2]:,.0f} MiB, still fits",
                   12, color=MUTED)
    b8 = budget[8]
    s.line(BX0 + b8 * scale, top - 18, BX0 + b8 * scale, top + 3 * 72 - 10, ORANGE, 1.75, dash=True)
    s.text(BX0 + b8 * scale + 6, top - 22, 160, 16, f"1/8 budget = {b8:,.0f} MiB", 14, bold=True, color=ORANGE)
    for t in (0, 500, 1000):
        s.text(BX0 + t * scale - 20, top + 3 * 72 - 4, 40, 12, f"{t:,}", 12, color=MUTED, align="c")
    s.text(BX0, top + 3 * 72 + 12, BX1 - BX0, 12, "GPU memory (MiB)", 12, color=MUTED, align="c")
    qb = best[(4, 2)][0] / 1e3
    s.text(515, 448, 400, 24, f"{q:.1f}K vs. {qb:.1f}K best at any budget: {1 - q / qb:.0%} lower",
           18, bold=True, color=ORANGE)
    s.text(515, 476, 400, 15, "Fits = measured peak within the budget (cuBLAS in the baseline).", 13,
           color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="xj_slides.pptx")
    a = ap.parse_args()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Pt(960), Pt(540)
    slide_rerank(prs, a.results)
    slide_budget(prs, a.results)
    prs.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
