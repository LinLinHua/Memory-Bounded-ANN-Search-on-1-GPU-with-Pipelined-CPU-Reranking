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

    def card(self, x, label, label_w, subtitle=None, w=432):
        self.box(x, 104, w, 400, fill=CARD, line=CARD_EDGE, width=1.0, dash=True,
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


CODES = (8, 4, 1)                       # left to right, as in the team deck
OP_C = {8: 100, 4: 100, 1: 1000}        # the C each code needs for recall@10 ~0.98 (DEEP10M)
CODE_COLOR = {8: SLATE, 4: RED, 1: GOLD}
DS = "deep10m"


def crossover(pts):
    """Smallest C from which the CPU path is faster at this and every larger C (pts sorted by C)."""
    cx = None
    for c, r in reversed(pts):
        if float(r["cpu_path_ms"]) < float(r["gpu_path_ms"]):
            cx = c
        else:
            break
    return cx


def kfmt(q):
    return f"{q / 1e3:.1f}K"


class Data:
    """Everything the slides read, from the CSVs in results/."""

    def __init__(self, res):
        br = last_by(os.path.join(res, "xj_rerank_breakdown.csv"), ("label", "bits", "C"))
        self.breakdown = {}  # (label, bits) -> [(C, row)] sorted
        for (lab, b, C), r in br.items():
            self.breakdown.setdefault((lab, int(b)), []).append((int(C), r))
        for v in self.breakdown.values():
            v.sort(key=lambda t: t[0])
        self.pipe = last_by(os.path.join(res, "xj_pipeline.csv"), ("label", "bits", "C", "batch", "mode"))
        self.scaling = {}
        for bits, name in ((1, "xj_rerank_scaling.csv"), (4, "xj_rerank_scaling_b4.csv"),
                           (8, "xj_rerank_scaling_b8.csv")):
            path = os.path.join(res, name)
            if os.path.exists(path):
                self.scaling[bits] = last_by(path, ("label", "C", "prefetch", "threads"))
        self.serial = {}
        for lab in ("sift", "deep10m"):
            path = os.path.join(res, f"serial_{lab}_a40.csv")
            if os.path.exists(path):
                self.serial[lab] = float(rows(path)[-1]["qps"])
        self.budget_rows = rows(os.path.join(res, "xj_pipeline_budget.csv"))

    def rerank_at(self, lab, bits, C):
        return dict(self.breakdown[(lab, bits)])[C]

    def p(self, lab, bits, batch, mode, C=None):
        """One pipeline row; C defaults to the C the code needs (OP_C)."""
        return self.pipe[(lab, str(bits), str(C or OP_C[bits]), str(batch), mode)]

    def gain(self, lab, bits, batch, C=None):
        """Pipelined over best sequential (bulk) QPS, and its ideal from the bulk stage times."""
        bk, pp = self.p(lab, bits, batch, "bulk", C), self.p(lab, bits, batch, "pipelined", C)
        ts, tr = float(bk["scan_ms"]), float(bk["rerank_ms"])
        return float(pp["qps"]) / float(bk["qps"]), (ts + tr) / max(ts, tr)

    def batches(self, lab, bits, C=None):
        C = str(C or OP_C[bits])
        return sorted({int(k[3]) for k in self.pipe if k[0] == lab and k[1] == str(bits) and k[2] == C
                       and int(k[3]) >= 16})

    def best_pipelined(self, lab, bits, C=None):
        return max((float(self.p(lab, bits, b, "pipelined", C)["qps"]), b) for b in self.batches(lab, bits, C))

    def race_total(self, lab, bits):
        return sum(int(r["mismatch"]) for k, r in self.pipe.items()
                   if k[0] == lab and k[1] == str(bits) and k[4] == "pipelined")

    def budget_best(self):
        best, budget = {}, {}
        for r in self.budget_rows:
            lab = r["label"]
            if not lab.startswith(DS + "@1/"):
                continue
            den = int(lab.split("/")[1])
            budget[den] = float(r["budget_mb"])
            if r["mode"] != "pipelined" or float(r["gpu_peak_mb"]) > budget[den]:
                continue
            k = (int(r["bits"]), den)
            if float(r["qps"]) > best.get(k, (0,))[0]:
                best[k] = (float(r["qps"]), int(r["batch"]), float(r["gpu_peak_mb"]))
        return best, budget


# ---------------------------------------------------------------- slide: rerank on the CPU
def slide_rerank(prs, res):
    br = last_by(os.path.join(res, "xj_rerank_breakdown.csv"), ("label", "bits", "C"))
    pts = sorted((int(C), r) for (lab, b, C), r in br.items() if lab == "deep10m" and b == "1")
    s = Slide(prs, "1-bit in detail: where rerank time goes")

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
    # crossover: the smallest C from which the CPU is faster at every larger C
    cx = crossover(pts)
    if cx:
        s.line(lx(cx), Y1 - 5, lx(cx), Y0, ORANGE, 1.25, dash=True)
        s.text(lx(cx) + 6, Y1 - 6, 150, 16, f"C ≥ {cx}: CPU faster", 15, bold=True, color=ORANGE)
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
    s.text(BX0, 262, 300, 15, f"gather from DRAM: {float(r['cpu_gather_gbs']):.0f} GB/s", 13, color=MUTED)
    s.text(BX0, 367, 320, 15, f"scattered 384 B reads over PCIe: {float(r['gpu_pcie_gbs']):.0f} GB/s", 13,
           color=MUTED)
    pcie_share = parts["GPU"][0][1] / sum(ms for _, ms, _ in parts["GPU"])
    s.text(515, 405, 390, 26, f"GPU: {pcie_share:.0%} of its time on PCIe", 22, bold=True, color=ORANGE)
    s.text(515, 436, 390, 15, f"Full vectors stay in CPU memory; only {float(r['cpu_id_d2h_ms']):.1f} ms of IDs "
           "cross PCIe.", 14)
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


# ---------------------------------------------------------------- slide: overview of the five experiments
def slide_overview(prs, d):
    s = Slide(prs, "CPU side: results at a glance")
    s.card(32, "DEEP10M · 10,000 queries · 8-bit / 4-bit at C = 100, 1-bit at C = 1,000", 560, w=895)
    cols = [70, 300, 430, 560, 690]                # experiment, 8-bit, 4-bit, 1-bit, takeaway
    s.text(cols[0], 140, 220, 16, "Experiment", 14, bold=True, color=MUTED)
    for x, bits in zip(cols[1:4], CODES):
        s.text(x, 140, 120, 16, f"{bits}-bit", 16, bold=True, color=CODE_COLOR[bits] if bits != 1 else INK,
               align="c")
    s.text(cols[4], 140, 230, 16, "Takeaway", 14, bold=True, color=MUTED)
    best, budget = d.budget_best()
    fit = {}
    for bits in CODES:
        dens = sorted((den for (b, den) in best if b == bits), reverse=True)
        fit[bits] = f"1/{dens[0]}" if dens else "-"
    cells = []
    # A: rerank CPU vs GPU
    a = {b: d.rerank_at(DS, b, OP_C[b]) for b in CODES}
    cells.append(("A  Rerank: CPU vs GPU (ms)",
                  {b: f"{float(a[b]['cpu_path_ms']):.0f} vs {float(a[b]['gpu_path_ms']):.0f}" for b in CODES},
                  "CPU faster: GPU waits on PCIe"))
    # B: pipeline vs best sequential at batch 128, C = 1,000 (C = 100 gives about 1.0x for every code)
    g = {b: d.gain(DS, b, 128, 1000) for b in CODES}
    g100 = [d.gain(DS, b, 128, 100)[0] for b in CODES]
    cells.append(("B  Pipeline gain, C = 1,000",
                  {b: f"{g[b][0]:.2f}× ({g[b][1]:.2f}×)" for b in CODES},
                  f"≈ ideal; C = 100: only {min(g100):.2f}–{max(g100):.2f}×"))
    # C: correctness
    cells.append(("C  Race check (all batches)", {b: f"{d.race_total(DS, b)} mismatches" for b in CODES},
                  "Pipelined = reranked again"))
    # D: memory budget
    top = max(q for q, _, _ in best.values())
    cells.append(("D  Smallest budget that fits", {b: fit[b] for b in CODES},
                  f"1/8: only 1-bit fits, {best[(1, 8)][0] / top - 1:+.0%} QPS"))
    # E: end to end vs serial
    serial = d.serial.get(DS)
    s16 = [float(d.scaling[b][(DS, str(OP_C[b]), "4", "16")]["speedup"]) for b in CODES]
    cells.append(("E  Speedup over serial",
                  {b: f"{d.best_pipelined(DS, b)[0] / serial:,.0f}×" if serial else "-" for b in CODES},
                  f"Rerank: {min(s16):.1f}–{max(s16):.1f}× on 16 threads (memory-bound)"))
    for i, (name, vals, take) in enumerate(cells):
        y = 180 + i * 62
        if i:
            s.line(60, y - 14, 900, y - 14, GRID, 0.75)
        s.text(cols[0], y, 225, 34, name, 15, bold=True)
        for x, bits in zip(cols[1:4], CODES):
            s.text(x, y, 120, 18, vals[bits], 16, bold=True, align="c")
        s.text(cols[4], y, 225, 34, take, 14)
    s.text(60, 482, 840, 14, "B: batch 128, pipelined / best sequential QPS (ideal). D: share of the "
           "3,662 MiB FP32 data. E: best pipelined QPS / one-thread exact search (separate run).", 12, color=MUTED)


# ---------------------------------------------------------------- slide: rerank, all codes
def slide_rerank_all(prs, d):
    s = Slide(prs, "Rerank on the CPU, not the GPU")
    s.card(32, "Rerank time at each code's C", 250, "DEEP10M · 10,000 queries · candidates from each code")
    vals = {b: d.rerank_at(DS, b, OP_C[b]) for b in CODES}
    top = max(float(v["gpu_path_ms"]) for v in vals.values())
    Y0, H = 425, 220
    yv = lambda ms: Y0 - ms / (top * 1.08) * H
    s.line(70, Y0, 445, Y0, MUTED, 0.75)
    for i, bits in enumerate(CODES):
        gx = 95 + i * 120
        cpu, gpu = float(vals[bits]["cpu_path_ms"]), float(vals[bits]["gpu_path_ms"])
        for j, (ms, color) in enumerate(((cpu, RED), (gpu, SLATE))):
            x = gx + j * 48
            s.box(x, yv(ms), 44, Y0 - yv(ms), fill=color)
            s.text(x - 10, yv(ms) - 18, 64, 16, f"{ms:.0f}", 15, bold=True, align="c")
        s.text(gx - 10, yv(gpu) - 44, 112, 22, f"{gpu / cpu:.1f}×", 20, bold=True, color=ORANGE, align="c")
        s.text(gx - 10, Y0 + 8, 112, 15, f"{bits}-bit", 14, bold=True, color=CODE_COLOR[bits] if bits != 1 else INK,
               align="c")
        s.text(gx - 10, Y0 + 24, 112, 13, f"C = {OP_C[bits]:,}", 13, color=MUTED, align="c")
    s.text(40, 160, 200, 14, "Rerank time (ms)", 12, color=MUTED)
    s.legend(150, 478, [("CPU", RED), ("GPU (zero-copy)", SLATE)], gap=110)

    s.card(495, "GPU time ÷ CPU time", 200, "1-bit candidates · above 1× = CPU faster")
    Cs = (20, 100, 1000)
    hx = [520, 650, 750, 850]
    s.text(hx[0], 180, 110, 15, "Dataset", 14, bold=True, color=MUTED)
    for x, C in zip(hx[1:], Cs):
        s.text(x - 10, 180, 80, 15, f"C = {C:,}", 14, bold=True, color=MUTED, align="c")
    for i, lab in enumerate(("deep10m", "sift")):
        y = 215 + i * 45
        s.line(515, y - 10, 905, y - 10, GRID, 0.75)
        s.text(hx[0], y, 120, 16, {"deep10m": "DEEP10M", "sift": "SIFT1M"}[lab], 16, bold=True)
        for x, C in zip(hx[1:], Cs):
            r = d.rerank_at(lab, 1, C)
            v = float(r["gpu_path_ms"]) / float(r["cpu_path_ms"])
            s.text(x - 10, y, 80, 16, f"{v:.1f}×", 18, bold=True, color=INK if v >= 1 else SLATE, align="c")
    r1 = vals[1]
    gpu_share = float(r1["gpu_pcie_ms"]) / float(r1["gpu_path_ms"])
    s.text(515, 330, 395, 26, f"GPU: {gpu_share:.0%} of its time on PCIe", 22, bold=True, color=ORANGE)
    s.text(515, 362, 395, 60,
           "The full vectors stay in CPU memory under the budget, so a GPU rerank must read them over "
           f"PCIe ({float(r1['gpu_pcie_gbs']):.0f} GB/s for scattered reads), while the CPU gathers them "
           f"from its own DRAM ({float(r1['cpu_gather_gbs']):.0f} GB/s).", 14)
    sr = d.rerank_at("sift", 1, 1000)
    s.text(515, 440, 395, 30, f"Exception: SIFT1M at C = 1,000, GPU {float(sr['gpu_path_ms']):.0f} ms vs. CPU "
           f"{float(sr['cpu_path_ms']):.0f} ms. Code size does not matter: the work is C × 10,000 FP32 vectors.",
           13, color=MUTED)


# ---------------------------------------------------------------- slide: pipeline
def slide_pipeline(prs, d):
    s = Slide(prs, "Pipeline: rerank batch b while the GPU scans b + 1")
    s.card(32, "Sequential vs. pipelined", 230, "Two candidate buffers; a scan thread feeds the rerank")
    unit, x0 = 52, 100
    for k, (name, y, overlap) in enumerate((("Sequential", 190, False), ("Pipelined", 330, True))):
        s.text(55, y - 26, 200, 16, name, 15, bold=True)
        s.text(55, y + 6, 40, 14, "GPU", 13, bold=True, color=SLATE)
        s.text(55, y + 42, 40, 14, "CPU", 13, bold=True, color=RED)
        for b in range(3):
            gx = x0 + b * unit * (1 if overlap else 2)
            cx = gx + unit
            s.box(gx + 1, y, unit - 3, 26, fill=SLATE)
            s.text(gx + 1, y + 6, unit - 3, 14, f"scan {b + 1}", 12, bold=True, color=WHITE, align="c")
            s.box(cx + 1, y + 36, unit - 3, 26, fill=RED)
            s.text(cx + 1, y + 42, unit - 3, 14, f"rerank {b + 1}", 11, bold=True, color=WHITE, align="c")
        end = x0 + (6 if not overlap else 4) * unit
        s.line(end, y - 8, end, y + 68, ORANGE if overlap else MUTED, 1.5, dash=True)
    s.text(x0 + 4 * unit + 6, 312, 140, 16, "done earlier", 14, bold=True, color=ORANGE)
    s.text(55, 425, 380, 50, "Ideal gain = (T_scan + T_rerank) / max(T_scan, T_rerank): it is large only "
           "when the two stages take similar time.", 14)

    s.card(495, "Gain at batch 128: C = 100 vs. 1,000", 300, "DEEP10M · pipelined / best sequential QPS")
    Y0, H, lo, hi = 405, 205, 0.0, 1.8
    yv = lambda v: Y0 - (v - lo) / (hi - lo) * H
    s.line(520, Y0, 905, Y0, MUTED, 0.75)
    s.line(520, yv(1.0), 905, yv(1.0), MUTED, 0.75, dash=True)
    s.text(522, yv(1.0) - 15, 60, 12, "no gain", 11, color=MUTED)
    for i, bits in enumerate(CODES):
        gx = 560 + i * 120
        for j, C in enumerate((100, 1000)):
            g, ideal = d.gain(DS, bits, 128, C)
            x = gx + j * 46
            color = CODE_COLOR[bits]
            s.box(x, yv(g), 42, Y0 - yv(g), fill=color if C == 1000 else CREAM,
                  line=None if C == 1000 else color, width=1.25)
            s.line(x - 3, yv(ideal), x + 45, yv(ideal), ORANGE, 2.0)
            s.text(x - 12, yv(max(g, ideal)) - 18, 66, 16, f"{g:.2f}×", 14, bold=True, align="c")
            s.text(x - 6, Y0 + 5, 54, 12, f"C={C:,}", 11, color=MUTED, align="c")
            bk = d.p(DS, bits, 128, "bulk", C)
            s.text(x - 6, Y0 + 18, 54, 12, f"{float(bk['rerank_ms']) / float(bk['scan_ms']):.2f}", 11,
                   color=MUTED, align="c")
        s.text(gx, Y0 + 33, 88, 15, f"{bits}-bit", 14, bold=True, color=CODE_COLOR[bits] if bits != 1 else INK,
               align="c")
    s.text(515, Y0 + 18, 40, 12, "R/S", 11, bold=True, color=MUTED)
    s.line(650, 478 + 7, 672, 478 + 7, ORANGE, 2.0)
    s.text(678, 478, 220, 15, "ideal  ·  R/S = rerank ÷ scan time", 13, color=MUTED)


# ---------------------------------------------------------------- slide: pipeline across batch sizes
def slide_pipeline_batches(prs, d):
    s = Slide(prs, "Pipeline: needs micro-batches, adds no latency win")
    s.card(32, "Gain vs. batch size", 180, "DEEP10M · C = 1,000 · pipelined / best sequential QPS")
    bl = [b for b in d.batches(DS, 1, 1000) if b >= 64]
    X = {b: 95 + i * (340 / (len(bl) - 1)) for i, b in enumerate(bl)}
    Y0, Y1, lo, hi = 425, 185, 0.8, 2.0
    yv = lambda v: Y0 - (v - lo) / (hi - lo) * (Y0 - Y1)
    for t in (1.0, 1.5, 2.0):
        s.line(80, yv(t), 445, yv(t), MUTED if t == 1.0 else GRID, 0.75, dash=t == 1.0)
        s.text(40, yv(t) - 7, 32, 12, f"{t:.1f}×", 12, color=MUTED, align="r")
    for b in bl:
        s.text(X[b] - 30, Y0 + 8, 60, 12, f"{b:,}", 12, color=MUTED, align="c")
    s.text(80, Y0 + 24, 365, 13, "Queries per batch", 13, color=MUTED, align="c")
    for bits in CODES:
        s.series([(X[b], yv(d.gain(DS, bits, b, 1000)[0])) for b in bl], CODE_COLOR[bits])
    g100 = [d.gain(DS, bits, b, 100)[0] for bits in CODES for b in bl[:-1]]
    s.text(80, 160, 365, 14, f"C = 100: {min(g100):.2f}–{max(g100):.2f}× at every batch size", 13, bold=True,
           color=MUTED, align="r")
    s.text(X[bl[-1]] - 175, yv(1.0) + 6, 160, 32, "batch 10,000 = 1 batch:\nnothing to overlap", 13, bold=True,
           color=ORANGE, align="r")
    s.legend(120, 480, [("1-bit", GOLD), ("4-bit", RED), ("8-bit", SLATE)], gap=100)

    s.card(495, "Latency and correctness", 230, "DEEP10M · batch 128 · each code at its C · latency (ms)")
    hx = [520, 630, 735, 830]
    for x, h in zip(hx, ("", "sequential P50", "pipelined P50", "race check")):
        s.text(x, 170, 110, 15, h, 13, bold=True, color=MUTED, align="l" if x == hx[0] else "c")
    for i, bits in enumerate(CODES):
        y = 200 + i * 40
        s.line(515, y - 8, 905, y - 8, GRID, 0.75)
        sq, pp = d.p(DS, bits, 128, "sequential"), d.p(DS, bits, 128, "pipelined")
        s.text(hx[0], y, 100, 16, f"{bits}-bit", 16, bold=True, color=CODE_COLOR[bits] if bits != 1 else INK)
        s.text(hx[1], y, 110, 16, f"{float(sq['lat_p50_ms']):.2f}", 16, bold=True, align="c")
        s.text(hx[2], y, 110, 16, f"{float(pp['lat_p50_ms']):.2f}", 16, bold=True, align="c")
        n = d.race_total(DS, bits)
        s.text(hx[3], y, 70, 16, "0 ✓" if n == 0 else str(n), 16, bold=True, color=SLATE if n == 0 else RED,
               align="c")
    s.text(515, 330, 395, 24, "Throughput up, latency not down", 20, bold=True, color=ORANGE)
    s.text(515, 360, 395, 60, "Each batch still passes scan then rerank in order; the pipeline only overlaps "
           "different batches.", 14)
    s.text(515, 420, 395, 50, "Race check: candidates the pipeline reranked are reranked again afterwards; "
           "results are bit-identical in every batch size, on both datasets.", 13, color=MUTED)


# ---------------------------------------------------------------- slide: scaling and end to end
def slide_scaling(prs, d):
    s = Slide(prs, "CPU scaling and end-to-end speedup")
    s.card(32, "OpenMP rerank scaling", 200, "DEEP10M · speedup over 1 thread · prefetch on")
    th = sorted({int(k[3]) for k in d.scaling[1]})
    X = {t: 95 + i * (340 / (len(th) - 1)) for i, t in enumerate(th)}
    top = th[-1]
    Y0, Y1 = 425, 185
    yv = lambda v: Y0 - (v - 0) / top * (Y0 - Y1)
    for t in (1, top // 2, top):
        s.line(80, yv(t), 445, yv(t), GRID, 0.75)
        s.text(40, yv(t) - 7, 32, 12, f"{t}×", 12, color=MUTED, align="r")
    for t in th:
        s.text(X[t] - 20, Y0 + 8, 40, 12, str(t), 12, color=MUTED, align="c")
    s.text(80, Y0 + 24, 365, 13, "Rerank threads", 13, color=MUTED, align="c")
    s.series([(X[t], yv(t)) for t in th], GRID, width=1.5, r=0.1)
    s.text(X[th[-2]] - 60, yv(th[-1]) - 4, 60, 14, "ideal", 12, color=MUTED)
    for bits in CODES:
        sc = d.scaling.get(bits)
        if not sc:
            continue
        C = OP_C[bits]
        s.series([(X[t], yv(float(sc[(DS, str(C), "4", str(t))]["speedup"]))) for t in th], CODE_COLOR[bits])
    s16 = [float(d.scaling[b][(DS, str(OP_C[b]), "4", "16")]["speedup"]) for b in CODES if b in d.scaling]
    s.text(80, 160, 365, 14, f"Memory-bound: 16 threads give only {min(s16):.1f}–{max(s16):.1f}×", 13, bold=True,
           color=MUTED, align="r")
    s.legend(120, 480, [("1-bit C=1000", GOLD), ("4-bit C=100", RED), ("8-bit C=100", SLATE)], gap=110)

    s.card(495, "End to end vs. serial exact", 260, "DEEP10M · best pipelined QPS / one-thread brute force")
    serial = d.serial[DS]
    BX0, BX1 = 580, 860
    vals = {b: d.best_pipelined(DS, b) for b in CODES}
    mx = max(q for q, _ in vals.values())
    for i, bits in enumerate(CODES):
        y = 190 + i * 70
        q, b = vals[bits]
        s.text(515, y + 8, 60, 16, f"{bits}-bit", 16, bold=True, color=CODE_COLOR[bits] if bits != 1 else INK)
        s.box(BX0, y, (BX1 - BX0) * q / mx, 34, fill=CODE_COLOR[bits])
        s.text(BX0 + 8, y + 9, 200, 16, f"{kfmt(q)} QPS", 14, bold=True, color=WHITE if bits != 1 else INK)
        s.text(BX0 + (BX1 - BX0) * q / mx + 6, y + 6, 90, 20, f"{q / serial:,.0f}×", 18, bold=True, color=ORANGE)
    s.text(515, 410, 395, 16, f"Serial exact search: {serial:.1f} queries/s (1 thread, recall 1.0)", 14)
    rec = " · ".join(f"{b}-bit {float(d.p(DS, b, vals[b][1], 'pipelined')['recall10']):.3f}" for b in CODES)
    s.text(515, 436, 395, 30, f"Recall@10: {rec}. Serial measured in a separate run.", 13, color=MUTED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="xj_slides.pptx")
    a = ap.parse_args()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Pt(960), Pt(540)
    d = Data(a.results)
    slide_overview(prs, d)
    slide_rerank_all(prs, d)
    slide_rerank(prs, a.results)
    slide_pipeline(prs, d)
    slide_pipeline_batches(prs, d)
    slide_budget(prs, a.results)
    slide_scaling(prs, d)
    prs.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
