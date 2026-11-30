"""Animated SVG cartoons for the two proposer slides (reveal.js fragments inside inline SVG).

Each cartoon has two rows, a wrong and the true parameter set θ, and the same four steps per row:
pieces placed on the ex-vivo tissue -> each piece's own score map (peak marked) -> maps combined -> S(θ).

CellFFT per-piece values are the real ones from the synthetic pair of reports/propose_verify_talk (numbers.json,
first 4 of 12 pieces); S values are that run's (43 / 141). PatchNCC uses the vote values of the same report
(3.5 / 9.0); its per-patch maps are illustrative and carry no numbers.

Writes each SVG (raw HTML block) to slides/cartoons/_<name>.qmd, which the slide pulls in with
{{< include /slides/cartoons/_<name>.qmd >}} (project-root path: nested includes resolve relative paths
inconsistently). The SVG must stay inline, not an <img>, for its reveal fragments to work. Also writes preview inputs
scratch/cartoon_<name>_step<k>.html with fragments <= k visible.

    python scripts/make_cartoons.py
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
NUMBERS = Path("/run/media/igor/77FF-B827/in-vivo-data/reports/propose_verify_talk/numbers.json")
RUN_697L = Path("/run/media/igor/77FF-B827/in-vivo-data/derivatives/neuromics_solved/697L_register/run.json")


def null_scores(refined):
    """Valid refined control (null) scores of the 697L verdict whose refined score is `refined`."""
    v = min(json.load(open(RUN_697L))["verdicts"], key=lambda d: abs(d["refined_score"] - refined))
    return v["refined_score"], np.array([n["score"] for n in v["nulls"] if n["valid"]])
INK, MUTED, GRID = "#1E1E1E", "#6b6b6b", "#d9d9d9"
PIECE = ["#4178f3", "#EE9040", "#03A062", "#d43f9a"]
PATCH9 = ["#4178f3", "#EE9040", "#03A062", "#d43f9a", "#7b2cbf", "#c9a100", "#d9480f", "#8d5524", "#1c3d8f"]
ORANGE = "#EE9040"
W, H = 1000, 590

nums = json.load(open(NUMBERS))
Z_TRUE = nums["cellfft"]["piece_z_true"][:4]
Z_WRONG = nums["cellfft"]["piece_z_wrong"][:4]
S_TRUE, S_WRONG = nums["cellfft"]["S_true"], nums["cellfft"]["S_wrong"]
V_TRUE, V_WRONG = nums["reading"]["patch_best"], nums["reading"]["patch_median"]


class Svg:
    def __init__(self, pid):
        self.pid, self.parts = pid, []

    def add(self, s):
        self.parts.append(s)

    def g(self, frag=None, inner=""):
        if frag is None:
            return f"<g>{inner}</g>"
        return f'<g class="fragment" data-fragment-index="{frag}">{inner}</g>'


def text(x, y, s, size=15, color=INK, anchor="middle", weight="normal", style=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}" style="font-family: inherit;{style}">{s}</text>')


def arrow(x0, y0, x1, y1, pid):
    return (f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{MUTED}" stroke-width="2.5" '
            f'marker-end="url(#{pid}-arr)"/>')


def defs(pid):
    return f"""<defs>
<marker id="{pid}-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
  <path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>
<marker id="{pid}-arrw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
  <path d="M0,0 L10,5 L0,10 z" fill="#7fe3f5"/></marker>
<radialGradient id="{pid}-hot"><stop offset="0" stop-color="#fffbe6"/><stop offset="0.35" stop-color="#ffd24d"/>
  <stop offset="0.7" stop-color="#e8590c" stop-opacity="0.6"/><stop offset="1" stop-color="#e8590c" stop-opacity="0"/></radialGradient>
<filter id="{pid}-blur" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.2"/></filter>
</defs>"""


def heatmap(x, y, size, peaks, pid, rng, border=None, mark=None, noise=4):
    """Dark square; each peak (fx, fy, strength) is a hot blob; a few faint noise blobs; optional white ring."""
    s = [f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="#15161a" rx="3"/>']
    for _ in range(noise):
        fx, fy = rng.uniform(0.15, 0.85, 2)
        s.append(f'<circle cx="{x + fx * size:.1f}" cy="{y + fy * size:.1f}" r="{size * 0.13:.1f}" '
                 f'fill="url(#{pid}-hot)" opacity="0.22"/>')
    for fx, fy, k in peaks:
        s.append(f'<circle cx="{x + fx * size:.1f}" cy="{y + fy * size:.1f}" r="{size * (0.12 + 0.1 * k):.1f}" '
                 f'fill="url(#{pid}-hot)" opacity="{min(1.0, 0.25 + 0.75 * k):.2f}"/>')
    if mark:
        s.append(f'<circle cx="{x + mark[0] * size:.1f}" cy="{y + mark[1] * size:.1f}" r="{size * 0.17:.1f}" '
                 f'fill="none" stroke="white" stroke-width="1.5" stroke-dasharray="3 2"/>')
    if border:
        s.append(f'<rect x="{x}" y="{y}" width="{size}" height="{size}" fill="none" stroke="{border}" '
                 f'stroke-width="3" rx="3"/>')
    return "".join(s)


def placement(x0, y0, size, ex_pts, field, angle, pid, kind, ngrid):
    """Ex-vivo tissue (dots or blurred texture) with the in-vivo field placed at rotation `angle` (deg)."""
    cx, cy, half = field
    s = [f'<rect x="{x0}" y="{y0}" width="{size}" height="{size}" fill="#f6f6f4" stroke="{GRID}" rx="4"/>']
    for px, py in ex_pts:
        if kind == "cells":
            s.append(f'<circle cx="{x0 + px:.1f}" cy="{y0 + py:.1f}" r="4" fill="#9a9a9a"/>')
        else:
            s.append(f'<circle cx="{x0 + px:.1f}" cy="{y0 + py:.1f}" r="6" fill="#7a7a7a" filter="url(#{pid}-blur)"/>')
    a = math.radians(angle)
    rot = lambda px, py: (cx + (px - cx) * math.cos(a) - (py - cy) * math.sin(a),
                          cy + (px - cx) * math.sin(a) + (py - cy) * math.cos(a))
    inside = [(px, py) for px, py in ex_pts if abs(px - cx) < half and abs(py - cy) < half]
    step = 2 * half / ngrid
    for px, py in inside:
        i, j = min(int((px - cx + half) / step), ngrid - 1), min(int((py - cy + half) / step), ngrid - 1)
        qx, qy = rot(px, py)
        col = PIECE[(j * ngrid + i) % 4] if kind == "cells" else "#0aa5c0"
        if kind == "cells":
            s.append(f'<circle cx="{x0 + qx:.1f}" cy="{y0 + qy:.1f}" r="6.5" fill="none" stroke="{col}" stroke-width="2.4"/>')
        else:
            s.append(f'<circle cx="{x0 + qx:.1f}" cy="{y0 + qy:.1f}" r="6" fill="{col}" opacity="0.75" filter="url(#{pid}-blur)"/>')
    corners = [rot(cx + dx, cy + dy) for dx, dy in [(-half, -half), (half, -half), (half, half), (-half, half)]]
    pts = " ".join(f"{x0 + px:.1f},{y0 + py:.1f}" for px, py in corners)
    s.append(f'<polygon points="{pts}" fill="none" stroke="{INK}" stroke-width="2"/>')
    if kind != "cells":
        # package geometry: patch side 0.375 of the field, centres at 0.25 / 0.5 / 0.75 -> neighbours overlap by 1/3
        side = 0.375 * 2 * half
        for fy in (0.25, 0.5, 0.75):
            for fx in (0.25, 0.5, 0.75):
                pcx, pcy = cx - half + fx * 2 * half, cy - half + fy * 2 * half
                cs = [rot(pcx + dx, pcy + dy) for dx, dy in [(-side / 2, -side / 2), (side / 2, -side / 2),
                                                             (side / 2, side / 2), (-side / 2, side / 2)]]
                pts = " ".join(f"{x0 + qx:.1f},{y0 + qy:.1f}" for qx, qy in cs)
                col = PATCH9[int(round((fy - 0.25) / 0.25)) * 3 + int(round((fx - 0.25) / 0.25))]
                s.append(f'<polygon points="{pts}" fill="{col}" fill-opacity="0.07" stroke="{col}" stroke-width="2.2"/>')
        return "".join(s)
    for k in range(1, ngrid):
        for horiz in (True, False):
            p0 = (cx - half, cy - half + k * step) if horiz else (cx - half + k * step, cy - half)
            p1 = (cx + half, cy - half + k * step) if horiz else (cx - half + k * step, cy + half)
            (ax, ay), (bx, by) = rot(*p0), rot(*p1)
            s.append(f'<line x1="{x0 + ax:.1f}" y1="{y0 + ay:.1f}" x2="{x0 + bx:.1f}" y2="{y0 + by:.1f}" '
                     f'stroke="{INK}" stroke-width="1" stroke-dasharray="4 3"/>')
    return "".join(s)


CYAN_C, MAGENTA_C, IMG_BG = "#19e3ff", "#ff36d9", "#0b0c10"


def blobs(pts, col, pid, r=5.5, opacity=0.95):
    return "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" opacity="{opacity}" '
                   f'filter="url(#{pid}-blur)"/>' for x, y in pts)


def patch_outlines(cx, cy, half, rot, x0, y0, width=2.0):
    """The 9 overlapping patches (package geometry: side 0.375 of the field, centres at 0.25/0.5/0.75)."""
    s, side = [], 0.375 * 2 * half
    for fy in (0.25, 0.5, 0.75):
        for fx in (0.25, 0.5, 0.75):
            pcx, pcy = cx - half + fx * 2 * half, cy - half + fy * 2 * half
            cs = [rot(pcx + dx, pcy + dy) for dx, dy in [(-side / 2, -side / 2), (side / 2, -side / 2),
                                                         (side / 2, side / 2), (-side / 2, side / 2)]]
            pts = " ".join(f"{x0 + qx:.1f},{y0 + qy:.1f}" for qx, qy in cs)
            col = PATCH9[int(round((fy - 0.25) / 0.25)) * 3 + int(round((fx - 0.25) / 0.25))]
            s.append(f'<polygon points="{pts}" fill="none" stroke="{col}" stroke-width="{width}"/>')
    return "".join(s)


def patch_mocks(x_iv, x_ex, y, size, ex_pts, iv_pts, field, angle, pid, clip_id):
    """In-vivo mock (magenta, 9 patches) transformed by the parameter set (rotation `angle`), beside the plain
    ex-vivo mock (cyan)."""
    cx, cy, half = field
    a = math.radians(angle)
    rot = lambda px, py: (cx + (px - cx) * math.cos(a) - (py - cy) * math.sin(a),
                          cy + (px - cx) * math.sin(a) + (py - cy) * math.cos(a))
    ident = lambda px, py: (px, py)
    s = []
    # in vivo, transformed by the parameter set being tested (rotation `angle` about its centre)
    yi = y + 14 + size / 2 - half
    pcx, pcy = x_iv + half, yi + half
    s.append(f'<g transform="rotate({angle} {pcx:.1f} {pcy:.1f})">')
    s.append(f'<clipPath id="{clip_id}"><rect x="{x_iv}" y="{yi:.1f}" width="{2 * half}" height="{2 * half}" rx="3"/></clipPath>')
    s.append(f'<rect x="{x_iv}" y="{yi:.1f}" width="{2 * half}" height="{2 * half}" fill="{IMG_BG}" rx="3"/>')
    s.append(f'<g clip-path="url(#{clip_id})">'
             + blobs([(x_iv + px - (cx - half), yi + py - (cy - half)) for px, py in iv_pts], MAGENTA_C, pid) + "</g>")
    s.append(patch_outlines(cx, cy, half, ident, x_iv - (cx - half), yi - (cy - half), 1.6))
    s.append("</g>")
    s.append(text(x_iv + half, y + 14 + size + 20, "in vivo", 14, MUTED))   # same baseline as "ex vivo"
    # ex vivo with the field placed at this parameter set
    s.append(f'<rect x="{x_ex}" y="{y + 14}" width="{size}" height="{size}" fill="{IMG_BG}" rx="4"/>')
    s.append(blobs([(x_ex + px, y + 14 + py) for px, py in ex_pts], CYAN_C, pid))
    s.append(text(x_ex + size / 2, y + 14 + size + 20, "ex vivo", 14, MUTED))
    return "".join(s)


def patch_overlay(x, y, box, ex_pts, iv_pts, field, angle, pid, clip_id):
    """In vivo (magenta) mapped into ex vivo (cyan) at the parameter set; screen blend, so overlap shows white."""
    cx, cy, half = field
    a = math.radians(angle)
    rot = lambda px, py: (cx + (px - cx) * math.cos(a) - (py - cy) * math.sin(a),
                          cy + (px - cx) * math.sin(a) + (py - cy) * math.cos(a))
    ox, oy = x - (cx - box / 2), y - (cy - box / 2)                 # ex coords -> panel, zoomed on the field
    s = [f'<clipPath id="{clip_id}"><rect x="{x}" y="{y}" width="{box}" height="{box}" rx="3"/></clipPath>',
         f'<rect x="{x}" y="{y}" width="{box}" height="{box}" fill="{IMG_BG}" rx="3"/>',
         f'<g clip-path="url(#{clip_id})" style="isolation: isolate;">',
         blobs([(ox + px, oy + py) for px, py in ex_pts], CYAN_C, pid),
         '<g style="mix-blend-mode: screen;">',
         blobs([(ox + qx, oy + qy) for qx, qy in (rot(px, py) for px, py in iv_pts)], MAGENTA_C, pid),
         '</g></g>',
         f'<rect x="{x}" y="{y}" width="{box}" height="{box}" fill="none" stroke="{INK}" stroke-width="3" rx="3"/>']
    return "".join(s)


def cartoon(kind):
    pid = "cc" if kind == "cells" else "pn"
    cells = kind == "cells"
    # steps per row: cells = placement, maps, sum; patches = mocks, raw maps, shifted maps, sum, overlay
    NSTEP = 3 if cells else 5
    rng = np.random.default_rng(11 if cells else 5)
    ngrid = 2 if cells else 3
    npc = ngrid * ngrid
    size = 170
    ex_pts = [tuple(p) for p in rng.uniform(10, size - 10, (75, 2))]
    field = (size / 2, size / 2, 52)
    cx, cy, half = field
    if not cells:
        # in-vivo mock: the ex-vivo cells inside the field, a few missing, a few extra, slightly jittered
        mrng = np.random.default_rng(77)
        inside = [(px, py) for px, py in ex_pts if abs(px - cx) < half - 3 and abs(py - cy) < half - 3]
        iv_pts = [(px + mrng.normal(0, 1.0), py + mrng.normal(0, 1.0)) for px, py in inside if mrng.random() < 0.85]
        iv_pts += [tuple(cx - half + 6 + mrng.uniform(0, 2 * half - 12, 2)) for _ in range(3)]
    # layout (x positions): cells = placement | maps | sum ; patches = in vivo, ex vivo | maps | sum | overlay
    if cells:
        L = dict(view="-52 36 825 512", a1=(195, 245), x0=262, a2=(525, 575), comb=585, right=720, note_x=380)
    else:
        # in vivo (x 10-114, up to 146 wide when rotated) | ex vivo 154-324 | maps | sum | overlay
        L = dict(view="-24 36 984 512", ex=154, a1=(334, 370), x0=380, a2=(570, 610), comb=620, a3=(758, 798), ov=808,
                 right=940, note_x=471)
    out = [f'<svg viewBox="{L["view"]}" width="100%" xmlns="http://www.w3.org/2000/svg" style="overflow: visible;">',
           defs(pid)]

    rows = [("correct parameter set", 0, 60, True), ("incorrect parameter set", 40, 300, False)]   # correct first
    good_peak = (0.58, 0.42)
    for r, (label, angle, y, good) in enumerate(rows):
        f0 = 1 + NSTEP * r
        k_seed = 1 if good else 0                                  # seeds follow the row, not its position
        prng = np.random.default_rng(100 + k_seed)
        # 1. placement (cells) / the two images being compared (patches)
        inner = text(10, y + 4, label, 17, INK, "start", "bold")
        if cells:
            inner += placement(10, y + 14, size, ex_pts, field, angle, pid, kind, ngrid)
        else:
            inner += patch_mocks(10, L["ex"], y, size, ex_pts, iv_pts, field, angle, pid, f"{pid}-ivclip{r}")
        out.append(f'<g class="fragment" data-fragment-index="{f0}">{inner}</g>')
        # 2. per-piece maps with values
        inner = arrow(L["a1"][0], y + 100, L["a1"][1], y + 100, pid)
        x0 = L["x0"]
        if cells:
            msz, gap, y0 = 74, 24, y + 4
            vals = Z_TRUE if good else Z_WRONG
        else:
            msz, gap, y0 = 54, 10, y + 12
            vals = [None] * npc
        peaks, aligned = [], []
        for i in range(npc):
            gx, gy = i % ngrid, i // ngrid
            mx, my = x0 + gx * (msz + (gap + 40 if cells else 10)), y0 + gy * (msz + gap)
            if good:
                pk = (good_peak[0] + prng.normal(0, 0.03), good_peak[1] + prng.normal(0, 0.03))
                strength = 0.85 if vals[i] is None else min(1, vals[i] / 14)
            else:
                pk = tuple(prng.uniform(0.15, 0.85, 2))
                strength = 0.3 if vals[i] is None else vals[i] / 14
            peaks.append(pk)
            col = PIECE[i % 4] if cells else PATCH9[i]
            if cells:
                inner += heatmap(mx, my, msz, [(pk[0], pk[1], strength)], pid, prng, border=col, mark=pk, noise=3)
            else:
                # raw map: the peak sits where this patch sits, i.e. the shared spot plus the patch's offset
                off = ((gx - 1) * 0.26, (gy - 1) * 0.26)
                raw = (min(0.88, max(0.12, pk[0] + off[0])), min(0.88, max(0.12, pk[1] + off[1])))
                nrng = np.random.default_rng(1000 + 10 * k_seed + i)
                inner += heatmap(mx, my, msz, [(raw[0], raw[1], strength)], pid, nrng, border=col, mark=raw, noise=3)
                aligned.append(heatmap(mx, my, msz, [(pk[0], pk[1], strength)], pid, np.random.default_rng(1000 + 10 * k_seed + i),
                                       border=col, mark=pk, noise=3)
                               + f'<circle cx="{mx + raw[0] * msz:.1f}" cy="{my + raw[1] * msz:.1f}" r="{msz * 0.12:.1f}" '
                                 f'fill="none" stroke="white" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="2 2"/>'
                               + f'<line x1="{mx + raw[0] * msz:.1f}" y1="{my + raw[1] * msz:.1f}" x2="{mx + pk[0] * msz:.1f}" '
                                 f'y2="{my + pk[1] * msz:.1f}" stroke="#7fe3f5" stroke-width="1.6" marker-end="url(#{pid}-arrw)"/>')
            if vals[i] is not None:
                inner += text(mx + msz / 2, my + msz + 17, f"{vals[i]:.1f}", 15, INK)
        if cells and good:
            inner += text(L["note_x"], y + 214, "4 of the 12 pieces shown (3 depth bands × 2 × 2)", 14, MUTED)
        if cells:
            out.append(f'<g class="fragment" data-fragment-index="{f0 + 1}">{inner}</g>')
        else:
            # raw maps appear, then give way to the same maps shifted to the field centre
            out.append(f'<g class="fragment fade-out" data-fragment-index="{f0 + 2}">'
                       f'<g class="fragment" data-fragment-index="{f0 + 1}">{inner}</g></g>')
            out.append(f'<g class="fragment" data-fragment-index="{f0 + 2}">'
                       + arrow(L["a1"][0], y + 100, L["a1"][1], y + 100, pid)
                       + "".join(aligned) + "</g>")
            f0 += 1
        # 3. combined map
        cx0, csz = L["comb"], 130
        inner = arrow(L["a2"][0], y + 100, L["a2"][1], y + 100, pid)
        if good:
            comb = [(good_peak[0], good_peak[1], 1.0)]
        else:
            comb = [(px, py, 0.18) for px, py in peaks]
        inner += heatmap(cx0, y + 35, csz, comb, pid, prng, border=INK, noise=5 if not good else 3,
                         mark=good_peak if good else None)
        out.append(f'<g class="fragment" data-fragment-index="{f0 + 2}">{inner}</g>')
        # 4. (patches) the two images overlaid at this parameter set
        if not cells:
            inner = arrow(L["a3"][0], y + 100, L["a3"][1], y + 100, pid)
            inner += patch_overlay(L["ov"], y + 35, 130, ex_pts, iv_pts, field, angle, pid, f"{pid}-clip{r}")
            out.append(f'<g class="fragment" data-fragment-index="{f0 + 3}">{inner}</g>')
    out.append("</svg>")
    return "\n".join(out)


def intro():
    """One piece tried at three positions over the ex-vivo cells, then the full map of every position.
    Match counts and the map are computed from the cartoon geometry itself (cells within 6 px)."""
    pid = "in"
    rng = np.random.default_rng(21)
    T, tx, ty = 360, 20, 50                                         # tissue square
    ex = rng.uniform(8, T - 8, (135, 2))
    P = 96                                                          # piece side
    n = 13                                                          # lattice of positions (top-left corners)
    step = (T - P) / (n - 1)
    lat = [(i * step, j * step) for j in range(n) for i in range(n)]
    # true position: the lattice point whose window holds 7-9 ex cells
    cands = [(i, j) for j in range(2, n - 2) for i in range(2, n - 2)]
    def inside(ox, oy):
        return ex[(ex[:, 0] > ox + 6) & (ex[:, 0] < ox + P - 6) & (ex[:, 1] > oy + 6) & (ex[:, 1] < oy + P - 6)]
    ti, tj = min(cands, key=lambda c: abs(len(inside(c[0] * step, c[1] * step)) - 8))
    T0 = (ti * step, tj * step)
    piece = inside(*T0) - np.array(T0)                              # in-vivo cells, relative to the piece corner
    def matches(ox, oy):
        q = piece + np.array([ox, oy])
        d = np.sqrt(((q[:, None, :] - ex[None]) ** 2).sum(-1)).min(1)
        return int((d < 6).sum())
    grid = np.array([[matches(i * step, j * step) for i in range(n)] for j in range(n)], float)
    # two wrong positions with a chance match or two
    wrong = sorted([(i, j) for j in range(n) for i in range(n) if abs(i - ti) + abs(j - tj) > 5 and 1 <= grid[j, i] <= 2],
                   key=lambda c: (c[0] - 2) ** 2 + (c[1] - 9) ** 2)
    A = wrong[0]
    apart = lambda c, d: abs(c[0] - d[0]) * step > P + 10 or abs(c[1] - d[1]) * step > P + 10   # windows do not overlap
    B = min([c for c in wrong if apart(c, A) and apart(c, (ti, tj))], key=lambda c: (c[0] - 10) ** 2 + (c[1] - 2) ** 2)
    out = [f'<svg viewBox="0 0 1000 520" width="100%" xmlns="http://www.w3.org/2000/svg" style="overflow: visible;">', defs(pid)]
    out.append(f'<rect x="{tx}" y="{ty}" width="{T}" height="{T}" fill="#f6f6f4" stroke="{GRID}" rx="4"/>')
    for x, y in ex:
        out.append(f'<circle cx="{tx + x:.1f}" cy="{ty + y:.1f}" r="5.5" fill="#9a9a9a"/>')
    # map panel
    mx, my, M = 610, ty, T
    cell = M / n
    out.append(f'<rect x="{mx}" y="{my}" width="{M}" height="{M}" fill="#15161a" rx="4"/>')
    for k in range(1, n):
        out.append(f'<line x1="{mx + k * cell:.1f}" y1="{my}" x2="{mx + k * cell:.1f}" y2="{my + M}" stroke="#2a2b30"/>')
        out.append(f'<line x1="{mx}" y1="{my + k * cell:.1f}" x2="{mx + M}" y2="{my + k * cell:.1f}" stroke="#2a2b30"/>')
    gmax = grid.max()

    def heat(v):
        f = v / gmax
        r, g, b = int(40 + 215 * min(1, f * 1.4)), int(30 + 200 * f ** 1.3), int(20 + 60 * f ** 3)
        return f"rgb({r},{g},{b})"

    def try_at(c, frag, label):
        ox, oy = c[0] * step, c[1] * step
        k = matches(ox, oy)
        g = [f'<rect x="{tx + ox:.1f}" y="{ty + oy:.1f}" width="{P}" height="{P}" fill="white" fill-opacity="0.35" '
             f'stroke="{INK}" stroke-width="2" stroke-dasharray="5 3"/>']
        for x, y in piece:
            q = np.array([ox + x, oy + y])
            hit = np.sqrt(((ex - q) ** 2).sum(1)).min() < 6
            g.append(f'<circle cx="{tx + q[0]:.1f}" cy="{ty + q[1]:.1f}" r="8" fill="{"#03A062" if hit else "none"}" '
                     f'fill-opacity="0.35" stroke="{"#03A062" if hit else PIECE[1]}" stroke-width="2.6"/>')
        g.append(text(tx + ox + P / 2, ty + oy - 9, f"match {k}/{len(piece)}", 17, INK, weight="bold"))
        sq = (mx + c[0] * cell, my + c[1] * cell)
        g.append(f'<rect x="{sq[0]:.1f}" y="{sq[1]:.1f}" width="{cell:.1f}" height="{cell:.1f}" fill="{heat(k)}" '
                 f'stroke="white" stroke-width="2"/>')
        g.append(f'<path d="M{tx + ox + P:.1f},{ty + oy + P / 2:.1f} C{(tx + ox + P + sq[0]) / 2:.1f},{ty + oy + P / 2 - 40:.1f} '
                 f'{(tx + ox + P + sq[0]) / 2:.1f},{sq[1] + cell / 2 - 40:.1f} {sq[0] - 2:.1f},{sq[1] + cell / 2:.1f}" '
                 f'fill="none" stroke="{MUTED}" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#{pid}-arr)"/>')
        stay = g.pop(-2)                                            # the map square stays once filled
        tissue = f'<g class="fragment" data-fragment-index="{frag}">{"".join(g)}</g>'
        if frag < 3:
            tissue = f'<g class="fragment fade-out" data-fragment-index="{frag + 1}">{tissue}</g>'
        return tissue + f'<g class="fragment" data-fragment-index="{frag}">{stay}</g>'

    # each tried position replaces the previous one on the tissue: fade-out on the next fragment
    for k, c in enumerate([A, B, (ti, tj)], start=1):
        out.append(try_at(c, k, ""))
    # full map
    full = []
    for j in range(n):
        for i in range(n):
            full.append(f'<rect x="{mx + i * cell:.1f}" y="{my + j * cell:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                        f'fill="{heat(grid[j, i])}"/>')
    full.append(f'<rect x="{mx + ti * cell:.1f}" y="{my + tj * cell:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                f'fill="none" stroke="white" stroke-width="2.5"/>')
    out.append(f'<g class="fragment" data-fragment-index="4">{"".join(full)}</g>')
    out.append("</svg>")
    return "\n".join(out), dict(A=int(grid[A[1], A[0]]), B=int(grid[B[1], B[0]]), true=int(grid[tj, ti]), n=len(piece))



def verifier():
    """Verifier cartoon, rotation axis. Each placement (the candidate, and copies moved sideways) has its own score
    vs rotation curve; the 2-degree search grid sampled the candidate's narrow peak slightly off its top, and fine-tuning
    climbs to the summit. Wrong placements fine-tune the same way but only reach their best low bump.
    Real numbers: 697L package run (derivatives/neuromics_solved/697L_register/reference.json): CellFFT #0 28.7 vs best
    valid null 4.08 -> 7.0x pass; CellFFT #1 3.48 vs 4.22 -> 0.83x fail. Curves and the size of each climb are
    illustrative; fine-tuning in the package also adjusts shift, tilt, scale and depth."""
    pid = "vf"
    rots = np.arange(-10, 10.01, 0.05)
    grid = np.arange(-10, 10.01, 2.0)

    def bumps(seed, top, at):
        """Low bumps away from 0, one bump of height `top` at `at` (the one fine-tuning reaches from 0), a dip at 0."""
        r = np.random.default_rng(seed)
        c = np.arange(-11, 11, 2.6) + r.uniform(-0.5, 0.5, len(np.arange(-11, 11, 2.6)))
        c = c[np.abs(c) > abs(at) + 1.2]
        y = np.full_like(rots, 1.5)
        for ci, ai in zip(c, r.uniform(1.8, min(3.0, 0.75 * top), len(c))):
            y = np.maximum(y, ai * np.exp(-(rots - ci) ** 2 / (2 * 0.7 ** 2)))
        return np.maximum(y, top * np.exp(-(rots - at) ** 2 / (2 * 1.6 ** 2)))   # 0 sits on this bump's flank

    def climb(y, i):
        while True:
            j = i + (1 if i + 1 < len(y) and y[i + 1] > y[i] else -1 if i > 0 and y[i - 1] > y[i] else 0)
            if j == i:
                return i
            i = j

    # content spans x 0-800 now the verdict column is gone: shift the view so it sits centred
    out = [f'<svg viewBox="-100 30 1000 570" width="100%" xmlns="http://www.w3.org/2000/svg" style="overflow: visible;">',
           defs(pid)]
    labels = ["candidate", "control, +60 µm", "control, +150 µm", "control, +400 µm"]
    rows = [(True, 36), (False, 306)]
    for r, (true, y0) in enumerate(rows):
        f0 = 1 + 4 * r
        if true:
            cand = np.maximum(bumps(21, 2.6, 6.0), 28.7 * np.exp(-(rots - 1.0) ** 2 / (2 * 0.9 ** 2)))
            curves = [cand, bumps(22, 3.4, -1.8), bumps(23, 4.08, 2.2), bumps(24, 3.6, -1.6)]
        else:
            curves = [bumps(31, 3.48, 1.0), bumps(32, 4.22, -2.0), bumps(33, 3.7, 1.9), bumps(34, 3.3, -1.6)]
        ymax, tf = 30.0, np.sqrt                              # one scale for every panel: sqrt keeps small bumps visible
        X0, W, gap = 140, 330, 8
        hs = [70, 32, 32, 32]
        px = lambda d: X0 + (d + 10) / 20 * W
        g = ""
        climbs, finals = [], []
        top_y = y0 + 22 - gap
        for k, y in enumerate(curves):
            top_y += (hs[k - 1] if k else 0) + gap
            h = hs[k]
            py = lambda v, t=top_y, h=h: t + h - tf(v) / tf(ymax) * h
            col = "#4178f3" if k == 0 else ORANGE
            g += f'<rect x="{X0}" y="{top_y}" width="{W}" height="{h}" fill="#f6f6f4" stroke="{GRID}" rx="3"/>'
            pts = " ".join(f"{px(d):.1f},{py(v):.1f}" for d, v in zip(rots[::2], y[::2]))
            g += f'<polyline points="{pts}" fill="none" stroke="#5b5b5b" stroke-width="1.4"/>'
            g += text(X0 - 26, top_y + h / 2 + 5, labels[k], 14, col, "end", "bold" if k == 0 else "normal")  # "score" sits between
            gv = np.interp(grid, rots, y)
            if k == 0:                                       # the search grid's samples on the candidate curve
                for d, v in zip(grid, gv):
                    g += f'<circle cx="{px(d):.1f}" cy="{py(v):.1f}" r="3" fill="#9a9a9a"/>'
            i0 = int(np.argmin(np.abs(rots - (grid[np.argmax(gv)] if k == 0 else 0.0))))
            j = climb(y, i0)
            if k == 0 and true:
                g += text(px(rots[i0]) - 10, py(y[i0]) + 5, "best grid point", 13, "#4178f3", "end")
            g += f'<circle cx="{px(rots[i0]):.1f}" cy="{py(y[i0]):.1f}" r="5.5" fill="{col}"/>'
            climbs.append("" if j == i0 else f'<line x1="{px(rots[i0]):.1f}" y1="{py(y[i0]):.1f}" x2="{px(rots[j]):.1f}" y2="{py(y[j]) + 2:.1f}" '
                          f'stroke="{col}" stroke-width="2.2" marker-end="url(#{pid}-arr)"/>'
                          f'<circle cx="{px(rots[j]):.1f}" cy="{py(y[j]):.1f}" r="5.5" fill="{col}" stroke="white" stroke-width="1.5"/>')
            finals.append(float(y[j]))
        last = top_y + hs[-1]
        for d in (-10, -5, 0, 5, 10):
            g += text(px(d), last + 16, f"{d:+d}°" if d else "0°", 12.5, MUTED)
        # axis labels: x = rotation under the ticks, y = score up the left edge (one shared scale for all strips)
        g += text(X0 + W / 2, last + 31, "rotation", 13.5, INK)
        ymid = (y0 + 22 + last) / 2
        g += (f'<text x="0" y="0" font-size="13.5" fill="{INK}" text-anchor="middle" style="font-family: inherit;" '
              f'transform="translate({X0 - 6} {ymid:.1f}) rotate(-90)">score</text>')
        if true:
            g += text(X0 + W, y0 + 14, "grey dots: the 2° search grid", 12.5, MUTED, "end")
        out.append(f'<g class="fragment" data-fragment-index="{f0}">{g}</g>')
        out.append(f'<g class="fragment" data-fragment-index="{f0 + 1}">{climbs[0]}</g>')
        out.append(f'<g class="fragment" data-fragment-index="{f0 + 2}">{"".join(climbs[1:])}</g>')
        # compare: histogram of every valid control's refined score, candidate marked (real 697L scores)
        hit_v, nulls = null_scores(28.68 if true else 3.48)
        best = float(nulls.max())
        cx0, cw, base = 560, 200, y0 + 150
        xmax, bw = 31.0, 1.0  # same axis in both rows so the gap (or its absence) reads directly
        sx_ = lambda v: cx0 + v / xmax * cw
        edges = np.arange(0, xmax + bw, bw)
        counts, _ = np.histogram(nulls, edges)
        hh = 90 / max(counts.max(), 1)
        g = ""
        for c, e0 in zip(counts, edges[:-1]):
            if c:
                g += (f'<rect x="{sx_(e0) + 0.5:.1f}" y="{base - c * hh:.1f}" width="{sx_(e0 + bw) - sx_(e0) - 1:.1f}" '
                      f'height="{c * hh:.1f}" fill="{ORANGE}" opacity="0.85"/>')
        g += f'<line x1="{cx0}" y1="{base}" x2="{cx0 + cw}" y2="{base}" stroke="{MUTED}" stroke-width="1.5"/>'
        for t in (0, 10, 20, 30):
            g += text(sx_(t), base + 16, f"{t}", 12.5, MUTED)
        g += text(cx0 + cw / 2, base + 33, "score", 13.5, INK)
        g += (f'<text x="0" y="0" font-size="13.5" fill="{INK}" text-anchor="middle" style="font-family: inherit;" '
              f'transform="translate({cx0 - 14} {base - 45}) rotate(-90)">controls</text>')
        g += f'<line x1="{sx_(best):.1f}" y1="{base - 105}" x2="{sx_(best):.1f}" y2="{base}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="4 3"/>'
        g += text(sx_(best) + 6, base - 108, f"best control: {best:.1f}", 14, ORANGE, "start")
        g += f'<path d="M{sx_(hit_v):.1f},{base - 24} l9,12 l-9,12 l-9,-12 z" fill="#4178f3"/>'
        g += text(sx_(hit_v) + (0 if true else 14), base - 34 if true else base - 8,
                  f"candidate: {hit_v:.1f}", 14, "#4178f3", "middle" if true else "start", "bold")
        out.append(f'<g class="fragment" data-fragment-index="{f0 + 3}">{g}</g>')
    out.append("</svg>")
    return "\n".join(out)


def search_overview():
    """High-level stand-in for the CellFFT / PatchNCC explanation, built up step by step:
    1. the in-vivo field, inverted (180 deg) as acquired;
    2. it turns to one parameter set and is scored against the ex-vivo image -> score map;
    3. the cube of score maps appears and the map goes into its tile;
    4. a second parameter set (the right one, 10 deg off upright) -> a map with a strong peak -> another tile;
    5. the rest of the cube (rotation x scale x depth) fills in; 6. priors restrict the search (dashed region);
    7. ranked candidates; 8. the top hit highlighted (orange, in the cube and the list).
    The in-vivo rotation is animated with CSS on two "custom" fragments (no opacity change).
    The in-vivo image is shown beside the ex-vivo one, never on top of it.
    Candidate bar lengths: real 697L CellFFT proposer scores."""
    pid = "so"
    rng = np.random.default_rng(7)
    HIT = ORANGE
    RAW = 180                                          # in-vivo field as imaged: inverted relative to ex vivo
    TILT = 145                                         # display angle for the first (wrong) parameter set
    TRUE = 10                                          # display angle for the right parameter set: not cardinal
    out = [f'<svg viewBox="0 20 1000 420" width="100%" xmlns="http://www.w3.org/2000/svg" style="overflow: visible;">',
           defs(pid),
           '<style>'
           '.reveal .slides section .fragment.custom.so-tilt, .reveal .slides section .fragment.custom.so-untilt'
           '{opacity: 1; visibility: inherit;}'
           f'.so-body {{transition: transform 0.9s ease; transform: rotate({RAW}deg);}}'
           f'.so-tilt.visible .so-body {{transform: rotate({TILT}deg);}}'
           f'.so-tilt.visible .so-untilt.visible .so-body {{transform: rotate({TRUE}deg);}}'
           '</style>']
    frag = lambda k, body, cls="fragment": f'<g class="{cls}" data-fragment-index="{k}">{body}</g>'
    # ex-vivo image (cyan) with a dense clump
    ex_x, ex_y, ex_w, ex_h = 10, 80, 180, 180
    tx0, ty0, tw = ex_x + 0.22 * ex_w, ex_y + 0.52 * ex_h, 0.3 * ex_w      # where the in-vivo field truly sits
    g = f'<rect x="{ex_x}" y="{ex_y}" width="{ex_w}" height="{ex_h}" fill="{IMG_BG}" rx="4"/>'
    ex_pts = [(ex_x + 10 + rng.uniform(0, ex_w - 20), ex_y + 10 + rng.uniform(0, ex_h - 20)) for _ in range(55)]
    ex_pts += [(ex_x + 0.76 * ex_w + rng.normal(0, 14), ex_y + 0.26 * ex_h + rng.normal(0, 14)) for _ in range(32)]
    ex_pts += [(tx0 + rng.uniform(4, tw - 4), ty0 + rng.uniform(4, tw - 4)) for _ in range(7)]
    ex_pts = [(x, y) for x, y in ex_pts if ex_x + 5 < x < ex_x + ex_w - 5 and ex_y + 5 < y < ex_y + ex_h - 5]
    g += blobs(ex_pts, CYAN_C, pid, r=4, opacity=0.85)
    g += text(ex_x + ex_w / 2, ex_y + ex_h + 26, "ex vivo", 16, MUTED)
    out.append(g)

    # in-vivo field beside the ex-vivo image: the cells of the true window, transformed by each parameter set
    iw = 72
    ix, iy = ex_x + ex_w + 14, ex_y + ex_h / 2 - iw / 2
    iv_rel = [((x - tx0) / tw, (y - ty0) / tw) for x, y in ex_pts if tx0 < x < tx0 + tw and ty0 < y < ty0 + tw]
    # counter-rotate the cells by TRUE so that the right parameter set (displayed at TRUE deg) matches ex vivo
    c_, s_ = np.cos(np.radians(-TRUE)), np.sin(np.radians(-TRUE))
    iv_rel = [(0.5 + c_ * (fx - 0.5) - s_ * (fy - 0.5), 0.5 + s_ * (fx - 0.5) + c_ * (fy - 0.5)) for fx, fy in iv_rel]
    iv_rel = [(fx, fy) for fx, fy in iv_rel if 0 <= fx <= 1 and 0 <= fy <= 1]

    # one in-vivo image: inverted as imaged (1), turned to parameter set 1 (2), to parameter set 2, 10 deg off upright (4)
    cx, cy = ix + iw / 2, iy + iw / 2
    body = f'<rect x="{ix}" y="{iy}" width="{iw}" height="{iw}" fill="{IMG_BG}" rx="3"/>'
    body += "".join(f'<circle cx="{ix + 6 + fx * (iw - 12):.1f}" cy="{iy + 6 + fy * (iw - 12):.1f}" r="4" '
                    f'fill="{MAGENTA_C}" filter="url(#{pid}-blur)"/>' for fx, fy in iv_rel)
    body = (f'<g class="fragment custom so-tilt" data-fragment-index="2">'
            f'<g class="fragment custom so-untilt" data-fragment-index="4">'
            f'<g class="so-body" style="transform-origin: {cx:.1f}px {cy:.1f}px;">{body}</g></g></g>')
    out.append(frag(1, body + text(cx, ex_y + ex_h + 26, "in vivo", 16, MUTED)))

    # cube of score maps, shown from the first score on; tiles filled step by step (back layers first)
    fx0, fy0, ts, gap, n, L, ddx, ddy = 570, 128, 32, 4, 4, 4, 17, -15
    face = n * ts + (n - 1) * gap
    org = lambda l: (fx0 + l * ddx, fy0 + l * ddy)
    tile = lambda l, c, r: (org(l)[0] + c * (ts + gap), org(l)[1] + r * (ts + gap))
    A, B = (0, 2), (2, 1)                            # front-layer tiles of the two worked parameter sets (B = truth)
    for l in range(L - 1, -1, -1):
        ox, oy = org(l)
        g = f'<rect x="{ox - 3}" y="{oy - 3}" width="{face + 6}" height="{face + 6}" fill="white" stroke="{GRID}" rx="3"/>'
        fill = ""
        for r in range(n):
            for c in range(n):
                x, y = tile(l, c, r)
                g += f'<rect x="{x}" y="{y}" width="{ts}" height="{ts}" fill="#ececea" stroke="{GRID}" rx="3"/>'
                if l == 0 and (c, r) in (A, B):
                    continue
                pk = [(rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7), rng.uniform(0.05, 0.3))]
                fill += heatmap(x, y, ts, pk, pid, rng, noise=1)
        out.append(frag(3, g))
        out.append(frag(5, fill))
    g = text(fx0 + face / 2, fy0 + face + 22, "rotation", 15, MUTED)
    g += (f'<text x="0" y="0" font-size="15" fill="{MUTED}" text-anchor="middle" style="font-family: inherit;" '
          f'transform="translate({fx0 - 10} {fy0 + face / 2}) rotate(-90)">scale</text>')
    ang = math.degrees(math.atan2(ddy, ddx))
    dxm, dym = fx0 + face + 3 + (L - 1) * ddx / 2 + 12, fy0 + face + (L - 1) * ddy / 2 + 6
    g += (f'<text x="0" y="0" font-size="15" fill="{MUTED}" text-anchor="middle" style="font-family: inherit;" '
          f'transform="translate({dxm:.1f} {dym:.1f}) rotate({ang:.1f})">depth</text>')
    out.append(frag(3, g))

    # scoring: the two scores turn the pair into a map of every translation
    mx, my, ms = 385, 105, 130
    g = f'<line x1="{ix + iw + 12}" y1="170" x2="{mx - 10}" y2="170" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#{pid}-arr)"/>'
    g += text((ix + iw + mx) / 2 + 1, 160, "PatchNCC", 15, INK, "middle", "bold")
    g += text((ix + iw + mx) / 2 + 1, 192, "CellFFT", 15, INK, "middle", "bold")
    out.append(frag(2, g))
    truth_f = ((tx0 + tw / 2 - ex_x) / ex_w, (ty0 + tw / 2 - ex_y) / ex_h)
    # parameter set 1: label + map at 2, arc + tile at 3 (with the grid), all but the tile leave at 4;
    # parameter set 2: label + map + arc + tile at 4, its arc leaves when the cube fills (5)
    for k, (label, peak, tl) in enumerate([("parameter set 1", (0.3, 0.3, 0.3), A),
                                           ("parameter set 2", (*truth_f, 1.0), B)]):
        g = text(cx, ex_y + ex_h + 46, label, 14, MAGENTA_C)
        g += heatmap(mx, my, ms, [peak], pid, np.random.default_rng(11 + k), noise=5)
        tx, ty = tile(0, *tl)
        arc = (f'<path d="M{mx + ms + 4},{my + ms / 2} Q{(mx + ms + tx) / 2 + 10:.0f},{min(my, ty) - 30:.0f} '
               f'{tx + ts / 2:.1f},{ty - 3:.1f}" fill="none" stroke="{MUTED}" stroke-width="2" stroke-dasharray="5 4" '
               f'marker-end="url(#{pid}-arr)"/>')
        tile_map = heatmap(tx, ty, ts, [(0.55, 0.45, peak[2])], pid, np.random.default_rng(21 + k), noise=1)
        if k == 0:
            out.append(frag(4, frag(2, g), "fragment fade-out"))
            out.append(frag(4, frag(3, arc), "fragment fade-out"))
            out.append(frag(3, tile_map))
        else:
            out.append(frag(4, g))
            out.append(frag(5, frag(4, arc), "fragment fade-out"))
            out.append(frag(4, tile_map))
    # priors: a restricted region of parameter space (2D outline on the front face)
    px0, py0 = tile(0, 1, 0)[0] - 5, tile(0, 1, 0)[1] - 5
    pw = ph = 3 * ts + 2 * gap + 10
    g = (f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#5aaeff" fill-opacity="0.2" '
         f'stroke="#5aaeff" stroke-width="3.5" stroke-dasharray="7 4" rx="4"/>')
    g += text(fx0 + face / 2 + (L - 1) * ddx / 2, org(L - 1)[1] - 12, "or restricted by priors", 15, "#4178f3")
    out.append(frag(6, g))
    # ranked candidates
    hits = [70.3, 47.4, 46.6, 46.2, 46.2]
    bx, by, bw = 850, 112, 130
    g = f'<line x1="772" y1="185" x2="808" y2="185" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#{pid}-arr)"/>'
    for k, v in enumerate(hits):
        y = by + k * 30
        g += text(bx - 6, y + 14, f"#{k + 1}", 14, MUTED, "end")
        g += f'<rect x="{bx + 6}" y="{y}" width="{bw * v / hits[0]:.1f}" height="20" fill="#b9b9b9" rx="3"/>'
    g += text(bx + 6 + bw / 2, ex_y + ex_h + 26, "candidates", 16, MUTED)
    out.append(frag(7, g))
    # the top hit: same colour in the cube and the list
    tx, ty = tile(0, *B)
    g = f'<rect x="{tx}" y="{ty}" width="{ts}" height="{ts}" fill="none" stroke="{HIT}" stroke-width="3" rx="3"/>'
    g += f'<rect x="{bx + 6}" y="{by}" width="{bw}" height="20" fill="{HIT}" rx="3"/>'
    g += f'<rect x="{bx - 30}" y="{by - 2}" width="30" height="22" fill="white"/>' + text(bx - 6, by + 14, "#1", 14, HIT, "end", "bold")
    out.append(frag(8, g))
    out.append("</svg>")
    return "\n".join(out)


def main():
    scratch = Path("/tmp/claude-1001/-home-igor-NIU-dev-slides-functional-imaging-gibdp/"
                   "f4de3585-9159-4c5b-a105-8408838ed244/scratchpad/cartoons")
    scratch.mkdir(parents=True, exist_ok=True)
    isvg, info = intro()
    print("intro matches", info)
    for kind, name in (("intro", "intro"), ("cells", "cellfft"), ("patch", "patchncc"), ("verifier", "verifier"),
                       ("search", "search")):
        svg = (isvg if kind == "intro" else verifier() if kind == "verifier" else search_overview() if kind == "search"
               else cartoon(kind))
        # each cartoon lives in its own file, pulled into the slide with a project-root include
        # ({{< include /slides/cartoons/_NAME.qmd >}}; reveal fragments need the SVG inline, so not an <img>)
        qmd = HERE / "slides" / "functional-neuromics.qmd"
        inc = f"{{{{< include /slides/cartoons/_{name}.qmd >}}}}"
        if inc not in qmd.read_text():  # slide removed from the deck (e.g. 3D Cell FFT)
            print("no include for", name, "- skipped")
            continue
        (HERE / "slides" / "cartoons" / f"_{name}.qmd").write_text("```{=html}\n" + svg + "\n```\n")
        for k in range(0, 12):  # static previews: fragments <= k visible
            css = ("<style>body{margin:0;font-family:Barlow,sans-serif;background:white} .fragment{opacity:0}"
                   + "".join(f'.fragment[data-fragment-index="{i}"]{{opacity:1}}' for i in range(1, k + 1))
                   + ".fragment.fade-out{opacity:1}"
                   + "".join(f'.fragment.fade-out[data-fragment-index="{i}"]{{opacity:0}}' for i in range(1, k + 1))
                   + ":root{--r-link-color:#3574AE}</style>")
            (scratch / f"{name}_step{k}.html").write_text(
                f"<html><head><link href='https://fonts.googleapis.com/css2?family=Barlow' rel='stylesheet'>{css}</head>"
                f"<body><div style='width:1000px'>{svg}</div></body></html>")
        print("wrote", name)


if __name__ == "__main__":
    main()
