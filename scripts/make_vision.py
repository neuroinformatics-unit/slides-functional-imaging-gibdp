"""Closing-slide diagram: in-vivo imaging -> fixed brain -> (slab: HCR fluidics, registration | rest: STPT, atlas)
-> a table of recorded cells (in-vivo position, gene expression); atlas route and region column as later steps.

Slab route uses the 697L figures made by make_figures.py; the rest-of-brain route uses BrainGlobe course images
(img/fn_src_*.png, copied from course-whole-brain-microscopy-analysis). Output: img/fn_vision.png.

    ~/.venvs/in-vivo-data/bin/python scripts/make_vision.py [DATA_ROOT]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/run/media/igor/77FF-B827/in-vivo-data")
IMG = Path(__file__).resolve().parents[1] / "img"
INK, MUTED, BLUE, ORANGE = "#1E1E1E", "#6b6b6b", "#4178f3", "#EE9040"
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "savefig.dpi": 160})

ov = np.load(ROOT / "derivatives/alignment_697L/cache/overview.npy", mmap_mode="r")
mip = np.asarray(ov[:, 1]).max(0).astype(np.float32)
lo, hi = np.percentile(mip, [1, 99.9]); brain = np.clip((mip - lo) / (hi - lo), 0, 1) ** 0.6
OV_OFF, BOX = (1144, 590), 375                                    # 20x stitch in 4x px (see make_figures.py)

logo = Image.open(IMG / "fn_src_bglogo.png")
week = Image.open(IMG / "fn_fluidics_week.png")                  # grant Fig. 5B: 4 rounds across one week
both = Image.open(IMG / "fn_fused_both.png").convert("RGB")       # make_fused.py: ex vivo + HCR + in vivo overlay
_a = np.asarray(both, dtype=np.float32) / 255
_m = (_a[..., 0] > 0.5) & (_a[..., 2] > 0.5) & (_a[..., 1] < 0.6)  # magenta: the in-vivo footprint
_cy, _cx = [int(np.median(v)) for v in np.nonzero(_m)]
_h = int(0.21 * both.size[0])                                     # half-side: stays inside the footprint
reg = both.crop((_cx - _h, _cy - _h, _cx + _h, _cy + _h))         # square inside the in-vivo footprint
vol = Image.open(IMG / "fn_fov_invivo_vol.png")                   # make_fov_zoom.py
w, h = vol.size; vol = vol.crop((0, 0, int(w * 0.84), h))         # drop the depth label
atl = Image.open(IMG / "fn_src_brainreg.png").convert("RGB"); w, h = atl.size
atl = atl.crop((int(w * 0.475), 0, int(w * 0.81), int(h * 0.48)))  # Allen atlas overlay

# output table: real in-vivo positions of matched 697L cells near the plane shown; expression values illustrative
UM_XY, UM_Z = 0.7714, 0.842                                       # fit: ex um per in-vivo px, per slice
corr = np.genfromtxt(ROOT / "derivatives/alignment_697L/v/correspondence_final.csv", delimiter=",", names=True)
near = corr[[int(np.argmin(np.abs(corr["iv_slice"] - s_))) for s_ in (60, 110, 160, 210, 250, 300)]]  # spread in depth
GENES = ["Pvalb", "Sst", "Vip", "Lamp5", "Sncg"]
rng = np.random.default_rng(3)
expr = rng.uniform(0, 0.15, (len(near), len(GENES)))
# Allen V1 layers from depth below the pia (slice 0 sits ~42 um under the pia; L1 ends ~100 um): first cell in L1
REGIONS = ["VISp1", "VISp2/3", "VISp2/3", "VISp2/3", "VISp2/3", "VISp2/3"]
for i, k in enumerate([3, 1, None, 2, 0, 0]):                    # one marker per cell (Lamp5 in L1), one unlabelled
    if k is not None:
        expr[i, k] = rng.uniform(0.7, 0.98)

def draw(with_atlas, with_region=False):
    fig = plt.figure(figsize=(16, 8.5))

    def panel(img, rect):
        ax = fig.add_axes(rect); ax.imshow(img, cmap="gray"); ax.axis("off")
        return ax

    def arrow(p0, p1, color=MUTED):
        fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22,
                                           lw=2, color=color))

    # top row: one linear pipeline (no labels; the talk names each step), then down into the table
    TY, TH, PW = 0.56, 0.42, 0.21
    xs_ = [0.02, 0.27, 0.52, 0.77]
    for img, x in zip([vol, brain, week, reg], xs_):
        panel(img, [x, TY, PW, TH])
    ym = TY + TH / 2
    for x0, x1 in zip(xs_[:-1], xs_[1:]):
        arrow((x0 + PW + 0.008, ym), (x1 - 0.008, ym))
    arrow((xs_[-1] + PW / 2, TY - 0.01), (xs_[-1] + PW / 2, 0.495))

    # the table: in-vivo position + expression per gene, numbers on a pseudocolour scale (values illustrative)
    TB = [0.40, 0.02, 0.58, 0.46]
    tb = fig.add_axes(TB); tb.axis("off"); tb.set_xlim(0, 1); tb.set_ylim(0, 1)
    tb.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0,rounding_size=0.04", fc="#f4f6fb",
                                ec=BLUE, lw=2))
    tb.text(0.5, 0.915, "Per recorded cell", ha="center", fontsize=21, weight="bold")
    cols_x = {"cell": 0.06, "x": 0.15, "y": 0.235, "z": 0.32}       # room kept on the right for the region column
    gx0, gw = 0.385, 0.08
    mx = gx0 + gw * len(GENES) + 0.03                                # '…': more genes in the panel
    rx = 0.9
    hy, ry, rh = 0.775, 0.665, 0.1
    tb.text(0.235, hy + 0.06, "in-vivo position (µm)", ha="center", fontsize=14, color=MUTED)
    tb.text(gx0 + gw * len(GENES) / 2, hy + 0.06, "expression (a.u.)", ha="center", fontsize=14, color=MUTED)
    for k, x in cols_x.items():
        tb.text(x, hy, k, ha="center", fontsize=16.5, weight="bold", va="center")
    for j, gname in enumerate(GENES):
        tb.text(gx0 + gw * (j + 0.5), hy, gname, ha="center", fontsize=14, weight="bold", va="center", style="italic")
    tb.text(mx, hy, "…", ha="center", fontsize=16.5, weight="bold", va="center", color=MUTED)
    if with_region:
        tb.text(rx, hy, "region", ha="center", fontsize=16.5, weight="bold", va="center")
    tb.plot([0.03, 0.97], [hy - 0.05, hy - 0.05], color=MUTED, lw=1)
    for i, r in enumerate(near):
        y = ry - i * rh
        vals = [f"{i + 1}", f"{r['iv_x_px'] * UM_XY:.0f}", f"{r['iv_y_px'] * UM_XY:.0f}", f"{r['iv_slice'] * UM_Z:.0f}"]
        for (k, x), v in zip(cols_x.items(), vals):
            tb.text(x, y, v, ha="center", va="center", fontsize=16.5, color=INK if k != "cell" else MUTED)
        for j in range(len(GENES)):
            e = expr[i, j]
            c = plt.cm.magma(0.08 + 0.87 * e)
            tb.add_patch(Rectangle((gx0 + gw * j + 0.005, y - rh / 2 + 0.01), gw - 0.01, rh - 0.02, fc=c, ec="none"))
            tb.text(gx0 + gw * (j + 0.5), y, f"{100 * e:.0f}", ha="center", va="center", fontsize=16,
                    color="white" if e < 0.55 else INK, weight="bold")
        tb.text(mx, y, "…", ha="center", va="center", fontsize=16.5, color=MUTED)
        if with_region:
            tb.text(rx, y, REGIONS[i], ha="center", va="center", fontsize=16.5)
    tb.text(0.5, ry - len(near) * rh + 0.01, "⋮", ha="center", fontsize=18, color=MUTED)

    if with_atlas:
        # second route: the brain registered to an atlas
        BY, BH = 0.05, 0.38
        panel(atl, [0.04, BY, 0.2, BH])
        arrow((xs_[1] + 0.03, TY - 0.01), (0.20, BY + BH + 0.01))
        lg = fig.add_axes([0.255, BY + 0.08, 0.1, 0.22]); lg.imshow(logo); lg.axis("off")
    if with_region:
        arrow((0.355, BY + BH / 2), (TB[0] - 0.005, BY + BH / 2))          # atlas -> region column
    return fig


for name, wa, wr in (("fn_vision.png", False, False), ("fn_vision_atlas.png", True, False),
                     ("fn_vision_region.png", True, True)):
    f = draw(wa, wr)
    f.savefig(IMG / name, facecolor="white")                     # fixed canvas: both images overlay exactly
    plt.close(f)
    im = Image.open(IMG / name); im.thumbnail((1600, 1600)); im.save(IMG / name, optimize=True)
    print("wrote", name, im.size)
