"""Why dense GCaMP needs a chance correction that sparse landmarks do not (Bugeon et al. 2022 vs this pipeline).

One synthetic 2D tissue (1 px = 1 µm) with a dense clump. Two ways to register a 200 µm in-vivo piece into it:
  sparse: only ~15% of cells carry a second label (Bugeon: Gad2-mCherry in vivo <-> Gad1 ex vivo), ~90% have a partner
  dense:  all GCaMP cells, only 40% have a partner, plus unmatched in-vivo cells
For every translation: C = matches under a 4 µm blur (narrow kernel), E = the same under a 30 µm blur (expected count
from local density alone), z = (C - E) / sqrt((E + 0.25 rho n) sum g^2), the CellFFT per-piece score.

Writes img/fn_dens_*.png and prints where each map peaks.
    ~/.venvs/in-vivo-data/bin/python scripts/make_density.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

OUT = Path(__file__).resolve().parents[1] / "img"
INK, MUTED, ORANGE, MAGENTA = "#1E1E1E", "#6b6b6b", "#EE9040", "#d43f9a"
plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "savefig.dpi": 160})

L, PC = 560, 200                                   # tissue side, piece side (µm)
rng = np.random.default_rng(4)


def poisson(n, lo, hi):
    return rng.uniform(lo, hi, (n, 2))


base = poisson(int(L * L / 330), 0, L)                       # ~18 µm spacing
clump_c = np.array([150.0, 400.0])                          # (y, x)
cl = clump_c + rng.normal(0, 38, (420, 2))
cl = cl[(cl >= 0).all(1) & (cl < L).all(1)]
ex = np.vstack([base, cl])
inter = rng.random(len(ex)) < 0.15                          # second label on ~15% of cells

T = np.array([290.0, 50.0])                                 # true top-left of the piece (y, x), normal density
win = ((ex >= T) & (ex < T + PC)).all(1)


def piece(mask, keep, extra):
    sel = np.nonzero(win & mask)[0]
    sel = sel[rng.random(len(sel)) < keep]
    p = ex[sel] - T + rng.normal(0, 1.2, (len(sel), 2))
    if extra:
        p = np.vstack([p, rng.uniform(0, PC, (extra, 2))])
    return p


def img(pts, n):
    a = np.zeros((n, n), np.float32)
    ij = np.clip(np.rint(pts).astype(int), 0, n - 1)
    np.add.at(a, (ij[:, 0], ij[:, 1]), 1.0)
    return a


def maps(ex_pts, pc_pts):
    E0, P0 = img(ex_pts, L), img(pc_pts, PC)
    n = len(pc_pts)
    nb = ndi.gaussian_filter(E0, 4.0)                        # unit mass kernels: C and E are in the same units
    wb = ndi.gaussian_filter(E0, 30.0)
    C = fftconvolve(nb, P0[::-1, ::-1], mode="valid")
    E = fftconvolve(wb, P0[::-1, ::-1], mode="valid")
    g2 = 1 / (4 * np.pi * 4.0 ** 2)                          # sum of squares of a unit 2D Gaussian, sigma 4
    rho = len(ex_pts) / L ** 2
    Z = (C - E) / np.sqrt((E + 0.25 * rho * n) * g2)
    return C, E, Z


sp_piece = piece(inter, 0.9, 0)
dn_piece = piece(np.ones(len(ex), bool), 0.4, int(0.6 * 0.4 * win.sum()))
Cs, _, _ = maps(ex[inter], sp_piece)
C, E, Z = maps(ex, dn_piece)
for name, m in (("sparse raw", Cs), ("dense raw", C), ("dense expected", E), ("dense corrected", Z)):
    p = np.unravel_index(m.argmax(), m.shape)
    print(f"{name:16s} peak at {p}, truth {tuple(T.astype(int))}, off by {np.hypot(*(np.array(p) - T)):.0f} µm")


def tissue(ax, pts, col, title, piece_pts=None):
    ax.set_facecolor("#f6f6f4")
    ax.scatter(pts[:, 1], pts[:, 0], s=7, c=col, linewidths=0)
    ax.add_patch(plt.Rectangle((T[1], T[0]), PC, PC, fill=False, ec=INK, lw=1.6, ls="--"))
    ax.set_xlim(0, L); ax.set_ylim(L, 0); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#d9d9d9")
    ax.plot([20, 120], [L - 22, L - 22], color=INK, lw=3)
    ax.text(70, L - 32, "100 µm", ha="center", fontsize=15, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_title(title, fontsize=13.5)


def heat(ax, m, title, mark_best=True):
    d = ndi.gaussian_filter(m, 3) if mark_best else m         # display only: light smoothing so peaks read as blobs
    ax.imshow(d, cmap="magma", vmin=np.percentile(d, 50), vmax=d.max())
    ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(plt.Circle((T[1], T[0]), 14, fill=False, ec="white", lw=1.6, ls="--"))
    if mark_best:
        p = np.unravel_index(m.argmax(), m.shape)
        ok = np.hypot(*(np.array(p) - T)) < 15
        ax.plot(p[1], p[0], marker="x", ms=16, mew=3.5, color="#3ddc84" if ok else ORANGE)
        ax.text(p[1] + (16 if p[1] < 200 else -16), p[0] + (-20 if p[0] > 60 else 30),
                "true position" if ok else "dense region", color="#3ddc84" if ok else ORANGE, fontsize=17,
                weight="bold", ha="left" if p[1] < 200 else "right",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.75))
    ax.set_title(title, fontsize=13.5)


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")                 # fixed frame: every panel the same size
    plt.close(fig)


panels = [
    ("fn_dens_sparse_tissue.png", lambda ax: tissue(ax, ex[inter], MAGENTA, "second label only (~15% of cells)")),
    ("fn_dens_sparse_raw.png", lambda ax: heat(ax, Cs, "raw match count")),
    ("fn_dens_dense_tissue.png", lambda ax: tissue(ax, ex, "#7a7a7a", "every GCaMP cell")),
    ("fn_dens_dense_raw.png", lambda ax: heat(ax, C, "matches, 4 µm blur")),
    ("fn_dens_dense_exp.png", lambda ax: heat(ax, E, "expected by chance, 30 µm blur", mark_best=False)),
    ("fn_dens_dense_z.png", lambda ax: heat(ax, Z, "matches above chance")),
]


def blurred(ax, sigma):
    """The ex-vivo cells as CellFFT sees them: a unit Gaussian per cell, narrow (cells) or wide (local density)."""
    b = ndi.gaussian_filter(img(ex, L), sigma)
    ax.imshow(b, cmap="gray_r", vmin=0, vmax=np.percentile(b, 99.8))
    ax.add_patch(plt.Rectangle((T[1], T[0]), PC, PC, fill=False, ec=ORANGE, lw=1.6, ls="--"))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#d9d9d9")
    ax.plot([20, 120], [L - 22, L - 22], color=INK, lw=3)
    ax.text(70, L - 32, "100 µm", ha="center", fontsize=15, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


panels += [
    ("fn_dens_blur4.png", lambda ax: blurred(ax, 4.0)),
    ("fn_dens_blur30.png", lambda ax: blurred(ax, 30.0)),
]
for name, draw in panels:
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.98)
    draw(ax)
    ax.set_title("")
    save(fig, name)
print("wrote", len(panels), "panels")
