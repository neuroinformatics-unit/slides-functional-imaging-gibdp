"""Panels for the "Ex-vivo and in-vivo fields of view" slides (zoom from the 4x overview into the 20x confocal).

Each panel is saved edge to edge (no title, no margin) so the slide can place them precisely and the
20x image can be auto-animated out of the blue box on the 4x overview. fn_fov_20x_fov.png is identical to
fn_fov_20x.png plus the orange in-vivo footprint, for a fade-in fragment.

    ~/.venvs/in-vivo-data/bin/python scripts/make_fov_zoom.py [DATA_ROOT]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/run/media/igor/77FF-B827/in-vivo-data")
REG = ROOT / "derivatives/alignment_697L"
OUT = Path(__file__).resolve().parents[1] / "img"

ORANGE, BLUE = "#EE9040", "#4178f3"
plt.rcParams.update({"font.family": "sans-serif"})

EX_UM = 0.42590234987676623 * 4  # ex_b4 lateral voxel, um
OV_UM = 4.296689803086047         # 4x overview voxel, um
OV_OFF = np.array([1144, 590])    # top-left of the 20x stitch in 4x px (cache/ex20x_in_4x.json)
WIDTH_PX = 1400

fit = json.load(open(REG / "v/fit_final.json"))
A = np.array(fit["affine_icp"])   # in-vivo (slice*2, y px, x px) -> ex (z, y, x) um
iv = np.load(REG / "cache/iv.npy", mmap_mode="r")
ex = np.load(REG / "cache/ex_b4.npy", mmap_mode="r")
ov = np.load(REG / "cache/overview.npy", mmap_mode="r")


def iv2ex(s, y, x):
    return (A @ np.array([s * 2.0, y, x, 1.0]))[:3]


def norm(a, lo=1, hi=99.7):
    a = np.nan_to_num(np.asarray(a, dtype=np.float32))
    l, h = np.percentile(a, [lo, hi])
    return np.clip((a - l) / (h - l + 1e-9), 0, 1)


def panel(img, px_per_um, bar_um, border=None, lw=10, cmap="gray"):
    """Edge-to-edge figure of img with a scale bar; returns (fig, ax)."""
    h, w = img.shape
    dpi = 100
    fig = plt.figure(figsize=(WIDTH_PX / dpi, WIDTH_PX / dpi * h / w), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="lanczos")
    ax.set_axis_off()
    ax.set_xlim(-0.5, w - 0.5); ax.set_ylim(h - 0.5, -0.5)
    L, B = 0.05 * w, 0.94 * h
    ax.plot([L, L + bar_um * px_per_um], [B, B], color="white", lw=10, solid_capstyle="butt")
    ax.text(L + bar_um * px_per_um / 2, B - 0.02 * h, f"{bar_um:g} µm" if bar_um < 1000 else f"{bar_um / 1000:g} mm",
            color="white", ha="center", va="bottom", fontsize=40)
    if border:
        # drawn inside the image so nothing is clipped at the edge
        lw_px = lw * dpi / 72 * w / WIDTH_PX
        ax.add_patch(Rectangle((-0.5 + lw_px / 2, -0.5 + lw_px / 2), w - lw_px, h - lw_px,
                               fill=False, ec=border, lw=lw))
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / name, dpi=fig.dpi)
    plt.close(fig)
    print("wrote", name)


S_MID = 175
ny, nx = iv.shape[2:]
corners = [iv2ex(S_MID, y, x) for y, x in [(0, 0), (0, nx), (ny, nx), (ny, 0)]]
fov_ex = np.array([c[1:] / EX_UM for c in corners])                    # (row, col) in ex_b4 px

# 4x overview with the 20x box
mip = norm(np.asarray(ov[:, 1]).max(0), 1, 99.9) ** 0.6
box20 = ex.shape[2] * EX_UM / OV_UM
fig, ax = panel(mip, 1 / OV_UM, 2000)
# no box drawn: the 20x panel zooms out from this position on the slide
save(fig, "fn_fov_overview.png")
H, W = mip.shape
print(f"overview {W}x{H}; blue box left {OV_OFF[1] / W:.4f} top {OV_OFF[0] / H:.4f} "
      f"w {box20 / W:.4f} h {box20 / H:.4f} (fractions of image)")

# 20x confocal, without and with the in-vivo footprint
mip20 = norm(np.asarray(ex[1]).max(0), 1, 99.8) ** 0.7
fig, ax = panel(mip20, 1 / EX_UM, 500)
save(fig, "fn_fov_20x.png")
fig, ax = panel(mip20, 1 / EX_UM, 500)
ax.add_patch(Polygon(fov_ex[:, ::-1] - 0.5, closed=True, fill=False, ec=ORANGE, lw=4))
save(fig, "fn_fov_20x_fov.png")

# in-vivo plane
S_Z = 250
iv_z = np.asarray(iv[0, S_Z - 2:S_Z + 3]).max(0)
iv_z = iv_z[: int(np.nonzero(iv_z.std(1) > 1e-3)[0].max()) + 1]
fig, ax = panel(norm(iv_z), 1 / fit["pose"]["um_per_iv_px"], 100)
save(fig, "fn_fov_invivo.png")
print(f"20x {mip20.shape[1]}x{mip20.shape[0]}; in vivo {iv_z.shape[1]}x{iv_z.shape[0]}")

# --- in-vivo volume (opening slide) and the 20x zoom onto the correct bolus -----------------------------------------
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

IV_UM = fit["pose"]["um_per_iv_px"]
# The nominal 2 um in-vivo step is not trusted: the fit gives 0.842 ex um per slice (350 slices ~ 295 um).
# Use it so depth and the lateral scale (also ex um per in-vivo px) are in the same units.
IV_DZ = abs(fit["pose"]["ex_um_per_iv_slice"])
ny_v = int(np.nonzero(np.asarray(iv[0, S_Z]).std(1) > 1e-3)[0].max()) + 1
vol = np.asarray(iv[0, :, :ny_v, :], dtype=np.float32)               # (z, y, x)
nz = vol.shape[0]
lo, hi = np.percentile(vol[::4, ::4, ::4], [1, 99.7])
vn = lambda a: np.clip((a - lo) / (hi - lo), 0, 1) ** 0.8
SL = 12                                                               # slab thickness behind each face, px
top = vn(vol[:4].max(0))                                              # (y, x)
front = vn(vol[:, :SL, :].max(1))                                     # (z, x) at y = 0 (faces the viewer)
side = vn(vol[:, :, -SL:].max(2))                                     # (z, y) at x = max
X, Y, Z = nx * IV_UM, ny_v * IV_UM, nz * IV_DZ
st = 2


def face(ax, img, P, Q, R):
    """img (rows, cols) onto a parametric face: point = P + r*Q + c*R, r, c in [0, 1]."""
    img = img[::st, ::st]
    r = np.linspace(0, 1, img.shape[0] + 1)[:, None]; c = np.linspace(0, 1, img.shape[1] + 1)[None, :]
    pts = [P[k] + r * Q[k] + c * R[k] for k in range(3)]
    col = plt.cm.gray(np.pad(img, ((0, 1), (0, 1)), mode="edge"))
    ax.plot_surface(*pts, facecolors=col, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False)


fig = plt.figure(figsize=(9, 8), dpi=150)
ax = fig.add_axes([0, 0, 0.82, 1], projection="3d", computed_zorder=False)
o = np.zeros(3)
face(ax, top, np.array([0, 0, 0.0]), np.array([0, Y, 0.0]), np.array([X, 0, 0.0]))
face(ax, front, np.array([0, 0, 0.0]), np.array([0, 0, Z]), np.array([X, 0, 0.0]))
face(ax, side, np.array([X, 0, 0.0]), np.array([0, 0, Z]), np.array([0, Y, 0.0]))
d = S_Z * IV_DZ
ax.plot([0, X, X], [0, 0, Y], [d, d, d], color=ORANGE, lw=4, zorder=10)
for xs_, ys_, zs_ in [([0, X], [0, 0], [0, 0]), ([0, 0], [0, Y], [0, 0]), ([X, X], [0, Y], [0, 0]),
                      ([0, X], [Y, Y], [0, 0]), ([0, 0], [0, 0], [0, Z]), ([X, X], [0, 0], [0, Z]),
                      ([X, X], [Y, Y], [0, Z]), ([0, X], [0, 0], [Z, Z]), ([X, X], [0, Y], [Z, Z])]:
    ax.plot(xs_, ys_, zs_, color="#9a9a9a", lw=1.2, zorder=9)
ax.set_box_aspect((X, Y, Z)); ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(Z, 0)
ax.view_init(elev=22, azim=-55); ax.set_axis_off()
from mpl_toolkits.mplot3d import proj3d
fig.canvas.draw()
px_, py_, _ = proj3d.proj_transform(X, Y, Z / 2, ax.get_proj())    # right-hand vertical edge, mid depth
fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((px_, py_)))
fig.text(fx + 0.02, fy, f"~{50 * round(Z / 50):.0f} µm", color="#1E1E1E", fontsize=22, ha="left", va="center")
fig.savefig(OUT / "fn_fov_invivo_vol.png", dpi=150, transparent=True, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print("wrote fn_fov_invivo_vol.png", f"volume {X:.0f} x {Y:.0f} x {Z:.0f} um, plane at {d:.0f} um")

# bolus: square of the 20x around the in-vivo FOV at ex_b2 resolution, tone-matched to fn_fov_20x.png.
# Shown at half the in-vivo magnification on the slide (bolus 500 px wide, in-vivo 470 px wide), so its 200 um bar
# is as long on screen as the in-vivo 100 um bar.
EX2_UM = EX_UM / 2
SLIDE_W_BOL, SLIDE_W_IV = 500, 470
B_UM = 2 * nx * IV_UM * SLIDE_W_BOL / SLIDE_W_IV
cyx = np.array(fov_ex).mean(0) * EX_UM                                # FOV centre, ex um
y0b, x0b = np.clip(np.round((cyx - B_UM / 2) / EX2_UM).astype(int), 0, ex.shape[2] * 2 - int(round(B_UM / EX2_UM)))
nb = int(round(B_UM / EX2_UM))
ex2 = np.load(REG / "cache/ex_b2.npy", mmap_mode="r")
crop2 = np.asarray(ex2[1, :, y0b:y0b + nb, x0b:x0b + nb]).max(0).astype(np.float32)
ref = mip20[int(y0b / 2):int((y0b + nb) / 2), int(x0b / 2):int((x0b + nb) / 2)]  # same region in fn_fov_20x
q = np.linspace(0, 100, 201)
bol = np.interp(crop2, np.percentile(crop2, q), np.percentile(ref, q))
fig, ax = panel(bol, 1 / EX2_UM, 200)
save(fig, "fn_fov_bolus.png")
n4 = ex.shape[2]
print(f"bolus b2 px y {y0b} x {x0b} n {nb}"); print(f"bolus {B_UM:.0f} um; bolus box in fn_fov_20x fractions: left {x0b / 2 / n4:.4f} top {y0b / 2 / n4:.4f} w {nb / 2 / n4:.4f}")

# pseudocoloured copies of the side-by-side pair (ex vivo cyan, in vivo magenta) for the last registration slide
from matplotlib.colors import LinearSegmentedColormap
CYAN_MAP = LinearSegmentedColormap.from_list("cyan", [(0, 0, 0), (0, 1, 1)])
MAGENTA_MAP = LinearSegmentedColormap.from_list("magenta", [(0, 0, 0), (1, 0, 1)])
fig, ax = panel(bol, 1 / EX2_UM, 200, cmap=CYAN_MAP)
save(fig, "fn_fov_bolus_cyan.png")
fig, ax = panel(norm(iv_z), 1 / fit["pose"]["um_per_iv_px"], 100, cmap=MAGENTA_MAP)
save(fig, "fn_fov_invivo_magenta.png")
