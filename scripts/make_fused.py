"""697L fused view: the ex-vivo 20x confocal sampled on the registered in-vivo plane, alone and with the in-vivo
plane overlaid. Recreates the napari screenshot sub-004-697L-fused.png at full ex_b2 resolution.

Colours as in the screenshot: ex-vivo EGFP cyan, HCR 546 red, 633 yellow, 750 white; in vivo magenta (additive).
Outputs img/fn_fused_ex.png and img/fn_fused_both.png (identical framing, for a fade-in fragment) and
img/fn_fused_iv.png, the in-vivo plane alone in its native orientation.

    ~/.venvs/in-vivo-data/bin/python scripts/make_fused.py [DATA_ROOT]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/run/media/igor/77FF-B827/in-vivo-data")
REG = ROOT / "derivatives/alignment_697L"
OUT = Path(__file__).resolve().parents[1] / "img"

EX2_UM = 0.42590234987676623 * 2  # ex_b2 lateral voxel, um
EX_DZ = 2.0                        # ex z step, um
S = 250                            # in-vivo slice (as in fn_registered)
H = 2                              # in-vivo +-slices projected
DZ_EX = 4.0                        # ex-vivo +-um projected around the plane
EX4_UM = EX2_UM * 2               # ex_b4 lateral voxel, um
# The fused views use exactly the bolus crop of make_fov_zoom.py (same ex (y, x) square, same pixel size on the slide),
# so the slide can swap the bolus image for them in place.
OUT_W = 1400                       # px, as the bolus panel

fit = json.load(open(REG / "v/fit_final.json"))
A = np.array(fit["affine_icp"])   # in-vivo (slice*2, y px, x px, 1) -> ex (z, y, x) um
A4 = np.vstack([A, [0, 0, 0, 1]]) if A.shape[0] == 3 else A
Ainv = np.linalg.inv(A4)
iv = np.load(REG / "cache/iv.npy", mmap_mode="r")      # (ch, slice, y, x); ch0 green
ex = np.load(REG / "cache/ex_b2.npy", mmap_mode="r")   # (ch, z, y, x): DAPI EGFP 546 633 750
ny, nx = iv.shape[2:]
# bolus crop, as in make_fov_zoom.py: B_UM square around the in-vivo FOV (corners at slice 175), in ex_b2 px
B_UM = 2 * nx * fit["pose"]["um_per_iv_px"] * 500 / 470
corners = [(A4 @ [175 * 2.0, y_, x_, 1])[1:3] for y_, x_ in [(0, 0), (0, nx), (ny, nx), (ny, 0)]]
cyx = np.array(corners).mean(0)                                     # FOV centre, ex um (as fov_ex there)
nb = int(round(B_UM / EX2_UM))
y0b, x0b = np.clip(np.round((cyx - B_UM / 2) / EX2_UM).astype(int), 0, ex.shape[2] - nb)
print(f"bolus crop b2 px y {y0b}:{y0b + nb} x {x0b}:{x0b + nb} ({B_UM:.0f} um)")

# the in-vivo plane S in ex space: z = z0 + gy*(y - cy) + gx*(x - cx)  (ex um)
c = (A4 @ [S * 2.0, ny / 2, nx / 2, 1])[:3]
py = (A4 @ [S * 2.0, ny / 2 + 1, nx / 2, 1])[:3] - c
px = (A4 @ [S * 2.0, ny / 2, nx / 2 + 1, 1])[:3] - c
M = np.array([[py[1], px[1]], [py[2], px[2]]])        # d(ex y, ex x) / d(iv y, iv x)
gy, gx = np.array([py[0], px[0]]) @ np.linalg.inv(M)  # dz/d(ex y), dz/d(ex x)
print(f"plane centre ex (z,y,x) um {c.round(1)}, tilt dz/dy {gy:.3f} dz/dx {gx:.3f}")

# output grid in ex (y, x) um over the bolus crop (pixel centres)
step = nb * EX2_UM / OUT_W
ys = y0b * EX2_UM + step * (np.arange(OUT_W) + 0.5) - EX2_UM / 2
xs = x0b * EX2_UM + step * (np.arange(OUT_W) + 0.5) - EX2_UM / 2
YY, XX = np.meshgrid(ys, xs, indexing="ij")
ZZ = c[0] + gy * (YY - c[1]) + gx * (XX - c[2])

# ex-vivo: load the slab once, sample the tilted plane at several z offsets and project (max)
z_lo = max(0, int(np.floor((ZZ.min() - DZ_EX) / EX_DZ)) - 1)
z_hi = min(ex.shape[1], int(np.ceil((ZZ.max() + DZ_EX) / EX_DZ)) + 2)
y_lo = max(0, int(ys[0] / EX2_UM) - 2); y_hi = min(ex.shape[2], int(ys[-1] / EX2_UM) + 3)
x_lo = max(0, int(xs[0] / EX2_UM) - 2); x_hi = min(ex.shape[3], int(xs[-1] / EX2_UM) + 3)
print(f"ex slab z {z_lo}:{z_hi} y {y_lo}:{y_hi} x {x_lo}:{x_hi}")


def sample_ex(ch):
    vol = np.asarray(ex[ch, z_lo:z_hi, y_lo:y_hi, x_lo:x_hi], dtype=np.float32)
    out = None
    for dz in np.arange(-DZ_EX, DZ_EX + 1e-6, 1.0):
        coords = [(ZZ + dz) / EX_DZ - z_lo, YY / EX2_UM - y_lo, XX / EX2_UM - x_lo]
        v = ndi.map_coordinates(vol, coords, order=1, mode="constant", cval=0)
        out = v if out is None else np.maximum(out, v)
    return out


def norm(a, lo, hi):
    l, h = np.percentile(a[a > 0] if (a > 0).any() else a, [lo, hi])
    return np.clip((a - l) / (h - l + 1e-9), 0, 1)


egfp = norm(sample_ex(1), 1, 99.7) ** 0.8
hcr = [norm(ndi.gaussian_filter(sample_ex(k), 0.7), 60, 99.95) ** 1.2 for k in (2, 3, 4)]
CYAN, RED, YELLOW, WHITE, MAGENTA = (0, 1, 1), (1, 0.1, 0.1), (1, 0.95, 0), (1, 1, 1), (1, 0, 1)
rgb_ex = 0.75 * egfp[..., None] * CYAN
for a, col in zip(hcr, (RED, YELLOW, WHITE)):
    rgb_ex = np.maximum(rgb_ex, a[..., None] * col)

# in vivo: invert the affine for every grid point on the plane, sample a short projection around slice S
P = Ainv @ np.stack([ZZ.ravel(), YY.ravel(), XX.ravel(), np.ones(ZZ.size)])
iv_y, iv_x = P[1].reshape(ZZ.shape), P[2].reshape(ZZ.shape)
ivp = np.asarray(iv[0, S - H:S + H + 1]).max(0)
ivp = ivp[: int(np.nonzero(ivp.std(1) > 1e-3)[0].max()) + 1]           # drop constant-fill padding rows
inside = (iv_y >= 0) & (iv_y <= ivp.shape[0] - 1) & (iv_x >= 0) & (iv_x <= ivp.shape[1] - 1)
v = ndi.map_coordinates(ivp, [iv_y, iv_x], order=3, mode="constant", cval=0)
v = np.where(inside, norm(np.where(inside, v, 0), 1, 99.7), 0) ** 0.9
rgb_both = np.clip(rgb_ex + 0.9 * v[..., None] * MAGENTA, 0, 1)


def save(rgb, name, step=step, bar_um=200):
    h, w = rgb.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(rgb, interpolation="none"); ax.set_axis_off()
    L, B, bar = 0.05 * w, 0.94 * h, bar_um / step                   # as make_fov_zoom.panel
    ax.plot([L, L + bar], [B, B], color="white", lw=10, solid_capstyle="butt")
    ax.text(L + bar / 2, B - 0.02 * h, f"{bar_um} µm", color="white", ha="center", va="bottom", fontsize=40)
    fig.savefig(OUT / name, dpi=100)
    plt.close(fig)
    print("wrote", name, (w, h))


save(rgb_ex, "fn_fused_ex.png")
save(rgb_both, "fn_fused_both.png")
rgb_gcamp = 0.75 * egfp[..., None] * np.array(CYAN)                    # ex-vivo GCaMP/EGFP only
save(rgb_gcamp, "fn_fused_gcamp.png")
save(np.clip(rgb_gcamp + 0.9 * v[..., None] * np.array(MAGENTA), 0, 1), "fn_fused_gcamp_iv.png")

# the in-vivo plane on its own, native orientation, magenta, for the side-by-side before the overlay
iv_um = fit["pose"]["um_per_iv_px"]
up = 3
ivn = norm(ndi.zoom(ivp, up, order=3), 1, 99.7) ** 0.9
save(0.9 * ivn[..., None] * np.array(MAGENTA), "fn_fused_iv.png", step=iv_um / up, bar_um=100)
