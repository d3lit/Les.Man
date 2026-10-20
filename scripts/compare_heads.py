"""Compare two GNM-topology heads (OBJ written by lesman, units cm).

A = reference (real capture), B = candidate (e.g. MetaDench fit).
Rigid alignment (no scale) on face+skull, then per-vertex signed distance
along A's normals, region table and front/profile heatmaps.

  uv run python scripts/compare_heads.py data/output/capture/capture_gnm.obj \
      data/output/metadench_face_gnm_realistic.obj -o data/output/compare
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from gnm.shape import gnm_numpy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("a", type=Path)
ap.add_argument("b", type=Path)
ap.add_argument("-o", "--out", type=Path, default=Path("data/output/compare"))
ap.add_argument("--labels", default="real,MetaDench")
args = ap.parse_args()
la, lb = args.labels.split(",")
args.out.mkdir(parents=True, exist_ok=True)

g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD)
mask = lambda n: g.vertex_group_mask(n) > 0.5  # noqa: E731
skin = mask("skin_exterior")


def objv(p):
    return np.array([ln.split()[1:4] for ln in p.read_text().splitlines() if ln.startswith("v ")], float)


A, B = objv(args.a), objv(args.b)
# canonical frame: Procrustes both onto the GNM template orientation (rotation+translation only)
T = np.asarray(g.template_vertex_positions) * 100


def rigid(X, Y, w):  # R,t minimising |R X + t - Y| over w
    mx, my = X[w].mean(0), Y[w].mean(0)
    U, _, Vt = np.linalg.svd((X[w] - mx).T @ (Y[w] - my))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, my - mx @ R.T


y = T[:, 1]
ny = (y - y[skin].min()) / np.ptp(y[skin])
w = skin & (ny > 0.2)
R, t = rigid(A, T, w)
A = A @ R.T + t
R, t = rigid(B, A, w)
B = B @ R.T + t

n = trimesh.Trimesh(A, g.triangles, process=False).vertex_normals
d = ((B - A) * n).sum(1) * 10  # mm, + = candidate sticks out vs reference


def dims(V):
    S = V[skin]
    sk = V[skin & ~mask("ears") & (V[:, 1] > np.median(V[skin][:, 1]))]
    # tape-measure circumference: horizontal loop just above the brows (glabella level)
    yb = V[mask("middle_brow_region") & skin][:, 1].mean() + 1.0
    ring = V[skin & (np.abs(V[:, 1] - yb) < 0.4)][:, [0, 2]]
    from scipy.spatial import ConvexHull
    h = ConvexHull(ring)
    circ = float(np.linalg.norm(np.diff(ring[np.r_[h.vertices, h.vertices[0]]], axis=0), axis=1).sum())
    return {"circumference_cm": circ,
            "vertex_menton_cm": float(S[:, 1].max() - V[mask("chin_region")][:, 1].min()),
            "breadth_cm": float(np.ptp(sk[:, 0])), "length_cm": float(np.ptp(sk[:, 2]))}


regions = [r for r in g.vertex_group_names if r.endswith("_region")] + ["ears"]
rows = []
for r in regions:
    m = mask(r) & skin
    rows.append({"region": r, "mean_mm": float(d[m].mean()), "p5_mm": float(np.quantile(d[m], .05)),
                 "p95_mm": float(np.quantile(d[m], .95))})
scalp = skin & ~mask("hockey_mask") & ~mask("ears") & (ny > 0.45)
rows.append({"region": "skull_cap (hair-covered)", "mean_mm": float(d[scalp].mean()),
             "p5_mm": float(np.quantile(d[scalp], .05)), "p95_mm": float(np.quantile(d[scalp], .95))})
rows.sort(key=lambda r: -abs(r["mean_mm"]))
rep = {la: dims(A), lb: dims(B), "regions": rows}
(args.out / "compare.json").write_text(json.dumps(rep, indent=2))
print(f"{'':10s} " + "  ".join(rep[la]))
for k in (la, lb):
    print(f"{k:10s} " + "  ".join(f"{v:6.1f}" for v in rep[k].values()))
print(f"\n{lb} − {la}, mm (+ = {lb} bigger/protrudes)")
for r in rows:
    print(f"  {r['region']:28s} mean {r['mean_mm']:+6.1f}   p5 {r['p5_mm']:+6.1f}   p95 {r['p95_mm']:+6.1f}")

fig, ax = plt.subplots(1, 3, figsize=(18, 7))
lim = 6
for k, (title, a, b, s) in enumerate([("front", 0, 1, 1), ("profile R", 2, 1, 1), ("profile L", 2, 1, -1)]):
    P = A[skin]
    c = np.clip(d[skin], -lim, lim)
    depth = P[:, 2] if k == 0 else s * P[:, 0]
    o = np.argsort(depth if k == 0 else -depth)
    ax[k].scatter(s * P[o, a] if k == 2 else P[o, a], P[o, b], c=c[o], cmap="RdBu_r", vmin=-lim, vmax=lim, s=2)
    ax[k].set_aspect("equal"); ax[k].set_title(title); ax[k].axis("off")
fig.colorbar(plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-lim, lim)), ax=ax, shrink=.7,
             label=f"{lb} − {la}, mm (red = {lb} выступает / больше)")
plt.savefig(args.out / "compare.png", dpi=90)
print("->", args.out / "compare.png")
