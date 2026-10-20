"""Ground-truth test: random GNM identity, posed/scaled/rotated arbitrarily,
exported as a triangle soup without topology -> fit -> per-vertex error vs truth."""

import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnm.shape import gnm_numpy  # noqa: E402
from lesman import fit  # noqa: E402

root = Path(__file__).resolve().parents[1]
out = root / "data" / "output" / "synthetic"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

g = gnm_numpy.GNM.from_remote(
    version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD
)
ident = np.zeros(g.identity_dim, np.float32)
ident[: fit.HEAD_ID_DIMS] = rng.normal(0, 1.0, fit.HEAD_ID_DIMS)
V_true = g(identity=ident)
skin = g.vertex_group_mask("skin_exterior")

# "generated mesh": skin only, remeshed (subdivided + jittered) so no vertex correspondence survives
m = trimesh.Trimesh(V_true, g.triangles, process=False)
m.update_faces(skin[g.triangles].all(1))
m.remove_unreferenced_vertices()
m = m.subdivide()
yaw = rng.uniform(-np.pi, np.pi)
S = 3.7  # arbitrary units like Tripo
M = trimesh.transformations.rotation_matrix(yaw, [0, 1, 0])
M[:3, :3] *= S
M[:3, 3] = rng.normal(0, 0.5, 3)
m.apply_transform(M)
m.visual.vertex_colors = (
    np.c_[
        (m.vertices - m.vertices.min(0)) / np.ptp(m.vertices, 0),
        np.ones(len(m.vertices)),
    ]
    * 255
).astype(np.uint8)
src = out / f"synthetic_{yaw:+.2f}.glb"
m.export(src)

iters = (40, 150, 100) if not torch.cuda.is_available() else (150, 400, 300)
cpu = not torch.cuda.is_available()
rep = fit.fit_file(src, out, tex=512, iters=iters, n_samples=12000 if cpu else 60000)

# compare with truth (in source space)
obj = (out / f"{src.stem}_gnm_realistic.obj").read_text().splitlines()
V_fit = np.array([l.split()[1:4] for l in obj if l.startswith("v ")], float)  # raw order = GNM order
V_gt = trimesh.transform_points(V_true, M)
e = np.linalg.norm(V_fit - V_gt, axis=1)[skin]
diag = np.linalg.norm(np.ptp(V_gt[skin], 0))
print(
    f"yaw {np.degrees(yaw):+.0f} deg | per-vertex err vs truth: mean {e.mean() / diag * 100:.2f}%  p95 {np.quantile(e, 0.95) / diag * 100:.2f}% of head diagonal"
)
