"""Deform a MetaHuman head mesh (UE cm, Z-up, MH topology) into a GNM target, using GNM
correspondence: target_gnm - source_gnm displacement, interpolated onto MH vertices and
solved smooth over the MH mesh graph. Neck base stays fixed.
  python deform_mh_to_target.py mh_face.obj mh_gnm_fit.obj target_gnm.obj out.obj
"""
import sys, numpy as np, trimesh, scipy.sparse as sp
from scipy.sparse.linalg import factorized
from gnm.shape import gnm_numpy
mh_p, mhg_p, tg_p, out_p = sys.argv[1:5]
g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD)
objv = lambda p: np.array([l.split()[1:4] for l in open(p).read().splitlines() if l.startswith('v ')], float)
objf = lambda p: np.array([[int(x.split('/')[0]) - 1 for x in l.split()[1:4]] for l in open(p).read().splitlines() if l.startswith('f ')])
Rx = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])[:3, :3]
MHue, MF = objv(mh_p), objf(mh_p); MH = MHue @ Rx.T
B, A = objv(mhg_p), objv(tg_p)
skin = g.vertex_group_mask('skin_exterior'); y = B[:, 1]; ny = (y - y[skin].min()) / np.ptp(y[skin])
def rigid(X, Y, m):
    mx, my = X[m].mean(0), Y[m].mean(0); U, _, Vt = np.linalg.svd((X[m] - mx).T @ (Y[m] - my))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T; return R, my - mx @ R.T
R, t = rigid(A, B, skin & (ny > 0.25)); D = (A @ R.T + t) - B
F = np.asarray(g.triangles); F = F[skin[F].all(1)]
gm = trimesh.Trimesh(B, F, process=False)
cp, dist, tri = trimesh.proximity.closest_point(gm, MH)
bary = trimesh.triangles.points_to_barycentric(gm.triangles[tri], cp)
Dmh = (D[F[tri]] * bary[:, :, None]).sum(1)
yn = (MH[:, 1] - B[skin][:, 1].min()) / np.ptp(B[skin][:, 1])
wgt = np.clip(yn / 0.15, 0, 1) * np.clip(1 - (dist - 0.5) / 1.5, 0, 1)
n = len(MH); e = np.unique(np.sort(np.vstack([MF[:, [0, 1]], MF[:, [1, 2]], MF[:, [2, 0]]]), 1), axis=0)
Aj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); Aj = Aj + Aj.T
L = sp.diags(np.asarray(Aj.sum(1)).ravel()) - Aj; W = sp.diags(wgt + 1e-4)
solve = factorized((W + 2.0 * L.T @ L).tocsc())
Ds = np.stack([solve(W @ Dmh[:, k]) for k in range(3)], 1) * np.clip((yn + 0.05) / 0.15, 0, 1)[:, None]
NEW = (MH + Ds) @ Rx
l0 = np.linalg.norm(MHue[e[:, 0]] - MHue[e[:, 1]], axis=1); l1 = np.linalg.norm(NEW[e[:, 0]] - NEW[e[:, 1]], axis=1)
print('disp mm mean %.1f max %.1f | edge ratio p1/p50/p99 %s | fit residual mm p50 %.2f p95 %.2f' % (
    np.linalg.norm(Ds, axis=1).mean() * 10, np.linalg.norm(Ds, axis=1).max() * 10,
    np.percentile(l1 / np.maximum(l0, 1e-6), [1, 50, 99]).round(3),
    *np.percentile(np.linalg.norm(Ds - Dmh, axis=1)[wgt > 0.9] * 10, [50, 95])))
with open(out_p, 'w') as f:
    f.writelines(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in NEW); f.writelines(f'f {i+1} {j+1} {k+1}\n' for i, j, k in MF)
