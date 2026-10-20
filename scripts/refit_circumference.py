"""Refit a GNM head (from lesman.fit) keeping the face on the scan while forcing the
tape-measure head circumference (glabella level, horizontal) to a target value.
  python scripts/refit_circumference.py scan.ply fit.npz --circ 57.7 -o out.obj --up z
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnm.shape import gnm_numpy
from lesman.fit import HEAD_ID_DIMS, axis_angle_to_matrix, load_target, write_obj

ap = argparse.ArgumentParser()
ap.add_argument("scan", type=Path); ap.add_argument("fit", type=Path)
ap.add_argument("--circ", type=float, default=None, help="target circumference, source units (cm)")
ap.add_argument("--up", default="z"); ap.add_argument("-o", "--out", type=Path, required=True)
ap.add_argument("--iters", type=int, default=400)
ap.add_argument("--no-offsets", action="store_true", help="drop per-vertex detail (smooth statistical shape only)")
ap.add_argument("--breadth", type=float, default=None, help="max head breadth above the ears (cm)")
ap.add_argument("--arc", type=float, default=None, help="tape arc glabella -> over crown -> opisthocranion (cm)")
a = ap.parse_args()
torch.manual_seed(0)
g = gnm_numpy.GNM.from_remote(version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD)
f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
T, B = f32(g.template_vertex_positions), f32(g.vertex_identity_basis[:HEAD_ID_DIMS])
z = np.load(a.fit)
R = axis_angle_to_matrix(f32(z["rotation"])); tr = f32(z["translation"]); ls0 = float(z["log_scale"])
ns, no = float(z["norm_scale"]), f32(z["norm_offset"])
mask = lambda n: torch.as_tensor(g.vertex_group_mask(n) > 0.5)
skin = mask("skin_exterior"); face = mask("hockey_mask") & skin
# fine detail only on the face, soft edge (hockey_mask weights), smoothed over the mesh
_hw = f32(g.vertex_groups[list(g.vertex_group_names).index("hockey_mask")]).clamp(0, 1)
_e = np.asarray(g.edge_list); _n = T.shape[0]
_i = np.concatenate([_e[:, 0], _e[:, 1]]); _j = np.concatenate([_e[:, 1], _e[:, 0]])
def _smooth(x, it):
    for _ in range(it):
        acc = torch.zeros_like(x).index_add_(0, torch.as_tensor(_i), x[_j])
        cnt = torch.zeros(_n).index_add_(0, torch.as_tensor(_i), torch.ones(len(_i)))[:, None]
        x = 0.5 * x + 0.5 * acc / cnt.clamp_min(1)
    return x
_w = _smooth(_hw[:, None] ** 2, 8)  # feathered face weight
offs = _smooth(f32(z["offsets"]), 2) * _w * skin[:, None]
if a.no_offsets: offs = torch.zeros_like(offs)

# tape ring: template verts at glabella + 1 cm, ordered by angle
yb = T[mask("middle_brow_region") & skin][:, 1].mean() + 0.01
ring = torch.nonzero(skin & ~mask("ears") & ((T[:, 1] - yb).abs() < 0.004)).squeeze(1)
c0 = T[ring][:, [0, 2]].mean(0)
ang = torch.atan2(T[ring][:, 2] - c0[1], T[ring][:, 0] - c0[0])
ring = ring[torch.argsort(ang)]

def src(ident, dls):
    V = T + torch.einsum("i,ivc->vc", ident, B) + offs
    V = torch.exp(torch.tensor(ls0) + dls) * V @ R.T + tr
    return (V - no) / ns

NB = 90
bins = ((ang + np.pi) / (2 * np.pi) * NB).long().clamp(0, NB - 1)[torch.argsort(ang)]
W = torch.zeros(NB, len(ring)); W[bins, torch.arange(len(ring))] = 1.0
W = W[W.sum(1) > 0]; W = W / W.sum(1, keepdim=True)  # average ring verts per angular bin (no zigzag)


def circ(V):
    P = W @ V[ring][:, [0, 2]]
    return (P - P.roll(1, 0)).norm(dim=1).sum()


# --- breadth: widest skull section above the ears (soft max/min of x)
ear_top = T[mask("ears")][:, 1].max()
bre = torch.nonzero(skin & ~mask("ears") & ~mask("hockey_mask") & (T[:, 1] > ear_top - 0.01)).squeeze(1)


def breadth(V):
    x = V[bre][:, 0]
    return x.max() - x.min()


# --- sagittal arc: midline from glabella over the crown to opisthocranion, binned by angle
# centre at glabella height so that 0 = glabella (front), pi/2 = crown, pi = back of skull
mid = torch.nonzero(skin & (T[:, 0].abs() < 0.004) & (T[:, 1] > yb - 0.03)).squeeze(1)
cy, cz = yb, T[mid][:, 2].mean()
theta = torch.atan2(T[mid][:, 1] - cy, T[mid][:, 2] - cz)  # 0 = front, pi/2 = top, pi = back
gl_mid = mid[(T[mid][:, 1] - yb).abs() < 0.006]
th_gl = torch.atan2(T[gl_mid][:, 1] - cy, T[gl_mid][:, 2] - cz).mean()
back = mid[torch.argmin(T[mid][:, 2] + 10.0 * (T[mid][:, 1] < yb - 0.02).float())]  # opisthocranion: most posterior, not on the neck
th_back = torch.atan2(T[back, 1] - cy, T[back, 2] - cz)
if th_back < 0: th_back = th_back + 2 * np.pi
th = torch.where(theta < -np.pi / 2, theta + 2 * np.pi, theta)
sel = (th >= th_gl) & (th <= th_back)
arc_idx, arc_th = mid[sel], th[sel]
NA = 60
ab = ((arc_th - th_gl) / (th_back - th_gl) * NA).long().clamp(0, NA - 1)
WA = torch.zeros(NA, len(arc_idx)); WA[ab, torch.arange(len(arc_idx))] = 1.0
WA = WA[WA.sum(1) > 0]; WA = WA / WA.sum(1, keepdim=True)


def arc(V):
    P = WA @ V[arc_idx][:, 1:]
    return (P[1:] - P[:-1]).norm(dim=1).sum()


mesh = load_target(a.scan, a.up)
pts, _ = trimesh.sample.sample_surface_even(mesh, 40000); P = f32(pts)
ident = f32(z["identity"]).clone().requires_grad_()
dls = torch.zeros((), requires_grad=True)
with torch.no_grad():
    V0 = src(ident, dls); print(f"start: circ {circ(V0).item():.2f}  breadth {breadth(V0).item():.2f}  arc {arc(V0).item():.2f} cm")
opt = torch.optim.Adam([{"params": [ident], "lr": 0.03}, {"params": [dls], "lr": 0.003}])
fi = torch.nonzero(face).squeeze(1)
for it in range(a.iters):
    V = src(ident, dls)
    Vf = V[fi]
    with torch.no_grad():
        j = torch.cdist(Vf, P).argmin(1)
        near = torch.cdist(P, Vf).min(1)
        pm = near.values < 1.0  # scan points that belong to the face patch
    d_f = ((Vf - P[j]) ** 2).sum(1)
    d_b = ((P[pm] - Vf[near.indices[pm]]) ** 2).sum(1)
    s2 = 0.15 ** 2
    L = (d_f / (d_f + s2)).mean() + (d_b / (d_b + s2)).mean()
    C = circ(V)
    L = L + 3e-2 * (ident ** 2).mean()
    if a.circ: L = L + 0.5 * ((C - a.circ) / 0.5) ** 2
    if a.breadth: L = L + 0.5 * ((breadth(V) - a.breadth) / 0.3) ** 2
    if a.arc: L = L + 0.5 * ((arc(V) - a.arc) / 0.5) ** 2
    opt.zero_grad(); L.backward(); opt.step()
    with torch.no_grad(): ident.clamp_(-3, 3)
    if it % 100 == 0 or it == a.iters - 1:
        print(f"{it:4d} loss {L.item():.4f} circ {C.item():.2f} breadth {breadth(V).item():.2f} arc {arc(V).item():.2f} face_rmse_mm {(d_f.mean().sqrt()*10).item():.2f} scale {np.exp(ls0+dls.item())/np.exp(ls0):.3f}")
V = src(ident, dls).detach().numpy()
write_obj(a.out, V, np.asarray(g.quads), np.asarray(g.quad_uvs), None)
np.savez(a.out.with_suffix(".npz"), identity=ident.detach().numpy(), dlog_scale=dls.item())
print("->", a.out)
