"""Fit GNM Head to a raw scanned/generated mesh (Tripo, Hunyuan3D, Trellis...).

Stages
  1. rigid + scale, multi-start over yaw (template shape)
  2. identity (head components) with Gaussian prior
  3. free per-vertex offsets on skin, Laplacian-regularized
  4. color bake from source (vertex colors or texture) into GNM UV

Usage
  uv run python -m lesman.fit data/input/head.glb [-o data/output] [--up y] [--tex 2048]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from gnm.shape import gnm_numpy

HEAD_ID_DIMS = 170  # first 170 identity comps = head (then 3 eyeballs, 80 teeth)

# realistic: stay inside GNM's human shape statistics, offsets only for fine detail
# faithful:  follow the source as closely as possible (stylized heads, sculpts)
MODES = {
    "realistic": dict(id_clamp=3.0, id_prior=3e-2, detail_mm=2.0, lap_w=60.0),
    "faithful": dict(id_clamp=None, id_prior=1e-3, detail_mm=None, lap_w=20.0),
}


# ----------------------------------------------------------------------------- io
def load_target(path: Path, up: str) -> trimesh.Trimesh:
    scene_or_mesh = trimesh.load(path, process=False)
    mesh = (
        scene_or_mesh.to_mesh()
        if isinstance(scene_or_mesh, trimesh.Scene)
        else scene_or_mesh
    )
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:  # drop floaters, keep every substantial piece (LiDAR scans come fragmented)
        big = max(p.area for p in parts)
        mesh = trimesh.util.concatenate([p for p in parts if p.area > 0.02 * big])
    if up == "z":  # convert Z-up source to GNM's Y-up
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        )
    return mesh


def sample_colors(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """RGB (0..1) of the source surface near each query point.

    Uses a dense surface sample + KD-tree (no rtree: trimesh.proximity crashes
    with an access violation in rtree on Windows)."""
    n = int(min(2_000_000, max(400_000, 20 * len(points))))
    rng = np.random.default_rng(0)
    area = mesh.area_faces / mesh.area_faces.sum()
    tri_s = rng.choice(len(mesh.faces), n, p=area)
    r1, r2 = rng.random(n), rng.random(n)
    sq = np.sqrt(r1)
    bary_s = np.stack([1 - sq, sq * (1 - r2), sq * r2], 1)
    samples = (mesh.triangles[tri_s] * bary_s[:, :, None]).sum(1)
    _, j = cKDTree(samples).query(points, workers=-1)
    tri, bary = tri_s[j], bary_s[j]
    vis = mesh.visual
    if (
        isinstance(vis, trimesh.visual.TextureVisuals)
        and vis.uv is not None
        and vis.material is not None
    ):
        img = getattr(vis.material, "baseColorTexture", None) or getattr(
            vis.material, "image", None
        )
        if img is not None:
            uv = (vis.uv[mesh.faces[tri]] * bary[:, :, None]).sum(1)
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            h, w = arr.shape[:2]
            x = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
            y = np.clip((1 - uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
            return arr[y, x]
    vis = (
        mesh.visual
        if isinstance(mesh.visual, trimesh.visual.ColorVisuals)
        else mesh.visual.to_color()
    )
    vc = np.asarray(vis.vertex_colors)[:, :3].astype(np.float32) / 255.0
    return (vc[mesh.faces[tri]] * bary[:, :, None]).sum(1)


def write_obj(path: Path, verts, quads, quad_uvs, tex_name: str | None):
    uv_flat = quad_uvs.reshape(-1, 2)
    with open(path, "w") as f:
        if tex_name:
            mtl = path.parent / (path.name[: -len(path.suffix)] + ".mtl")
            mtl.write_text(f"newmtl gnm_skin\nKd 1 1 1\nmap_Kd {tex_name}\n")
            f.write(f"mtllib {mtl.name}\nusemtl gnm_skin\n")
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
        f.writelines(f"vt {u:.6f} {v:.6f}\n" for u, v in uv_flat)
        for qi, q in enumerate(quads):
            t = qi * 4 + 1
            f.write("f " + " ".join(f"{q[k] + 1}/{t + k}" for k in range(4)) + "\n")


# ---------------------------------------------------------------------- geometry
def axis_angle_to_matrix(r: torch.Tensor) -> torch.Tensor:
    theta = r.norm().clamp_min(1e-8)
    k = r / theta
    K = torch.zeros(3, 3, device=r.device, dtype=r.dtype)
    K[0, 1], K[0, 2], K[1, 0] = -k[2], k[1], k[2]
    K[1, 2], K[2, 0], K[2, 1] = -k[0], -k[1], k[0]
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    return eye + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


def nn_dist2(
    a: torch.Tensor, b: torch.Tensor, chunk: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared distance and index of nearest b for each a.

    Search runs without autograd (chunked brute force); gradient flows only
    through the matched pairs, so memory stays O(len(a))."""
    with torch.no_grad():
        i_out = []
        for s in range(0, len(a), chunk):
            i_out.append(torch.cdist(a[s : s + chunk], b).argmin(1))
        idx = torch.cat(i_out)
    return ((a - b[idx]) ** 2).sum(1), idx


def robust(d2: torch.Tensor, sigma: float) -> torch.Tensor:
    """Geman-McClure: ignores outliers (shoulders, hair blobs, base plates)."""
    s2 = sigma * sigma
    return (d2 / (d2 + s2)).mean()


def uniform_laplacian(n: int, edges: np.ndarray, device) -> torch.Tensor:
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(i, minlength=n).astype(np.float32)
    vals = -1.0 / np.maximum(deg[i], 1)
    idx = np.concatenate([np.stack([i, j]), np.stack([np.arange(n)] * 2)], 1)
    v = np.concatenate([vals, np.ones(n, np.float32)])
    return torch.sparse_coo_tensor(
        torch.from_numpy(idx), torch.from_numpy(v), (n, n), device=device
    ).coalesce()


# --------------------------------------------------------------------------- fit
class Fitter:
    def __init__(
        self,
        gnm,
        target: trimesh.Trimesh,
        device: str,
        log=print,
        n_samples: int = 60000,
    ):
        self.gnm, self.dev, self.log = gnm, device, log
        f32 = lambda a: torch.as_tensor(
            np.asarray(a), dtype=torch.float32, device=device
        )
        self.T = f32(gnm.template_vertex_positions)
        self.Bid = f32(gnm.vertex_identity_basis[:HEAD_ID_DIMS])  # (I,V,3)
        self.skin = torch.as_tensor(
            gnm.vertex_group_mask("skin_exterior"), device=device
        )
        self.face_w = f32(gnm.vertex_group_mask("hockey_mask")).clamp(0, 1) * 2.0 + 1.0
        # neck bottom: lowest 12% of template height gets low weight (source neck is often fused to shoulders)
        y = self.T[:, 1]
        ny = (y - y.min()) / (y.max() - y.min())
        self.face_w = self.face_w * torch.where(ny < 0.12, 0.2, 1.0)
        # scalp: may be covered by hair -> scan points OUTSIDE it barely count (bald skull target)
        face_m = torch.as_tensor(gnm.vertex_group_mask("hockey_mask"), device=device) > 0.5
        ears_m = torch.as_tensor(gnm.vertex_group_mask("ears"), device=device) > 0.5
        self.scalp = (~face_m) & (~ears_m) & (ny > 0.45)
        self.hair_w = 0.05
        self.tris = torch.as_tensor(np.asarray(gnm.triangles), device=device)

        pts, _ = trimesh.sample.sample_surface_even(target, n_samples)
        self.src_pts_np = pts
        self.src = f32(pts)
        self._normalize_target()

    def _normalize_target(self):
        """Put source in GNM units: top of head aligned, width of top region ~ GNM head width."""
        p = self.src
        T = self.T[self.skin]

        def slice_size(pts):  # yaw-independent horizontal extent of a slice
            return torch.maximum(
                pts[:, 0].max() - pts[:, 0].min(), pts[:, 2].max() - pts[:, 2].min()
            )

        # walk down from the crown in slices; stop where the silhouette jumps (shoulders / base)
        top, bot = p[:, 1].max(), p[:, 1].min()
        n_sl = 40
        edges = torch.linspace(top.item(), bot.item(), n_sl + 1, device=p.device)
        sizes, cut = [], bot
        for k in range(n_sl):
            sl = p[(p[:, 1] <= edges[k]) & (p[:, 1] > edges[k + 1])]
            if len(sl) < 20:
                continue
            sz = slice_size(sl)
            if len(sizes) >= 4 and sz > 1.5 * max(sizes):
                cut = edges[k]
                break
            sizes.append(sz)
        head = p[p[:, 1] > cut]
        size_src = max(sizes)
        size_gnm = max(
            slice_size(T[(T[:, 1] <= y0) & (T[:, 1] > y0 - 0.01)])
            for y0 in torch.linspace(
                T[:, 1].max().item(), T[:, 1].min().item() + 0.01, 30
            )
        )
        s = (size_gnm / size_src).item()
        self.norm_scale = s
        self.src = p * s
        top_s = self.src[:, 1].max()
        cx = 0.5 * (head[:, 0].max() + head[:, 0].min()) * s
        cz = 0.5 * (head[:, 2].max() + head[:, 2].min()) * s
        self.norm_offset = torch.stack([-cx, T[:, 1].max() - top_s, -cz])
        self.src = self.src + self.norm_offset

    def verts(self, rot, log_s, trans, ident, offs=None):
        V = self.T + torch.einsum("i,ivc->vc", ident, self.Bid)
        if offs is not None:
            V = V + offs
        R = axis_angle_to_matrix(rot)
        return torch.exp(log_s) * V @ R.T + trans

    def vertex_normals(self, V):
        f = self.tris
        fn = torch.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]], dim=1)
        n = torch.zeros_like(V).index_add_(0, f[:, 0], fn).index_add_(0, f[:, 1], fn).index_add_(0, f[:, 2], fn)
        return n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def loss(self, V, sigma):
        Vs = V[self.skin]
        with torch.no_grad():
            N = self.vertex_normals(V)[self.skin]
        scalp = self.scalp[self.skin]
        d_fwd, j = nn_dist2(Vs, self.src)
        # signed: + = scan surface lies outside the model (hair over the scalp)
        out_f = ((self.src[j] - Vs) * N).sum(1) > 0
        w_f = self.face_w[self.skin] * torch.where(scalp & out_f, self.hair_w, 1.0)
        fwd = (w_f * (d_fwd / (d_fwd + sigma**2))).mean()
        # backward: only source points inside the (slightly grown) GNM box, above GNM neck
        lo, hi = Vs.min(0).values, Vs.max(0).values
        pad = 0.08 * (hi - lo)
        m = ((self.src > lo - pad) & (self.src < hi + pad)).all(1)
        m &= self.src[:, 1] > lo[1] + 0.12 * (hi[1] - lo[1])
        P = self.src[m]
        d_bwd, k = nn_dist2(P, Vs)
        out_b = ((P - Vs[k]) * N[k]).sum(1) > 0
        w_b = torch.where(scalp[k] & out_b, self.hair_w, 1.0)
        bwd = (w_b * (d_bwd / (d_bwd + sigma**2))).sum() / w_b.sum().clamp_min(1.0)
        return fwd + bwd, d_fwd

    def run(self, iters=(150, 400, 300), yaw_starts=(0, 90, 180, 270), mode="realistic"):
        dev = self.dev
        cfg = MODES[mode]
        best = None
        # --- stage 1: similarity, multi-start yaw
        for yaw in yaw_starts:
            rot = torch.tensor(
                [0.0, float(np.deg2rad(yaw)), 0.0],
                dtype=torch.float32,
                device=dev,
                requires_grad=True,
            )
            log_s = torch.zeros((), device=dev, requires_grad=True)
            trans = torch.zeros(3, device=dev, requires_grad=True)
            ident = torch.zeros(HEAD_ID_DIMS, device=dev)
            opt = torch.optim.Adam([rot, log_s, trans], lr=0.01)
            for it in range(iters[0]):
                sigma = 0.06 if it < iters[0] // 2 else 0.025
                L, _ = self.loss(self.verts(rot, log_s, trans, ident), sigma)
                opt.zero_grad()
                L.backward()
                opt.step()
            with torch.no_grad():  # common yardstick for all starts
                score = self.loss(self.verts(rot, log_s, trans, ident), 0.03)[0].item()
            self.log(f"  stage1 yaw {yaw:>3}: score {score:.4f}")
            if best is None or score < best[0]:
                best = (
                    score,
                    rot.detach().clone(),
                    log_s.detach().clone(),
                    trans.detach().clone(),
                )
        self.pose_loss = best[0]
        if best[0] > 0.6:
            self.log(
                f"  WARNING: pose not found (loss {best[0]:.2f}). Input may be stylized / not a human head,"
                " or wrong --up axis. Result will be unreliable."
            )
        _, rot, log_s, trans = best
        rot.requires_grad_()
        log_s.requires_grad_()
        trans.requires_grad_()

        # --- stage 2: identity
        ident = torch.zeros(HEAD_ID_DIMS, device=dev, requires_grad=True)
        opt = torch.optim.Adam(
            [
                {"params": [ident], "lr": 0.05},
                {"params": [rot, log_s, trans], "lr": 0.002},
            ]
        )
        for it in range(iters[1]):
            sigma = 0.01 if it < iters[1] // 2 else 0.005
            L, _ = self.loss(self.verts(rot, log_s, trans, ident), sigma)
            L = L + cfg["id_prior"] * (ident**2).mean()
            opt.zero_grad()
            L.backward()
            opt.step()
            if cfg["id_clamp"]:
                with torch.no_grad():
                    ident.clamp_(-cfg["id_clamp"], cfg["id_clamp"])
        self.log(
            f"  stage2 identity: loss {L.item():.4f}, |id|max {ident.abs().max().item():.2f}"
        )

        # --- stage 3: per-vertex offsets (skin only), Laplacian smooth
        n = self.T.shape[0]
        Lap = uniform_laplacian(n, np.asarray(self.gnm.edge_list), dev)
        offs = torch.zeros(n, 3, device=dev, requires_grad=True)
        skin_f = self.skin.float()[:, None]
        # inner parts (eyes, teeth, tongue, mouth sock) follow the k nearest skin vertices
        skin_idx = torch.nonzero(self.skin).squeeze(1)
        inner_idx = torch.nonzero(~self.skin).squeeze(1)
        tree = cKDTree(self.T[skin_idx].cpu().numpy())
        dd, nn = tree.query(self.T[inner_idx].cpu().numpy(), k=8)
        w = 1.0 / np.maximum(dd, 1e-6)
        w = torch.as_tensor(
            w / w.sum(1, keepdims=True), dtype=torch.float32, device=dev
        )
        nn = skin_idx[torch.as_tensor(nn, device=dev)]

        cap = cfg["detail_mm"] / 1000 if cfg["detail_mm"] else None

        scalp_off = (~self.scalp).float()[:, None]

        def full_offsets(offs):
            o = offs * skin_f * scalp_off
            if cap:  # soft cap on displacement length: detail only, no reshaping
                n_ = o.norm(dim=1, keepdim=True).clamp_min(1e-9)
                o = o * (cap * torch.tanh(n_ / cap) / n_)
            return o.index_put((inner_idx,), (o[nn] * w[..., None]).sum(1))

        opt = torch.optim.Adam([offs], lr=5e-4)
        for it in range(iters[2]):
            o = full_offsets(offs)
            L, d_fwd = self.loss(
                self.verts(rot, log_s, trans, ident.detach(), o), 0.004
            )
            L = (
                L
                + cfg["lap_w"] * (torch.sparse.mm(Lap, o) ** 2).sum(1).mean()
                + 0.5 * (o**2).sum(1).mean()
            )
            opt.zero_grad()
            L.backward()
            opt.step()
        self.log(
            f"  stage3 offsets: loss {L.item():.4f}, |off|max {full_offsets(offs).norm(dim=1).max().item() * 1000:.1f} mm"
        )

        with torch.no_grad():
            o = full_offsets(offs)
            V = self.verts(rot, log_s, trans, ident, o)
            d_fwd, _ = nn_dist2(V[self.skin], self.src)
        return dict(
            rot=rot.detach(),
            log_s=log_s.detach(),
            trans=trans.detach(),
            ident=ident.detach(),
            offs=o.detach(),
            V=V,
            err=d_fwd.sqrt(),
        )

    def to_source_space(self, V: torch.Tensor) -> np.ndarray:
        return ((V - self.norm_offset) / self.norm_scale).cpu().numpy()


# ------------------------------------------------------------------------- bake
def bake_texture(
    gnm, verts_src_space: np.ndarray, target: trimesh.Trimesh, size: int
) -> np.ndarray:
    tris = np.asarray(gnm.triangles)
    tuv = np.asarray(gnm.triangle_uvs)  # (T,3,2)
    skin = gnm.vertex_group_mask("skin")
    keep = skin[tris].all(1)
    tris, tuv = tris[keep], tuv[keep]
    px = tuv * (size - 1)
    img = np.zeros((size, size, 3), np.float32)
    mask = np.zeros((size, size), bool)
    P_all, pix_all = [], []
    for t in range(len(tris)):
        a, b, c = px[t]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        q = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
        v0, v1, v2 = b - a, c - a, q - a
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        w1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
        w2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
        w0 = 1 - w1 - w2
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not inside.any():
            continue
        W = np.stack([w0, w1, w2], 1)[inside]
        P_all.append(W @ verts_src_space[tris[t]])
        pix_all.append(q[inside].astype(int))
    P = np.concatenate(P_all)
    pix = np.clip(np.concatenate(pix_all), 0, size - 1)
    col = sample_colors(target, P)
    img[size - 1 - pix[:, 1], pix[:, 0]] = col
    mask[size - 1 - pix[:, 1], pix[:, 0]] = True
    # dilate to hide UV seams
    for _ in range(8):
        grown = mask.copy()
        acc = np.zeros_like(img)
        cnt = np.zeros(mask.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            m = np.roll(mask, (dy, dx), (0, 1))
            acc += np.roll(img, (dy, dx), (0, 1)) * m[..., None]
            cnt += m
        new = (~mask) & (cnt > 0)
        img[new] = acc[new] / cnt[new][:, None]
        grown |= new
        mask = grown
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# -------------------------------------------------------------------------- main
def fit_file(
    src: Path,
    out_dir: Path,
    up="y",
    tex=2048,
    device=None,
    iters=(150, 400, 300),
    mode="realistic",
    n_samples=60000,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD
    )
    target = load_target(src, up)
    print(f"[{src.name}] {len(target.vertices)} verts, device {device}")
    fitter = Fitter(gnm, target, device, n_samples=n_samples)
    r = fitter.run(iters=iters, mode=mode)

    V_src = fitter.to_source_space(r["V"])
    stem = out_dir / f"{src.stem}_gnm_{mode}"
    out = lambda ext: stem.parent / (stem.name + ext)  # noqa: E731 (stems may contain dots)
    tex_name = None
    if tex:
        img = bake_texture(gnm, V_src, target, tex)
        tex_name = f"{stem.name}_albedo.png"
        Image.fromarray(img).save(out_dir / tex_name)
    write_obj(
        out(".obj"),
        V_src,
        np.asarray(gnm.quads),
        np.asarray(gnm.quad_uvs),
        tex_name,
    )

    head_size = (
        (r["V"][fitter.skin].max(0).values - r["V"][fitter.skin].min(0).values)
        .norm()
        .item()
    )
    err = r["err"] / head_size * 100  # % of head diagonal
    report = dict(
        source=src.name,
        seconds=round(time.time() - t0, 1),
        device=device,
        mode=mode,
        pose_loss=round(fitter.pose_loss, 4),
        err_mean_pct=round(err.mean().item(), 3),
        err_p95_pct=round(err.quantile(0.95).item(), 3),
        scale_to_source=1 / fitter.norm_scale * float(torch.exp(r["log_s"])),
    )
    np.savez(
        out(".npz"),
        identity=r["ident"].cpu().numpy(),
        offsets=r["offs"].cpu().numpy(),
        rotation=r["rot"].cpu().numpy(),
        log_scale=r["log_s"].cpu().numpy(),
        translation=r["trans"].cpu().numpy(),
        norm_scale=fitter.norm_scale,
        norm_offset=fitter.norm_offset.cpu().numpy(),
    )
    Path(out(".json")).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("src", type=Path, nargs="+")
    ap.add_argument("-o", "--out", type=Path, default=Path("data/output"))
    ap.add_argument(
        "--up", choices=["y", "z"], default="y", help="source up axis (glTF/Tripo: y)"
    )
    ap.add_argument("--tex", type=int, default=2048, help="albedo size, 0 = no bake")
    ap.add_argument("--device", default=None)
    ap.add_argument("--mode", choices=list(MODES), default="realistic",
                    help="realistic: plausible human (GNM stats); faithful: follow source shape")
    a = ap.parse_args()
    for s in a.src:
        fit_file(s, a.out, a.up, a.tex, a.device, mode=a.mode)


if __name__ == "__main__":
    main()
