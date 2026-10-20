"""Multi-frame GNM fit from an iPhone TrueDepth capture (MetaHuman Animator take).

Head and phone may both move: each frame gets its own rigid head pose, the
shape (GNM identity + scale) is shared by all frames.

  1. back-project depth frames (cm) -> point clouds, drop flying edge pixels
  2. track head pose frame-to-frame (template shape)
  3. joint fit on keyframes: identity (clamped to +-3 sigma) + all poses
  4. optional fine detail offsets (capped)
Hair: points outside the scalp count weakly (hair sits on top of the skull),
points inside the scalp count fully (the skull cannot be smaller than the data).

Usage
  uv run python -m lesman.fuse data/input/metadench_capture [-o data/output/capture] [--stride 2]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import OpenEXR
import torch

from gnm.shape import gnm_numpy
from lesman.fit import HEAD_ID_DIMS, axis_angle_to_matrix, uniform_laplacian, write_obj

F32 = torch.float32


# ------------------------------------------------------------------ data
def load_intrinsics(take: Path):
    cal = json.loads((take / "calibration.json").read_text())
    c = next(c for c in cal["Calibrations"] if c["CameraId"] == "Depth")
    W, H = c["Dimensions"]["Width"], c["Dimensions"]["Height"]
    fx, fy = c["FocalLength"][0] * W, c["FocalLength"][1] * H
    cx, cy = c["PrincipalPoint"][0] * W, c["PrincipalPoint"][1] * H
    return W, H, fx, fy, cx, cy


def depth_to_points(path: Path, K, max_pts=6000, rng=None):
    W, H, fx, fy, cx, cy = K
    Z = OpenEXR.File(str(path)).parts[0].channels["Y"].pixels.astype(np.float32)
    valid = Z > 1.0
    # flying pixels on silhouettes: large local depth range
    pad = np.pad(np.where(valid, Z, np.nan), 1, constant_values=np.nan)
    win = np.stack(
        [pad[dy : dy + H, dx : dx + W] for dy in range(3) for dx in range(3)]
    )
    with np.errstate(all="ignore"):
        rngz = np.nanmax(win, 0) - np.nanmin(win, 0)
    valid &= rngz < 0.8
    if valid.sum() < 500:
        return None
    # keep the near layer (head + shoulders), drop anything far behind
    zn = np.percentile(Z[valid], 2)
    valid &= Z < zn + 30
    v, u = np.nonzero(valid)
    z = Z[v, u]
    # camera (x right, y down, z fwd) -> GNM-like (x right, y up, z towards camera)
    P = np.stack([(u - cx) * z / fx, -(v - cy) * z / fy, -z], 1)
    # crop: head is the top part of the silhouette; keep 40 cm below the top
    P = P[P[:, 1] > P[:, 1].max() - 40]
    if rng is not None and len(P) > max_pts:
        P = P[rng.choice(len(P), max_pts, replace=False)]
    return P.astype(np.float32)


# ----------------------------------------------------------------- model
class Model:
    def __init__(self, gnm, dev):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=F32, device=dev)
        self.gnm, self.dev = gnm, dev
        self.T = t(gnm.template_vertex_positions)
        self.B = t(gnm.vertex_identity_basis[:HEAD_ID_DIMS])
        self.skin = torch.as_tensor(gnm.vertex_group_mask("skin_exterior"), device=dev)
        self.skin_idx = torch.nonzero(self.skin).squeeze(1)
        y = self.T[:, 1]
        ny = (y - y[self.skin].min()) / (y[self.skin].max() - y[self.skin].min())
        face = t(gnm.vertex_group_mask("hockey_mask")) > 0.5
        ears = t(gnm.vertex_group_mask("ears")) > 0.5
        self.scalp = (~face) & (~ears) & (ny > 0.45)  # hair may cover these
        self.neck = ny < 0.15
        self.tris = torch.as_tensor(np.asarray(gnm.triangles), device=dev)

    def shape(self, ident, offs=None):
        V = self.T + torch.einsum("i,ivc->vc", ident, self.B)
        return V if offs is None else V + offs

    def normals(self, V):
        f = self.tris
        fn = torch.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]], dim=1)
        n = (
            torch.zeros_like(V)
            .index_add_(0, f[:, 0], fn)
            .index_add_(0, f[:, 1], fn)
            .index_add_(0, f[:, 2], fn)
        )
        return n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)


def pose_apply(V, rot, trans, log_s):
    """model (GNM metres) -> camera cm."""
    return 100.0 * torch.exp(log_s) * V @ axis_angle_to_matrix(rot).T + trans


def frame_loss(model, Vw, Nw, P, sigma, hair_w=0.08):
    """Robust point-to-plane data->model term for one frame (P in cm)."""
    Vs, Ns = Vw[model.skin_idx], Nw[model.skin_idx]
    with torch.no_grad():
        j = torch.cdist(P, Vs).argmin(1)
    d = P - Vs[j]
    r = (d * Ns[j]).sum(1)  # + = data outside the skin
    dist2 = (d * d).sum(1)
    vi = model.skin_idx[j]
    # visibility: model normal must face the camera (camera at origin looking -z)
    vis = (Ns[j] * (-Vs[j])).sum(1) > 0
    w = vis.float()
    w = torch.where(model.scalp[vi] & (r > 0), w * hair_w, w)  # hair outside the scalp
    w = torch.where(model.neck[vi], w * 0.3, w)
    w = torch.where(
        dist2 > (4 * sigma) ** 2 * 4, torch.zeros_like(w), w
    )  # shoulders, background
    rho = r * r / (r * r + sigma * sigma)
    # points with no valid match (moved off the model) cost like a full outlier,
    # otherwise an empty overlap would look like a perfect fit
    unmatched = (w == 0).float().sum()
    L = ((w * rho).sum() + 0.5 * unmatched) / (w.sum() + unmatched).clamp_min(1.0)
    mad = (w * r.abs()).sum() / w.sum().clamp_min(1.0)
    return L, mad


# ------------------------------------------------------------------ fit
def init_pose(P, dev):
    """Front-facing init: head top + 13 cm down, centred on the near points."""
    top = P[:, 1].max()
    head = P[P[:, 1] > top - 25]
    # nose tip = nearest point (GNM nose tip z≈14 cm); y is set by the caller from the crown
    t = np.array(
        [np.median(head[:, 0]), 0.0, np.percentile(head[:, 2], 99) - 14.0], np.float32
    )
    return (
        torch.zeros(3, device=dev, dtype=F32),
        torch.tensor(t, device=dev, dtype=F32),
        torch.zeros((), device=dev, dtype=F32),
    )


def _opt_pose(model, V, N, P, log_s, rot0, trans0, iters):
    rot = rot0.detach().clone().requires_grad_()
    trans = trans0.detach().clone().requires_grad_()
    opt = torch.optim.Adam([{"params": [rot], "lr": 0.02}, {"params": [trans], "lr": 0.3}])
    for it in range(iters):
        R = axis_angle_to_matrix(rot)
        L, mad = frame_loss(model, 100.0 * torch.exp(log_s) * V @ R.T + trans, N @ R.T, P,
                            sigma=1.5 if it < iters // 2 else 0.6)
        opt.zero_grad()
        L.backward()
        opt.step()
    return rot.detach(), trans.detach(), L.item(), mad.item()


def _yawed(rot, deg):
    """Compose an extra yaw (about the vertical axis) onto an axis-angle rotation."""
    R = axis_angle_to_matrix(rot).cpu().numpy()
    a = np.deg2rad(deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    from scipy.spatial.transform import Rotation
    return torch.as_tensor(Rotation.from_matrix(Ry @ R).as_rotvec(), dtype=F32, device=rot.device)


def track(model, frames, dev, ident, log_s, iters=60, retry_cm=0.9, log=print):
    """Sequential pose tracking; each frame starts from the previous pose.
    When the residual is bad, also try yaw +-90/180 restarts (fast turns, back of head)."""
    V = model.shape(ident)
    N = model.normals(V)
    rot, trans, _ = init_pose(frames[0][1], dev)
    with torch.no_grad():  # model crown meets the data top
        crown = (100 * torch.exp(log_s) * V[model.skin][:, 1].max()).item()
        trans[1] = float(frames[0][1][:, 1].max()) - crown
    poses, restarts = [], 0
    for k, (name, Pn) in enumerate(frames):
        P = torch.as_tensor(Pn, device=dev)
        best = _opt_pose(model, V, N, P, log_s, rot, trans, iters if k else iters * 5)
        if best[3] > retry_cm:
            for deg in (90, -90, 180, 45, -45):
                c = _opt_pose(model, V, N, P, log_s, _yawed(rot, deg), trans, iters * 2)
                if c[2] < 0.85 * best[2]:
                    best = c
            restarts += 1
        rot, trans = best[0], best[1]
        poses.append(best)
        if k % 50 == 0:
            log(f"  track {k:4d}/{len(frames)} {name}: loss {best[2]:.3f} |r| {best[3] * 10:.1f} mm "
                f"yaw~{np.degrees(rot[1].item()):+.0f}")
    mads = np.array([p[3] for p in poses])
    log(f"  tracking: {restarts} restarts, |r| median {np.median(mads) * 10:.1f} mm, p90 {np.quantile(mads, .9) * 10:.1f} mm")
    return poses


def joint_fit(
    model, frames, poses, dev, iters=600, id_clamp=3.0, id_prior=3e-2, log=print,
    keep=None, ident0=None, log_s0=None,
):
    if keep is None:
        mads = np.array([p[3] for p in poses])
        keep = [k for k, m in enumerate(mads) if m <= max(np.quantile(mads, 0.6), 0.6) and m < 1.2]
    log(f"  joint fit on {len(keep)} frames")
    Ps = [torch.as_tensor(frames[k][1], device=dev) for k in keep]
    rots = torch.stack([poses[k][0] for k in keep]).requires_grad_()
    trs = torch.stack([poses[k][1] for k in keep]).requires_grad_()
    ident = (torch.zeros(HEAD_ID_DIMS, device=dev) if ident0 is None else ident0.clone()).requires_grad_()
    log_s = (torch.zeros((), device=dev) if log_s0 is None else log_s0.clone()).requires_grad_()
    opt = torch.optim.Adam(
        [
            {"params": [ident], "lr": 0.03},
            {"params": [log_s], "lr": 0.003},
            {"params": [rots], "lr": 0.003},
            {"params": [trs], "lr": 0.03},
        ]
    )
    B = 24
    rng = np.random.default_rng(0)
    for it in range(iters):
        V = model.shape(ident)
        N = model.normals(V)
        sig = 0.5 if it < iters // 2 else 0.25
        batch = rng.choice(len(keep), min(B, len(keep)), replace=False)
        L = 0
        for b in batch:
            R = axis_angle_to_matrix(rots[b])
            l, _ = frame_loss(
                model, 100.0 * torch.exp(log_s) * V @ R.T + trs[b], N @ R.T, Ps[b], sig
            )
            L = L + l
        L = L / len(batch) + id_prior * (ident**2).mean()
        opt.zero_grad()
        L.backward()
        opt.step()
        with torch.no_grad():
            ident.clamp_(-id_clamp, id_clamp)
        if it % 100 == 0 or it == iters - 1:
            log(
                f"  joint {it:4d}: loss {L.item():.4f} scale {torch.exp(log_s).item():.3f} |id|max {ident.abs().max().item():.2f}"
            )
    # per-frame residuals with the final shape
    with torch.no_grad():
        V = model.shape(ident)
        N = model.normals(V)
        res = []
        for b in range(len(keep)):
            R = axis_angle_to_matrix(rots[b])
            _, mad = frame_loss(
                model, 100.0 * torch.exp(log_s) * V @ R.T + trs[b], N @ R.T, Ps[b], 0.25
            )
            res.append(mad.item())
    return dict(
        ident=ident.detach(),
        log_s=log_s.detach(),
        rots=rots.detach(),
        trs=trs.detach(),
        keep=keep,
        res=np.array(res),
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "take", type=Path, help="folder with calibration.json and depth/*.exr"
    )
    ap.add_argument("-o", "--out", type=Path, default=Path("data/output/capture"))
    ap.add_argument(
        "--stride", type=int, default=2, help="use every Nth depth frame for tracking"
    )
    ap.add_argument(
        "--key",
        type=int,
        default=4,
        help="every Nth tracked frame goes to the joint fit",
    )
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10**9)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    K = load_intrinsics(a.take)
    files = sorted((a.take / "depth").glob("*.exr"))[a.first : a.last : a.stride]
    rng = np.random.default_rng(0)
    frames = []
    for f in files:
        P = depth_to_points(f, K, rng=rng)
        if P is not None:
            frames.append((f.stem, P))
    print(f"{len(frames)} frames, intrinsics fx={K[2]:.1f} fy={K[3]:.1f}, device {dev}")

    gnm = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V3, variant=gnm_numpy.GNMVariant.HEAD
    )
    model = Model(gnm, dev)
    zero = torch.zeros(HEAD_ID_DIMS, device=dev)
    kidx = list(range(0, len(frames), a.key))
    kf = [frames[k] for k in kidx]
    ident, log_s = zero, torch.zeros((), device=dev)
    for rnd in range(2):
        print(f"round {rnd + 1}: tracking")
        poses = track(model, frames, dev, ident, log_s)
        r = joint_fit(model, kf, [poses[k] for k in kidx], dev, iters=400 if rnd == 0 else 800,
                      ident0=ident, log_s0=log_s)
        ident, log_s = r["ident"], r["log_s"]

    # outputs: canonical shape (GNM frame, cm) + fused cloud in the same frame
    s = 100.0 * torch.exp(r["log_s"])
    V = (s * model.shape(r["ident"])).cpu().numpy()
    write_obj(
        a.out / "capture_gnm.obj",
        V,
        np.asarray(gnm.quads),
        np.asarray(gnm.quad_uvs),
        None,
    )
    cloud = []
    for i, k in enumerate(r["keep"]):
        R = axis_angle_to_matrix(r["rots"][i]).cpu().numpy()
        P = (
            kf[k][1] - r["trs"][i].cpu().numpy()
        ) @ R  # inverse rigid: camera -> canonical (scaled cm)
        cloud.append(P)
    cloud = np.concatenate(cloud)
    np.save(a.out / "capture_cloud_cm.npy", cloud.astype(np.float32))
    np.savez(
        a.out / "capture_gnm.npz",
        identity=r["ident"].cpu().numpy(),
        scale=float(s),
        frames=np.array([kf[k][0] for k in r["keep"]]),
        residual_cm=r["res"],
    )
    rep = dict(
        frames_tracked=len(frames),
        frames_fit=len(r["keep"]),
        scale_cm_per_m=float(s),
        residual_mm_median=float(np.median(r["res"]) * 10),
        residual_mm_p90=float(np.quantile(r["res"], 0.9) * 10),
        id_absmax=float(r["ident"].abs().max()),
        seconds=round(time.time() - t0, 1),
    )
    (a.out / "capture_gnm.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
