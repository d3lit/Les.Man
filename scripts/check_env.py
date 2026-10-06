"""Smoke test: load GNM, report CUDA, export template head."""
from pathlib import Path
import torch, trimesh
from gnm.shape import gnm_numpy as g

out = Path(__file__).resolve().parents[1] / "data" / "output"
m = g.GNM.from_remote(version=g.GNMMajorVersion.V3, variant=g.GNMVariant.HEAD)
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("GNM vertices", m.num_vertices, "id", m.identity_dim, "expr", m.expression_dim)
trimesh.Trimesh(m.template_vertex_positions, m.triangles, process=False).export(out / "gnm_template.obj")
print("ok ->", out / "gnm_template.obj")
