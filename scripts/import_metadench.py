"""Convert a Meta_Dench geometry dump (geo_*.json from MetaHuman Creator export,
UE units = cm, Z-up) to OBJ for lesman.fit.

Usage:
  uv run python scripts/import_metadench.py <geo_after.json> [-o data/input/metadench_face.obj]
"""

import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("geo", type=Path)
ap.add_argument("-o", "--out", type=Path, default=Path("data/input/metadench_face.obj"))
ap.add_argument("--part", default="face")
a = ap.parse_args()

d = json.loads(a.geo.read_text())[a.part]
v = np.asarray(d["v"], float)
t = np.asarray(d["t"], int).reshape(-1, 3)
print(
    f"{a.part}: {len(v)} verts, {len(t)} tris, bbox cm {v.min(0).round(1)} .. {v.max(0).round(1)}, asset {d.get('asset')}"
)
a.out.parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w") as f:
    f.write(f"# from {a.geo.name} {d.get('asset')} (UE cm, Z-up)\n")
    f.writelines(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in v)
    f.writelines(f"f {i + 1} {j + 1} {k + 1}\n" for i, j, k in t)
print("->", a.out)
