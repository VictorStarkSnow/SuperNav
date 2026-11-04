"""Build a measured corridor section as individual convex triangular prisms.
Habitat (x,y,z) -> MuJoCo (x,-z,y). No global hull or synthetic floor.
"""

from pathlib import Path
import json, xml.etree.ElementTree as E
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/go2"
OUT.mkdir(exist_ok=True)
robot = ROOT / "third_party/unitree_mujoco/unitree_robots/go2"
r = E.parse(robot / "go2.xml").getroot()
r.find("compiler").set("meshdir", str(robot / "assets"))
r.find("option").set("timestep", "0.002")
r.find("option").set("iterations", "40")
# Match the public Isaac Lab policy's actuator model.
for j in r.findall(".//default/joint"):
    j.set("damping", "0")
    j.set("armature", "0.01")
    j.set("frictionloss", "0")
for g in r.findall(".//default/geom"):
    g.set("friction", "0.8 0.02 0.01")
for m in r.findall(".//default/motor"):
    m.set("ctrlrange", "-23.5 23.5")
E.SubElement(r, "visual")
E.SubElement(r.find("visual"), "global", offwidth="960", offheight="640")
w = r.find("worldbody")
E.SubElement(
    w,
    "light",
    pos="-4 19 5",
    dir="0 0 -1",
    directional="true",
    diffuse=".8 .8 .8",
    ambient=".35 .35 .35",
)
# Flat scene used only as a separate policy smoke test.
flat = E.fromstring(E.tostring(r))
E.SubElement(
    flat.find("worldbody"),
    "geom",
    name="test_floor",
    type="plane",
    size="0 0 .1",
    rgba=".4 .45 .5 1",
)
E.ElementTree(flat).write(OUT / "flat.xml")
mesh = trimesh.load(ROOT / "data/scanner/zoulang/scene_collision.glb", force="mesh")
v = np.asarray(mesh.vertices)[:, [0, 2, 1]].copy()
v[:, 1] *= -1
faces = mesh.faces
route = np.array(json.loads((OUT / "route.json").read_text()))[:, [0, 2, 1]]
route[:, 1] *= -1
start = route[0]
direction = route[1, :2] - start[:2]
direction /= np.linalg.norm(direction)
goal = start.copy()
goal[:2] += direction * 5.0
tri = v[faces]
cent = tri.mean(axis=1)
mask = (
    (cent[:, 0] > start[0] - 1.5)
    & (cent[:, 0] < goal[0] + 1.5)
    & (cent[:, 1] > 18)
    & (cent[:, 1] < 22)
    & (cent[:, 2] > -0.7)
    & (cent[:, 2] < 2.2)
)
tri = tri[mask]
asset = r.find("asset")
# Render this same local section; each contact prism preserves a measured triangle.
local = trimesh.Trimesh(vertices=v, faces=faces[mask], process=False)
local.remove_unreferenced_vertices()
local.export(OUT / "corridor.obj")
E.SubElement(asset, "mesh", name="corridor_visual", file=str(OUT / "corridor.obj"))
E.SubElement(
    w,
    "geom",
    type="mesh",
    mesh="corridor_visual",
    contype="0",
    conaffinity="0",
    group="2",
    rgba=".62 .68 .72 1",
)
count = 0
for t in tri:
    n = np.cross(t[1] - t[0], t[2] - t[0])
    norm = np.linalg.norm(n)
    if norm < 1e-8:
        continue
    n /= norm
    # Symmetric 4mm thickness avoids assumptions about scan winding.
    vertices = np.concatenate([t + n * 0.002, t - n * 0.002])
    name = f"scan_{count}"
    E.SubElement(
        asset, "mesh", name=name, vertex=" ".join(f"{x:.7g}" for x in vertices.ravel())
    )
    E.SubElement(
        w,
        "geom",
        type="mesh",
        mesh=name,
        group="3",
        rgba=".5 .5 .5 0",
        friction=".8 .02 .01",
        condim="3",
    )
    count += 1
E.ElementTree(r).write(OUT / "corridor.xml")
meta = {
    "start": start.tolist(),
    "goal": goal.tolist(),
    "heading": float(np.arctan2(direction[1], direction[0])),
    "collision_prisms": count,
    "transform": "[x,y,z]_habitat -> [x,-z,y]_mujoco",
    "thickness_m": 0.004,
    "scope": "first 5 metres, local cropped measured collision mesh; no added floor",
}
(OUT / "scene.json").write_text(json.dumps(meta, indent=2))
print(meta)
