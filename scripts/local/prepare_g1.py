"""Official G1 model plus the shared, already validated corridor collision assets."""

from pathlib import Path
import copy, json, xml.etree.ElementTree as E
import mujoco

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/g1"
OUT.mkdir(exist_ok=True)
source = ROOT / "third_party/unitree_mujoco/unitree_robots/g1"
r = E.parse(source / "g1_29dof.xml").getroot()
r.find("compiler").set("meshdir", str(source / "meshes"))
r.find("compiler").set("autolimits", "true")
E.SubElement(
    r, "option", timestep=".002", iterations="50", cone="elliptic", impratio="100"
)
v = E.SubElement(r, "visual")
E.SubElement(v, "global", offwidth="960", offheight="640")
w = r.find("worldbody")
E.SubElement(
    w,
    "light",
    pos="0 0 5",
    dir="0 0 -1",
    directional="true",
    diffuse=".8 .8 .8",
    ambient=".35 .35 .35",
)
# Display only the dedicated visual meshes; use named collision groups for contacts.
for body in w.iter("body"):
    for i, g in enumerate(body.findall("geom")):
        visual = g.get("contype") == "0" and g.get("conaffinity") == "0"
        g.set("group", "2" if visual else "3")
        if not visual:
            g.set("name", f"{body.get('name')}_collision_{i}")
            g.set("friction", ".8 .02 .01")
for i in range(4):
    E.SubElement(
        w,
        "geom",
        name=f"obstacle_{i}",
        type="box",
        size=".2 .2 .3",
        pos="0 0 -10",
        group="1",
        rgba=".95 .35 .08 1",
    )
render = copy.deepcopy(r)
E.SubElement(
    render.find("worldbody"), "camera", name="follow", pos="0 0 1.5", fovy="55"
)
E.ElementTree(render).write(OUT / "robot.xml")
flat = copy.deepcopy(r)
E.SubElement(
    flat.find("worldbody"),
    "geom",
    name="floor",
    type="plane",
    size="0 0 .1",
    friction=".8 .02 .01",
    rgba=".5 .5 .5 1",
)
E.ElementTree(flat).write(OUT / "flat.xml")
# Reuse exactly the same static measured prisms as Go2. No model-name dependency.
shared = E.parse(ROOT / "data/go2/full.xml").getroot()
for asset in shared.find("asset"):
    if (
        asset.get("name", "").startswith("scan_")
        or asset.get("name") == "corridor_visual"
    ):
        r.find("asset").append(copy.deepcopy(asset))
for geom in shared.find("worldbody").findall("geom"):
    if (
        geom.get("mesh", "").startswith("scan_")
        or geom.get("mesh") == "corridor_visual"
    ):
        w.append(copy.deepcopy(geom))
E.ElementTree(r).write(OUT / "full.xml")
print("Compiling G1 full model", flush=True)
m = mujoco.MjModel.from_xml_path(str(OUT / "full.xml"))
mujoco.mj_saveModel(m, str(OUT / "full.mjb"), None)
(OUT / "model.json").write_text(
    json.dumps(
        {
            "robot": "G1-29DOF",
            "joints": [m.joint(i).name for i in range(1, m.njnt)],
            "actuators": [m.actuator(i).name for i in range(m.nu)],
            "source": str(source / "g1_29dof.xml"),
            "collision_source": "data/go2/full.xml",
            "physics_hz": 500,
            "ngeom": m.ngeom,
        },
        indent=2,
    )
)
print("Saved G1", m.nq, m.nu, m.ngeom, flush=True)
