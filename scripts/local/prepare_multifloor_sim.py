"""Write the multi-floor demo: navigation map (data/go2/multifloor/building) + MuJoCo scene with the Go2.

Both come from multifloor_demo.build_demo(), so the map and the collision geometry cannot disagree.
Run with the supernav-go2 environment (mujoco); needs third_party/unitree_mujoco.
"""

from pathlib import Path
import argparse, json, sys, xml.etree.ElementTree as E

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_demo import build_demo

ROOT = Path(__file__).resolve().parents[2]
SCENE_GROUP = 4          # slabs and steps: the ground the height scan sees
WALL_GROUP = 5           # walls: collide, but are not ground (the policy was trained without walls)
COLORS = {"slab": ".78 .78 .74 1", "step": ".72 .55 .36 1", "wall": ".55 .65 .78 .22"}


def robot_xml():
    """official Go2 MJCF with the actuator model of the public Isaac Lab policies (as prepare_go2_full.py)"""
    robot = ROOT / "third_party/unitree_mujoco/unitree_robots/go2"
    r = E.parse(robot / "go2.xml").getroot()
    r.find("compiler").set("meshdir", str((robot / "assets").resolve()))
    r.find("option").set("timestep", "0.002")
    r.find("option").set("iterations", "40")
    for j in r.findall(".//default/joint"):
        j.set("damping", "0")
        j.set("armature", "0.01")
        j.set("frictionloss", "0")
    for g in r.findall(".//default/geom"):
        g.set("friction", "0.8 0.02 0.01")
    for m in r.findall(".//default/motor"):
        m.set("ctrlrange", "-23.5 23.5")
    visual = E.SubElement(r, "visual")
    E.SubElement(visual, "global", offwidth="1280", offheight="720")
    E.SubElement(visual, "headlight", ambient=".45 .45 .45", diffuse=".6 .6 .6", specular="0 0 0")
    E.SubElement(visual, "map", zfar="80")
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--riser", type=float, default=0.15)
    p.add_argument("--tread", type=float, default=0.30)
    p.add_argument("--out", type=Path, default=ROOT / "data/go2/multifloor")
    a = p.parse_args()
    building, boxes, meta = build_demo(a.levels, a.riser, a.tread)
    a.out.mkdir(parents=True, exist_ok=True)
    building.save(a.out / "building")
    r = robot_xml()
    w = r.find("worldbody")
    for i, b in enumerate(boxes):
        E.SubElement(w, "geom", name=f"{b['kind']}_{i}", type="box",
                     group=str(WALL_GROUP if b["kind"] == "wall" else SCENE_GROUP),
                     pos=" ".join(f"{v:.5g}" for v in b["center"]), size=" ".join(f"{v:.5g}" for v in b["half"]),
                     rgba=COLORS[b["kind"]], friction=".8 .02 .01")
    E.ElementTree(r).write(a.out / "scene.xml")
    (a.out / "scene.json").write_text(json.dumps({**meta, "boxes": len(boxes), "scene_group": SCENE_GROUP}, ensure_ascii=False, indent=1))
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(a.out / "scene.xml"))
    print("building:", {f.id: int(f.free.sum()) for f in building.floors.values()}, "connectors:", list(building.connectors))
    print("MuJoCo scene:", a.out / "scene.xml", model.ngeom, "geoms")


if __name__ == "__main__":
    main()
