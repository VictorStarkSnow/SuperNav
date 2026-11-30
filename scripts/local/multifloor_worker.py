"""Web worker for multi-floor navigation: scenes, layout, plan, and a simulated run (physics, video, plot).

A scene is a folder with building/building.json; with scene.xml it can also be simulated.
    demo                          data/go2/multifloor                 (prepare_multifloor_sim.py)
    <name>                        data/go2/multifloor/cases/<name>    (imported buildings)
"""

from pathlib import Path
import argparse, json, re, sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_map import POLICY_LIMITS, Building, suggest_route

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/go2/multifloor"


def scenes():
    found = {}
    if (BASE / "building/building.json").is_file():
        found["demo"] = BASE
    for path in sorted((BASE / "cases").glob("*/building/building.json")):
        if re.fullmatch(r"[A-Za-z0-9_-]{1,40}", path.parents[1].name):
            found[path.parents[1].name] = path.parents[1]
    return found


def layout():
    out = {}
    for name, folder in scenes().items():
        b = Building.load(folder / "building")
        if sum(int(f.free.sum()) for f in b.floors.values()) > 400_000:      # too large to draw cell by cell
            continue
        info = b.layout()
        # which connectors each simulated policy may take, and a default route for each (the map's own default,
        # made with the real-robot limits, may not exist: e.g. a house whose stairs are 17 cm)
        info["policies"] = {}
        for policy in POLICY_LIMITS:
            pb = Building.load(folder / "building").for_policy(policy)
            route = suggest_route(pb)
            info["policies"][policy] = {
                "max_riser": pb.limits.max_riser, "default": route,
                "refused": {c.id: {d: pb.limits.refuses(c, d) for d in ("up", "down")} for c in pb.connectors.values()}}
        for f, floor in zip(info["floors"], b.floors.values()):
            f["walls"] = [] if floor.walls is None else __import__("numpy").argwhere(floor.walls).tolist()
        info["simulated"] = (folder / "scene.xml").is_file()
        source = folder / "SOURCE.json"
        info["source"] = json.loads(source.read_text()) if source.is_file() else None
        out[name] = info
    return out


def load(request):
    folder = scenes().get(request.get("scene", "demo"))
    if folder is None:
        raise ValueError("场景不存在")
    return folder, Building.load(folder / "building")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["layout", "plan", "run"])
    p.add_argument("--request", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "layout":
        print(json.dumps(layout()))
        return
    request = json.loads(a.request.read_text())
    folder, building = load(request)
    building.for_policy(request.get("policy") or "moe")
    start, goal = request["start"], request["goal"]
    if a.action == "plan":
        print(json.dumps(building.plan((start["floor"], start["position"]), (goal["floor"], goal["position"]))))
        return
    state = a.out / "state.json"
    try:
        if not (folder / "scene.xml").is_file():
            raise ValueError("该场景只有地图，没有动力学仿真场景")
        import go2_multifloor_sim as sim
        from multifloor_plot import plot

        result = sim.run(request, a.out, video=True, assets=folder, localization=request.get("localization", "sensors"),
                         policy=request.get("policy") or "moe")
        plot(a.out, folder / "building")
        final = json.loads(state.read_text())
        final.update(run_id=a.out.name, recording_url=f"/multifloor-data/{a.out.name}/", result=result,
                     scene=request.get("scene", "demo"))
        if result["status"] != "reached":
            final.update(status="failed", message=f"未到达：{result['message'] or result['status']}")
        write(state, final)
    except Exception as exc:
        write(state, {"status": "failed", "message": str(exc), "run_id": a.out.name})
        raise


if __name__ == "__main__":
    main()
