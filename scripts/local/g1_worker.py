"""Isolated G1 web worker: plan, physics, foreground, Gaussian composition."""

from supernav.local_runtime import environment_python
from pathlib import Path
import argparse, json, os, subprocess, sys, shutil
from go2_planner import Planner

ROOT = Path(__file__).resolve().parents[2]


def write(p, d):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, ensure_ascii=False))
    t.replace(p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["layout", "plan", "run"])
    p.add_argument("--request", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    request = json.loads(a.request.read_text()) if a.request else {}
    planner = Planner(request.get("obstacles", []))
    if a.action == "layout":
        print(json.dumps(planner.layout()))
        return
    if a.action == "plan":
        print(json.dumps(planner.plan(request["goal"])))
        return
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    state = out / "state.json"
    try:
        route = planner.plan(request["goal"])
        write(out / "plan.json", route)
        from navigate_g1 import run

        result = run(route, out, live=True)
        if result["status"] != "reached":
            raise RuntimeError("动力学未到达：" + result["status"])
        write(
            state,
            {
                "status": "rendering",
                "stage": "foreground",
                "message": "导航完成，渲染机器人及逐帧相机/深度",
                "sim_seconds": result["sim_seconds"],
            },
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/local/render_go2_foreground.py"),
                "--robot",
                "g1",
                "--out",
                str(out),
            ],
            check=True,
        )
        write(
            state,
            {
                "status": "rendering",
                "stage": "gaussian",
                "message": "合成 Habitat-GS 高斯画面与遮挡关系",
                "sim_seconds": result["sim_seconds"],
            },
        )
        subprocess.run(
            [
                environment_python("habitat-gs"),
                str(ROOT / "scripts/local/render_go2_gaussians.py"),
                "--out",
                str(out),
            ],
            check=True,
        )
        result = json.loads((out / "summary.json").read_text())
        # Publish completed assets only; historical UUID directories remain replayable.
        latest = ROOT / "data/g1/latest"
        latest.mkdir(exist_ok=True)
        for name in [
            "rollout.mp4",
            "preview.jpg",
            "trajectory.json",
            "composition.json",
            "camera.json",
            "summary.json",
        ]:
            target = latest / name
            temp = latest / (name + ".tmp")
            shutil.copyfile(out / name, temp)
            temp.replace(target)
        write(
            state,
            {
                "status": "completed",
                "stage": "complete",
                "message": "G1 已到达；高斯合成回放已保存",
                "run_id": out.name,
                "recording_url": f"/g1-data/{out.name}/",
                "result": result,
            },
        )
        shutil.rmtree(out / "foreground")
    except Exception as exc:
        write(state, {"status": "failed", "message": str(exc), "run_id": out.name})
        raise


if __name__ == "__main__":
    main()
