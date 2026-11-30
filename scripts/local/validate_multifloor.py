"""Run a fixed set of multi-floor routes in the MuJoCo simulation and write the results.

    python scripts/local/validate_multifloor.py --policy moe --seed 0     # -> data/go2/multifloor/validation-moe-s0.json
    ... --localization truth          # the simulator's pose instead of odometry + lidar (walking only)
"""

from pathlib import Path
import json, subprocess, sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/go2/multifloor"
CASES = {
    "up_F1_F3": (("F1", [1.5, 6.5]), ("F3", [1.3, 2.0])),
    "down_F3_F1": (("F3", [1.3, 2.0]), ("F1", [1.5, 6.5])),
    "up_F1_F2": (("F1", [3.0, 1.0]), ("F2", [2.0, 6.5])),
    "up_F2_F3": (("F2", [11.0, 6.0]), ("F3", [7.0, 7.0])),
    "down_F2_F1": (("F2", [2.0, 1.5]), ("F1", [11.5, 6.5])),
    "up_F1_F3_far": (("F1", [12.0, 7.0]), ("F3", [12.0, 4.0])),
    "same_F2": (("F2", [1.5, 6.5]), ("F2", [11.0, 5.0])),
    "down_F3_F2": (("F3", [6.0, 1.0]), ("F2", [1.0, 1.0])),
}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="moe", choices=["rough", "moe"])
    parser.add_argument("--seed", type=int, default=0, help="sensor noise and bias")
    parser.add_argument("--ideal-sensors", action="store_true")
    parser.add_argument("--localization", default="sensors", choices=["sensors", "truth"],
                        help="sensors: the real robot's Navigator on leg odometry and the emulated lidar; truth: walking only")
    args = parser.parse_args()
    policy = args.policy
    tag = policy + ("-ideal" if args.ideal_sensors else f"-s{args.seed}") + ("-truth" if args.localization == "truth" else "")
    procs = {}
    for name, (start, goal) in CASES.items():
        run = OUT / "runs" / f"validate-{tag}-{name}"
        run.mkdir(parents=True, exist_ok=True)
        request = run / "request.json"
        request.write_text(json.dumps({"start": {"floor": start[0], "position": start[1]},
                                       "goal": {"floor": goal[0], "position": goal[1]}}))
        procs[name] = (run, subprocess.Popen([sys.executable, str(ROOT / "scripts/local/go2_multifloor_sim.py"),
                                             "--request", str(request), "--out", str(run), "--policy", policy, "--seed", str(args.seed),
                                              "--localization", args.localization]
                                            + (["--ideal-sensors"] if args.ideal_sensors else []),
                                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
    results = {}
    for name, (run, proc) in procs.items():
        err = proc.communicate()[1]
        summary = run / "summary.json"
        if not summary.exists():
            results[name] = {"status": "error", "message": err.strip().splitlines()[-1] if err.strip() else ""}
            continue
        s = json.loads(summary.read_text())
        results[name] = {k: s[k] for k in ("status", "message", "floors", "final_floor", "sim_seconds", "path_length_m",
                                           "planned_m", "climb_m", "goal_error_m", "max_tilt_deg")}
        results[name]["backoffs"] = sum(1 for e in s["events"] if e["mode"] == "backoff")
        if "localization_error_m" in s:
            results[name]["localization_error_m"] = s["localization_error_m"]
            results[name]["obstacle_stop_steps"] = s["obstacle_stop_steps"]
    (OUT / f"validation-{tag}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for name, r in results.items():
        print(f"{name:14s} {r['status']:8s} " + (f"{'→'.join(r['floors'])}  {r['sim_seconds']:.0f} s  {r['path_length_m']:.1f} m  "
              f"climb {r['climb_m']:+.2f} m  goal err {r['goal_error_m']:.2f} m  tilt {r['max_tilt_deg']:.0f}°  "
              f"backoffs {r['backoffs']}  "
              + (f"loc {r['localization_error_m']['mean'] * 100:.0f}/{r['localization_error_m']['max'] * 100:.0f} cm  "
                 f"yaw {r['localization_error_m']['max_yaw_deg']:.0f}°  " if "localization_error_m" in r else "")
              + f"{r['message'] if r['status'] != 'reached' else ''}" if "floors" in r else r["message"]))
    print(sum(r["status"] == "reached" for r in results.values()), "/", len(results), "reached")
