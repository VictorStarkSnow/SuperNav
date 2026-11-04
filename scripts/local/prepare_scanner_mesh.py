"""Prepare measured scanner mesh for Habitat (+Y up), retaining source coordinates."""

from pathlib import Path
import argparse, hashlib, json, re
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.job
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    source = root / "model/mesh/scene_mesh.ply"
    match = re.search(
        r"IMU Initials: Gravity: ([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)",
        (root / "extract.log").read_text(),
    )
    if not match:
        raise RuntimeError("Missing initialized gravity; do not guess scene up")
    g = np.array([float(x) for x in match.groups()])
    up = -g / np.linalg.norm(g)
    config = (root / "export/_upstream_fast_livo/calibrated-lidar.yaml").read_text()
    if not re.search(r"gravity_align_en:\s*false", config):
        raise RuntimeError("Input may already be gravity aligned")
    R = Rotation.align_vectors([[0, 0, 1]], [up])[0].as_matrix()
    pc = o3d.io.read_point_cloud(
        str(root / "export/sparse/0/points3D.ply")
    ).voxel_down_sample(0.05)
    pc.rotate(R, center=(0, 0, 0))
    xyz = np.asarray(pc.points)
    # Scanner starts near the floor; choose the large surface below the median path.
    traj = np.loadtxt(root / "export/info/body_trajectory.txt")
    path = traj[:, 1:4] @ R.T
    low = pc.select_by_index(np.flatnonzero(xyz[:, 2] < np.median(path[:, 2]) - 0.5))
    o3d.utility.random.seed(7)
    plane, ids = low.segment_plane(0.04, 3, 3000)
    plane = np.array(plane)
    if plane[2] < 0:
        plane = -plane
    floor_angle = float(np.degrees(np.arccos(np.clip(plane[2], -1, 1))))
    if floor_angle > 3 or len(ids) < 10000:
        raise RuntimeError(f"Floor disagrees with IMU: {floor_angle}, {len(ids)}")
    floor_z = -plane[3] / plane[2]
    T = np.eye(4)
    T[:3, :3] = R
    T[2, 3] = -floor_z
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    habitat = H @ T
    mesh = o3d.io.read_triangle_mesh(str(source))
    mesh.transform(T)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "scene_z_up.ply"), mesh)
    mesh.transform(H)
    mesh.compute_vertex_normals()

    def glb(m, path, colored):
        colors = (
            (np.clip(np.asarray(m.vertex_colors), 0, 1) * 255).astype(np.uint8)
            if colored
            else None
        )
        tm = trimesh.Trimesh(
            vertices=np.asarray(m.vertices),
            faces=np.asarray(m.triangles),
            vertex_normals=np.asarray(m.vertex_normals),
            vertex_colors=colors,
            process=False,
        )
        tm.export(path)

    glb(mesh, out / "scene_render.glb", True)
    # Static concave mesh: never a global convex hull, which would seal the corridor.
    collision = mesh.simplify_quadric_decimation(
        200000, maximum_error=0.0004, boundary_weight=10
    )
    collision.remove_degenerate_triangles()
    collision.remove_duplicated_triangles()
    collision.remove_unreferenced_vertices()
    collision.compute_vertex_normals()
    glb(collision, out / "scene_collision.glb", False)
    stage = {
        "render_asset": "scene_render.glb",
        "collision_asset": "scene_collision.glb",
        "up": [0, 1, 0],
        "front": [0, 0, -1],
        "units_to_meters": 1.0,
        "margin": 0.01,
        "friction_coefficient": 0.8,
        "restitution_coefficient": 0.0,
    }
    (out / "zoulang.stage_config.json").write_text(json.dumps(stage, indent=2))
    physics = {
        "physics_simulator": "bullet",
        "timestep": 1 / 120,
        "gravity": [0, -9.81, 0],
        "friction_coefficient": 0.8,
        "restitution_coefficient": 0.0,
    }
    (out / "physics_config.json").write_text(json.dumps(physics, indent=2))
    path_h = (np.c_[traj[:, 1:4], np.ones(len(traj))] @ habitat.T)[:, :3]
    np.savetxt(
        out / "body_trajectory_habitat.txt",
        np.c_[traj[:, 0], path_h],
        header="timestamp x y z (+Y up, meters)",
    )
    report = dict(
        source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        gravity_source=str(root / "extract.log"),
        gravity_original=g.tolist(),
        up_original=up.tolist(),
        gravity_rotation_degrees=float(np.degrees(np.arccos(up[2]))),
        floor_plane_after_gravity_rotation=plane.tolist(),
        floor_inliers=len(ids),
        floor_gravity_disagreement_degrees=floor_angle,
        floor_height_before_translation_m=float(floor_z),
        original_to_z_up=T.tolist(),
        original_to_habitat=habitat.tolist(),
        habitat_to_original=np.linalg.inv(habitat).tolist(),
        render_vertices=len(mesh.vertices),
        render_triangles=len(mesh.triangles),
        collision_vertices=len(collision.vertices),
        collision_triangles=len(collision.triangles),
        units="meters",
        habitat_up="+Y",
        limitations=[
            "Measured surfaces have holes; unseen areas are not synthesized.",
            "Static concave triangle collider; dynamic robot articulation is not supplied.",
            "Ground level is the dominant floor plane intercept; local floor drift/slopes are retained.",
        ],
    )
    (out / "alignment.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
