"""Go2 walks a multi-floor route in MuJoCo with real joint dynamics (no base teleport after the start).

    multifloor_map.Building.plan ─► multifloor_nav.RouteFollower ─► (vx, wz) ─► rough-terrain RL policy (50 Hz)
        ─► 12 joint PD torques ─► MuJoCo (500 Hz) ─► base pose ─► RouteFollower ...

Locomotion: the blind MoE-CTS policy (RoboGauge) or the Isaac Lab rough-terrain checkpoint (isaac-go2-ros2
rough_model_7850, 48 observations plus a 17 x 11 height scan reproduced with MuJoCo ray casts: the one input that
still comes from the scene, not from a sensor). Both read the simulated IMU and joint sensors (Sensors).
Navigation (default): the real robot's Navigator, fed by LegOdometry (joints, foot contacts, IMU) and the emulated
L1 lidar (L1Lidar) through SimGo2; --localization truth gives the follower the simulator's pose instead.

    python scripts/local/go2_multifloor_sim.py --out data/go2/multifloor/runs/demo --video
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse, json, math, signal, sys, time

import numpy as np
import mujoco
from collections import deque

sys.path.insert(0, str(Path(__file__).resolve().parent))
from multifloor_map import Building
from multifloor_nav import Pose, RouteFollower, wrap

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "data/go2/multifloor"
# Isaac Lab breadth-first joint order -> MuJoCo qpos joint order (same as run_go2.py).
ORDER = np.array([0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11])
DEFAULT = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])
STAND = 0.40             # base height above the ground when this policy walks
SCENE_GROUP, WALL_GROUP = 4, 5      # as written by prepare_multifloor_sim.py


class Policy:
    def __init__(self, path):
        self.w = np.load(path)

    def __call__(self, x):
        for i in (0, 2, 4, 6):
            x = self.w[f"actor.{i}.weight"] @ x + self.w[f"actor.{i}.bias"]
            if i != 6:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x


class HeightScan:
    """Isaac Lab height_scan: GridPatternCfg(resolution 0.1, size [1.6, 1.0]) on the yaw-aligned base frame,
    value = base z - hit z - 0.5, clipped to [-1, 1]; x varies fastest.

    Two departures from the training sensor, both because the policy was trained on open terrain without walls
    or storeys overhead:
      * rays start `above` the base, not 20 m up, and what they meet more than 0.3 m above the base (a slab or
        an upper flight the robot walks under) is skipped, so that the building overhead is not seen as ground;
      * a cell that a wall separates from the robot (the other stair lane, outside the building) is not terrain
        the robot can step on: it takes the value of the nearest visible cell at the same forward distance."""

    NX, NY = 17, 11

    def __init__(self, model, above=0.6):
        gx, gy = np.meshgrid(np.arange(-0.8, 0.8 + 1e-9, 0.1), np.arange(-0.5, 0.5 + 1e-9, 0.1), indexing="xy")
        self.grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.n = len(self.grid)
        self.m, self.above, self.overhead = model, above, 0.3
        self.ground, self.walls = np.zeros(6, np.uint8), np.zeros(6, np.uint8)
        self.ground[SCENE_GROUP] = 1
        self.walls[WALL_GROUP] = 1
        self.down = np.array([0.0, 0.0, -1.0])
        self.geomid = np.zeros(1, np.int32)

    def _ground(self, data, origin, base_z):
        """height of the ground under `origin`. Anything more than `overhead` above the base is not ground the
        robot is about to step on but a slab or flight it is walking under (the ray may even start inside it):
        skip below that box and look again."""
        origin = origin.copy()
        for _ in range(4):
            d = mujoco.mj_ray(self.m, data, origin, self.down, self.ground, 1, -1, self.geomid)
            if d < 0:
                return None
            z = origin[2] - d
            if z <= base_z + self.overhead:
                return z
            g = int(self.geomid[0])
            origin[2] = min(z, data.geom_xpos[g][2] - self.m.geom_size[g][2]) - 0.01     # under that box
        return None

    def __call__(self, data, pos, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        out = np.empty(self.n)
        hidden = np.zeros(self.n, bool)
        eye = np.array([pos[0], pos[1], pos[2] + self.above])
        for i, (gx, gy) in enumerate(self.grid):
            origin = np.array([pos[0] + c * gx - s * gy, pos[1] + s * gx + c * gy, eye[2]])
            reach = float(np.linalg.norm(origin - eye))
            if reach > 1e-6:
                w = mujoco.mj_ray(self.m, data, eye, (origin - eye) / reach, self.walls, 1, -1, self.geomid)
                hidden[i] = 0 <= w < reach
            hit = self._ground(data, origin, pos[2])
            out[i] = pos[2] - hit - 0.5 if hit is not None else 1.0    # base z - hit z - 0.5
            hidden[i] |= hit is None
        out, hidden = out.reshape(self.NY, self.NX), hidden.reshape(self.NY, self.NX)
        rows = np.arange(self.NY)
        for ix in range(self.NX):
            seen = rows[~hidden[:, ix]]
            if len(seen) == 0:
                out[:, ix] = STAND - 0.5
            elif len(seen) < self.NY:
                for iy in rows[hidden[:, ix]]:
                    out[iy, ix] = out[seen[np.abs(seen - iy).argmin()], ix]
        return np.clip(out.ravel(), -1.0, 1.0)


# Observation noise of legged_gym's default config (uniform +-, raw units): what most public Go2 policies are trained
# to tolerate. Biases and latencies are our assumptions for a Go2 (not measured).
NOISE = dict(ang_vel=0.2, gravity=0.05, dof_pos=0.01, dof_vel=1.5, lin_vel=0.1, height=0.1)
BIAS = dict(gyro=0.01, tilt_deg=0.5)                 # gyro bias (rad/s, per axis) and IMU tilt error (deg), per run
# Sensor reading -> policy: 5 ms; policy -> motors: drawn in 0-20 ms at every policy step, as RoboGauge evaluates
# these policies (the next command lands somewhere in the 20 ms policy period). Real Go2 latency is not measured.
# Measured tolerance on the demo route F1 -> F3: both policies fail with 30 ms fixed; the Isaac one already with
# 20 ms fixed (see docs/GO2_MULTIFLOOR_NAV.zh-CN.md).
LATENCY_S, ACTION_DELAY_S = 0.005, (0.0, 0.02)


class Sensors:
    """What the robot's controller reads, from the MuJoCo sensors of the official Go2 model: IMU orientation and
    gyro (site "imu") and the 12 joint position / velocity sensors, read by joint name in MuJoCo joint order.
    On top: uniform noise (NOISE), a constant gyro bias and IMU tilt error drawn per run (BIAS), and a reading
    latency. ideal=True gives the exact values with no latency (what the simulation used before)."""

    def __init__(self, model, ideal=False, seed=0, noise=None, bias=None, latency=LATENCY_S, action_delay=ACTION_DELAY_S):
        self.m, self.ideal = model, ideal
        self.noise, self.bias = dict(NOISE, **(noise or {})), dict(BIAS, **(bias or {}))
        # action_delay: seconds, or (low, high) for a delay drawn anew at every policy step (as RoboGauge does)
        self.latency, self.action_delay_cfg = (0.0, 0.0) if ideal else (latency, action_delay)
        self.rng = np.random.default_rng(seed)
        adr = lambda name: int(model.sensor_adr[model.sensor(name).id])  # noqa: E731
        self.quat, self.gyro = adr("imu_quat"), adr("imu_gyro")
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
        self.jpos = np.array([adr(n.replace("_joint", "_pos")) for n in names])
        self.jvel = np.array([adr(n.replace("_joint", "_vel")) for n in names])
        self.gyro_bias = self.rng.normal(0, self.bias["gyro"], 3)
        tilt = np.radians(self.rng.normal(0, self.bias["tilt_deg"], 2))
        self.tilt = rotation_xy(tilt[0], tilt[1])
        self.frames = deque(maxlen=max(1, int(round(self.latency / model.opt.timestep)) + 1))
        self.base = model.body("base_link").id

    def sample(self, d):
        """call every physics step"""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.sensordata[self.quat: self.quat + 4])
        R = R.reshape(3, 3)
        self.frames.append((d.sensordata[self.gyro: self.gyro + 3].copy(), R, d.sensordata[self.jpos].copy(),
                            d.sensordata[self.jvel].copy(), R.T @ d.qvel[:3]))

    def read(self):
        """-> the reading from `latency` ago: ang_vel (body), gravity (body), joint_pos, joint_vel, lin_vel (body),
        rot (the IMU's orientation estimate, with its tilt error)"""
        gyro, R, q, dq, v = self.frames[0]
        if self.ideal:
            return dict(ang_vel=gyro, gravity=R.T @ [0, 0, -1.0], joint_pos=q, joint_vel=dq, lin_vel=v, rot=R)
        u = lambda a, n: self.rng.uniform(-a, a, n)  # noqa: E731
        R = R @ self.tilt
        g = R.T @ [0, 0, -1.0] + u(self.noise["gravity"], 3)
        return dict(ang_vel=gyro + self.gyro_bias + u(self.noise["ang_vel"], 3), gravity=g / np.linalg.norm(g),
                    joint_pos=q + u(self.noise["dof_pos"], 12), joint_vel=dq + u(self.noise["dof_vel"], 12),
                    lin_vel=v + u(self.noise["lin_vel"], 3), rot=R)

    @property
    def action_delay(self):
        d = self.action_delay_cfg
        return float(self.rng.uniform(d[0], d[1])) if isinstance(d, (tuple, list)) else float(d)

    def height_noise(self, n):
        return np.zeros(n) if self.ideal else self.rng.uniform(-self.noise["height"], self.noise["height"], n)


def rotation_xy(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    return np.array([[cp, sp * sr, sp * cr], [0, cr, -sr], [-sp, cp * sr, cp * cr]])


class RoughLocomotion:
    """Isaac Lab rough-terrain policy (isaac-go2-ros2 rough_model_7850): 48 observations + height scan."""

    name = "isaac-go2-ros2 rough_model_7850 (height scan)"
    stand = STAND
    follower = dict(stair_speed=0.9, stair_down_speed=0.5, stall_retries=8)

    def __init__(self, model):
        self.policy = Policy(ROOT / "data/go2/policy_rough.npz")
        self.scan = HeightScan(model)
        self.action = np.zeros(12)
        self.target = DEFAULT.copy()

    def control(self, d, s, heading, cmd, sensors):
        heights = self.scan(d, d.qpos[:3], heading) + sensors.height_noise(187)   # the terrain map is not a sensor
        obs = np.concatenate([
            s["lin_vel"], s["ang_vel"], s["gravity"], cmd,
            (s["joint_pos"] - DEFAULT)[ORDER], s["joint_vel"][ORDER], self.action, np.clip(heights, -1, 1),
        ]).astype(np.float32)
        self.action = self.policy(obs)
        self.target = DEFAULT.copy()
        self.target[ORDER] += 0.25 * self.action

    def torque(self, d):
        raw = 25 * (self.target - d.qpos[7:]) - 0.5 * d.qvel[6:]
        lower = np.clip(-23.5 * (1 + d.qvel[6:] / 30), -23.5, 0)       # Isaac Lab DC motor envelope
        upper = np.clip(23.5 * (1 - d.qvel[6:] / 30), 0, 23.5)
        return np.clip(raw, lower, upper)


class MoELocomotion:
    """Blind MoE-CTS policy (RoboGauge / go2_rl_lab): proprioception history only, no terrain input.
    The robot model is put back to the values this policy is evaluated with in RoboGauge, which are those of the
    official Unitree MJCF: joint damping 0.1, friction loss 0.2, foot friction 0.4, torque limits 23.7 / 45.43 N m."""

    name = "go2_moe_cts_137k_0.6739 (blind, RoboGauge)"
    stand = 0.37
    follower = dict(walk_speed=0.6, stair_speed=0.8, stair_down_speed=0.5, stall_retries=8, min_turn=0.5)

    def __init__(self, model):
        from go2_moe_policy import MoECtsPolicy

        self.policy = MoECtsPolicy(ROOT / "data/go2/policy_moe_cts.npz")
        self.target = DEFAULT.copy()
        model.dof_damping[6:] = 0.1
        model.dof_frictionloss[6:] = 0.2
        model.geom_friction[model.geom_bodyid > 0, 0] = 0.4
        self.limit = np.full(12, 23.7)
        self.limit[[2, 5, 8, 11]] = 45.43                              # calves
        model.actuator_ctrlrange[:, 0] = -self.limit[model.actuator_trnid[:, 0] - 1]
        model.actuator_ctrlrange[:, 1] = self.limit[model.actuator_trnid[:, 0] - 1]

    def control(self, d, s, heading, cmd, sensors):
        self.target = self.policy(s["ang_vel"], s["gravity"], cmd, s["joint_pos"], s["joint_vel"])

    def torque(self, d):
        return np.clip(20.0 * (self.target - d.qpos[7:]) - 0.5 * d.qvel[6:], -self.limit, self.limit)


LOCOMOTION = {"rough": RoughLocomotion, "moe": MoELocomotion}


def default_policy():
    """the blind MoE-CTS policy when its weights have been exported (it climbs higher steps), else the Isaac one"""
    return "moe" if (ROOT / "data/go2/policy_moe_cts.npz").is_file() else "rough"


FEET = ("FL", "FR", "RL", "RR")          # foot geoms of the official Go2 MJCF
# Heading gyro for odometry (assumed, not measured on a Go2): white noise, and a residual yaw-rate bias per run that
# is left after the bias was calibrated with the robot standing still.
ODOM_GYRO = dict(noise=0.005, residual_bias=0.002)


class LegOdometry:
    """Stand-in for the Go2's own state estimator (the position in rt/sportmodestate), computed only from what the
    robot senses:
      heading      the IMU yaw rate integrated at 500 Hz (gyro with white noise and a residual bias); the yaw of the
                   simulated IMU orientation is not used, it would be exact
      roll, pitch  the IMU orientation (with its tilt error, see Sensors)
      position     a foot that stands on the ground does not move, so the base moves by the opposite of that foot's
                   displacement; feet positions come from the joint encoders (with their noise and latency) through
                   the robot model's forward kinematics, contact from the foot contact forces (the Go2 has foot force
                   sensors). Mean over the feet on the ground at both ends of the step; a foot is a ball that rolls
                   over the ground, so its centre moves by its rotation x its radius.
    It starts at its own origin with yaw 0, like the robot's. vel_body (low-passed) is the base velocity estimate a
    policy that wants one gets."""

    def __init__(self, model, sensors=None, seed=0, contact_n=15.0, smooth=0.3, gyro=None):
        from go2_lidar import rotation

        self.m, self.rotation, self.contact_n, self.smooth = model, rotation, contact_n, smooth
        self.kd = mujoco.MjData(model)                   # kinematics only: the robot at the origin, unrotated
        self.feet = np.array([model.geom(n).id for n in FEET])
        self.radius = float(model.geom_size[self.feet[0], 0])
        g = dict(ODOM_GYRO, **(gyro or {}))
        ideal = sensors is None or sensors.ideal
        self.rng = np.random.default_rng(seed + 7919)
        self.gyro_noise = 0.0 if ideal else g["noise"]
        self.yaw_bias = 0.0 if ideal else float(self.rng.normal(0, g["residual_bias"]))
        self.gyro_adr = int(model.sensor_adr[model.sensor("imu_gyro").id])
        self.tilt = np.eye(3) if ideal else sensors.tilt
        self.quat_adr = int(model.sensor_adr[model.sensor("imu_quat").id])
        self.pos, self.yaw, self.roll, self.pitch = np.zeros(3), 0.0, 0.0, 0.0
        self.vel_body = np.zeros(3)
        self.prev = None
        self.force = np.zeros(6)
        self.stats = {"steps": 0, "no_contact": 0}

    def imu_step(self, d, dt):
        """every physics step: integrate the yaw rate (the IMU orientation, tilt error included, levels the gyro)"""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, d.sensordata[self.quat_adr: self.quat_adr + 4])
        w = R.reshape(3, 3) @ self.tilt @ d.sensordata[self.gyro_adr: self.gyro_adr + 3]
        noise = self.rng.normal(0, self.gyro_noise) if self.gyro_noise else 0.0
        self.yaw = wrap(self.yaw + (w[2] + self.yaw_bias + noise) * dt)

    def feet_body(self, q):
        """-> (foot centres, foot orientations) in the body frame"""
        self.kd.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.kd.qpos[7:] = q
        mujoco.mj_kinematics(self.m, self.kd)
        return self.kd.geom_xpos[self.feet].copy(), self.kd.geom_xmat[self.feet].reshape(-1, 3, 3).copy()

    def rolled(self, Ra, Rb):
        """how far a foot sphere's centre moves when it rolls on the ground from orientation Ra to Rb (world):
        rotation vector x (radius * up)"""
        q, v = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(q, (Rb @ Ra.T).ravel())
        mujoco.mju_quat2Vel(v, q, 1.0)
        return np.cross(v, [0.0, 0.0, self.radius])

    def contacts(self, d):
        force = np.zeros(4)
        n = d.ncon
        if n:
            g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
            for j, g in enumerate(self.feet):
                for i in np.flatnonzero((g1 == g) | (g2 == g)):
                    mujoco.mj_contactForce(self.m, d, int(i), self.force)
                    force[j] += abs(self.force[0])
        return force > self.contact_n

    def update(self, d, s):
        """at the policy rate, with the Sensors reading s -> (position, (roll, pitch, yaw)) in the odometry frame"""
        R_imu = s["rot"]
        self.roll = math.atan2(R_imu[2, 1], R_imu[2, 2])
        self.pitch = math.asin(-max(-1.0, min(1.0, R_imu[2, 0])))
        R = self.rotation(self.roll, self.pitch, self.yaw)
        (feet, frot), on = self.feet_body(s["joint_pos"]), self.contacts(d)
        if self.prev is not None:
            Rp, fp, frp, onp, tp = self.prev
            dt = max(d.time - tp, 1e-6)
            both = np.flatnonzero(on & onp)
            self.stats["steps"] += 1
            if len(both):
                # the point on the ground stays, the foot's centre rolls over it
                step = np.mean([Rp @ fp[i] - R @ feet[i] + self.rolled(Rp @ frp[i], R @ frot[i]) for i in both], axis=0)
            else:                                        # all feet in the air: keep the last velocity
                step = R @ self.vel_body * dt
                self.stats["no_contact"] += 1
            self.pos += step
            self.vel_body += self.smooth * (R.T @ step / dt - self.vel_body)
        self.prev = (R, feet, frot, on, d.time)
        return self.pos.copy(), (self.roll, self.pitch, self.yaw)


class SimGo2:
    """The robot backend of the real robot's Navigator (go2_multifloor_real), fed the way Go2Robot is: odometry
    states (LegOdometry) and L1 clouds stamped when taken, arriving CLOUD_LATENCY later, both through a CloudBuffer.
    move() and stop() set the velocity command the locomotion policy follows."""

    def __init__(self):
        from go2_lidar import CloudBuffer
        from go2_multifloor_real import RobotState

        self.RobotState, self.buffer = RobotState, CloudBuffer()
        self.state, self.cmd, self.inbox = None, np.zeros(3), deque()
        self.commands = {"move": 0, "stop": 0, "gaits": []}

    def publish_state(self, t, position, rpy):
        self.state = self.RobotState(t, tuple(map(float, position)), tuple(map(float, rpy)))
        self.buffer.add_odometry(ROBOT_EPOCH + t, t, position, rpy)

    def take_cloud(self, t, points):
        self.inbox.append((t + CLOUD_LATENCY, ROBOT_EPOCH + t, points))

    def deliver(self, now):
        while self.inbox and self.inbox[0][0] <= now + 1e-9:
            arrival, robot_t, pts = self.inbox.popleft()
            self.buffer.add_cloud(robot_t, arrival, pts)

    def read(self):
        return self.state

    def scan(self, state=None, window=1.0):
        state = state or self.state
        return None if state is None else self.buffer.points(state.position, state.rpy, window)

    def move(self, vx, vy, wz):
        self.cmd = np.array([vx, vy, wz], float)
        self.commands["move"] += 1

    def stop(self):
        self.cmd = np.zeros(3)
        self.commands["stop"] += 1

    def set_gait(self, name):
        self.commands["gaits"].append(name)


class L1Lidar:
    """An emulation of the Go2's L1 lidar for recordings: a hemisphere of rays (360 degrees around the sensor axis,
    0-87 degrees up from its base plane) from the mounting pose in Unitree's go2.urdf, which points it down and
    slightly forward. Points in the body frame, like rt/utlidar/cloud_base on the robot (the navigation's default
    input), 1 cm range noise.

    On the robot the URDF pose does not fit the raw rt/utlidar/cloud: that frame is turned about 90 degrees about the
    sensor axis (go2_multifloor_real.Go2Robot.LIDAR_ROT). The ray pattern here is symmetric about that axis, so this
    does not matter; the axis itself (URDF: down, 15 degrees forward) agrees with the estimate from the robot (13
    degrees forward, 7 degrees to the side) to about 8 degrees. Not modelled: the real scan pattern and density
    (cloud_base carries ~700-1500 points a frame at 15 Hz, 10-23 thousand a second; this ~5400 a scan at
    10 Hz, 54 thousand a second: the simulation sees 2-5 times more points than the robot), the rate and the exact field
    of view."""

    XYZ, RPY = (0.28945, 0.0, -0.046825), (0.0, 2.8782, 0.0)

    def __init__(self, model, azimuth_step=2.0, elevation_step=3.0, max_range=15.0, noise=0.01, seed=1):
        from go2_lidar import rotation

        az = np.radians(np.arange(0, 360, azimuth_step))
        el = np.radians(np.arange(0, 88, elevation_step))
        A, E = np.meshgrid(az, el)
        sensor = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
        self.dirs_body = sensor @ rotation(*self.RPY).T
        self.m, self.max_range, self.noise = model, max_range, noise
        self.group = np.zeros(6, np.uint8)
        self.group[[SCENE_GROUP, WALL_GROUP]] = 1                 # the building and phantoms, not the robot itself
        self.n = len(self.dirs_body)
        self.geomid = np.zeros(self.n, np.int32)
        self.dist = np.zeros(self.n)
        self.rng = np.random.default_rng(seed)

    NEAR = 3.0          # boxes this close to the sensor are intersected exactly (see __call__)

    def __call__(self, data, base_pos, base_rot):
        origin = np.asarray(base_pos, float) + base_rot @ np.asarray(self.XYZ)
        dirs = self.dirs_body @ base_rot.T
        mujoco.mj_multiRay(self.m, data, origin, dirs.reshape(-1), self.group, 1, -1, self.geomid, self.dist, self.n,
                           self.max_range)
        dist = np.where(self.dist < 0, np.inf, self.dist)
        # mj_multiRay (MuJoCo 3.3.7) culls geoms by the directions of their bounding-box corners: a long box right
        # next to the sensor (a 10 cm x 5 m floor strip of an imported scan) is skipped for the steep rays that hit
        # its middle, and the lidar sees through the floor. The boxes near the sensor are intersected exactly here.
        dist = np.minimum(dist, self._near_boxes(data, origin, dirs))
        hit = (dist > 0.1) & (dist < self.max_range)
        r = dist[hit] + self.rng.normal(0, self.noise, int(hit.sum()))
        return np.asarray(self.XYZ) + self.dirs_body[hit] * r[:, None]

    def _near_boxes(self, data, origin, dirs):
        """distance along each ray to the nearest scene box within NEAR of the origin (slab test); inf if none"""
        if not hasattr(self, "boxes"):
            m = self.m
            self.boxes = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == 0
                                   and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                                   and self.group[min(int(m.geom_group[g]), 5)]], int)
        if not len(self.boxes):
            return np.full(len(dirs), np.inf)
        pos, size = data.geom_xpos[self.boxes], self.m.geom_size[self.boxes]
        R = data.geom_xmat[self.boxes].reshape(-1, 3, 3)
        local = np.einsum("bji,bj->bi", R, origin - pos)                     # the origin in each box's frame
        near = np.all(np.abs(local) - size < self.NEAR, axis=1)
        out = np.full(len(dirs), np.inf)
        if not near.any():
            return out
        local, size, R, centre = local[near], size[near], R[near], pos[near] - origin
        # candidate (ray, box) pairs: the ray passes within the box's bounding sphere
        radius = np.linalg.norm(size, axis=1)
        along = dirs @ centre.T                                              # [rays, boxes]
        perp2 = (centre ** 2).sum(1)[None, :] - along ** 2
        ray, box = np.nonzero((perp2 < radius[None, :] ** 2) & (along > -radius[None, :]))
        if not len(ray):
            return out
        d = np.einsum("pji,pj->pi", R[box], dirs[ray])                       # each pair's ray in its box's frame
        o, s = local[box], size[box]
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-s - o) / d, (s - o) / d
        t_in = np.nanmax(np.minimum(t1, t2), axis=1)
        t_out = np.nanmin(np.maximum(t1, t2), axis=1)
        t = np.where((t_out >= t_in) & (t_in > 0), t_in, np.inf)            # from outside the box only
        np.minimum.at(out, ray, t)
        return out


def scene_cloud(model, spacing=0.05):
    """the building as a 3D point map: the surfaces of the scene's boxes (what a survey scan of it would give),
    one point per `spacing` voxel. Phantoms are not part of the building."""
    from go2_lidar import voxel_downsample

    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    pts = []
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if (model.geom_bodyid[g] != 0 or model.geom_group[g] not in (SCENE_GROUP, WALL_GROUP)
                or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or name.startswith("phantom_")):
            continue
        size, R, c = model.geom_size[g], d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        for k in range(3):
            i, j = [a for a in range(3) if a != k]
            u = np.linspace(-size[i], size[i], max(2, int(math.ceil(2 * size[i] / spacing)) + 1))
            v = np.linspace(-size[j], size[j], max(2, int(math.ceil(2 * size[j] / spacing)) + 1))
            U, V = np.meshgrid(u, v)
            for sign in (-1.0, 1.0):
                local = np.zeros((U.size, 3))
                local[:, i], local[:, j], local[:, k] = U.ravel(), V.ravel(), sign * size[k]
                pts.append(local @ R.T + c)
    return voxel_downsample(np.vstack(pts), spacing)


def building_cloud(assets, model):
    """the 3D point map of building/ (map3d.npz), made from the scene the first time"""
    path = Path(assets) / "building" / "map3d.npz"
    if path.is_file():
        return np.load(path)["points"].astype(np.float64)
    cloud = scene_cloud(model)
    np.savez_compressed(path, points=cloud.astype(np.float32))
    return cloud


def with_phantoms(xml_path, phantoms):
    """the scene with boxes the lidar sees but the robot walks through: [x, y, z_floor, size_x, size_y, height]"""
    text = Path(xml_path).read_text()
    boxes = "".join(
        f'<geom name="phantom_{i}" type="box" group="{WALL_GROUP}" contype="0" conaffinity="0" rgba="1 .3 .1 .8" '
        f'pos="{x} {y} {z + h / 2}" size="{sx / 2} {sy / 2} {h / 2}"/>'
        for i, (x, y, z, sx, sy, h) in enumerate(phantoms))
    return mujoco.MjModel.from_xml_string(text.replace("</worldbody>", boxes + "</worldbody>", 1))


# Clocks of a simulated recording: the robot's stamps run on their own epoch; messages arrive a little later
ROBOT_EPOCH, STATE_LATENCY, CLOUD_LATENCY = 1000.0, 0.004, 0.08


def write(path, data):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(data, ensure_ascii=False))
    t.replace(path)


LOCALIZATION = ("sensors", "truth")


def run(request, out, seconds=600.0, video=False, assets=ASSETS, follower_params=None, localization="sensors",
        relocalize=True, policy=None, max_riser=None, record=None, phantoms=(), spin=0.0, ideal_sensors=False,
        seed=0, sensor_options=None, find_start=False, guard=True):
    """localization: "sensors" (default) = the real robot's Navigator drives the robot: LegOdometry from the
    simulated joints and IMU, the emulated L1 lidar through the CloudBuffer, scan matching per floor (unless
    relocalize=False), the obstacle guard (unless guard=False) and the safety gate (armed, stairs allowed).
    "truth" = the route follower gets the simulator's pose (tests the walking only).
    find_start: with "sensors", the start pose is not given: the Navigator finds it on the start floor with the
    lidar (spin: turn on the spot this many seconds first, what an operator does so that it sees all around).
    record: folder for a recording in the real robot's format (go2_record.py): the leg odometry at 50 Hz and the
    L1 lidar at 10 Hz, with stamps and arrival latencies, plus the ground truth. phantoms: boxes only the lidar
    sees (the obstacle guard stops in front of them). The locomotion policy reads the robot through Sensors (noise,
    bias, latency); ideal_sensors=True gives it the exact state and the odometry an exact gyro instead."""
    if localization not in LOCALIZATION:
        raise ValueError(f"localization must be one of {LOCALIZATION}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    statepath = out / "state.json"
    state = {"status": "loading", "stage": "physics", "message": "加载多楼层场景"}
    write(statepath, state)
    policy = policy or default_policy()
    building = Building.load(assets / "building").for_policy(policy)
    if max_riser is not None:               # what this run's locomotion is trusted with, instead of the map's limit
        building.limits.max_riser = float(max_riser)
    start = request.get("start") or building.meta["start"]
    goal = request.get("goal") or building.meta["goal"]
    route = building.plan((start["floor"], start["position"]), (goal["floor"], goal["position"]))
    write(out / "plan.json", route)

    m = with_phantoms(assets / "scene.xml", phantoms) if phantoms else mujoco.MjModel.from_xml_path(str(assets / "scene.xml"))
    # Match training's enabled_self_collisions=False; keep every robot-world contact.
    dynamic = (m.geom_bodyid > 0) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
    m.geom_contype[dynamic] = 2
    m.geom_conaffinity[dynamic] = 1
    d = mujoco.MjData(m)
    first = np.array(route["segments"][0]["path"])
    heading = first[min(8, len(first) - 1), :2] - first[0, :2]
    yaw = math.atan2(heading[1], heading[0])
    d.qpos[:3] = first[0] + [0, 0, 0.4]
    d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    d.qpos[7:] = DEFAULT
    mujoco.mj_forward(m, d)
    if localization == "sensors" and building.cloud is None:
        building.cloud = building_cloud(assets, m)
    loco = LOCOMOTION[policy](m)
    sensors = Sensors(m, ideal=ideal_sensors, seed=seed, **(sensor_options or {}))
    sensors.sample(d)
    odometry = LegOdometry(m, sensors, seed=seed)
    active, pending = loco.target.copy(), deque()
    stand = loco.stand
    params = {**loco.follower, **(follower_params or {})}
    base = m.body("base_link").id
    cmd = np.zeros(3)
    follower = robot = nav = None
    if localization == "truth":
        follower = RouteFollower(route, building, **params)
        command = follower.update(Pose(*first[0], yaw), 0.0)
        info = dict(mode=command.mode, floor=command.floor, segment=command.segment, progress=0.0, z_error=0.0)
    else:
        from go2_multifloor_real import REAL_FOLLOWER, Navigator, SafetyGate
        from multifloor_nav import DEFAULTS

        # the simulation's speeds and stall recovery, not the cautious real-robot ones
        params = {**{k: DEFAULTS[k] for k in REAL_FOLLOWER}, **params}
        speeds = [params.get(k, DEFAULTS[k]) for k in ("walk_speed", "stair_speed", "stair_down_speed")]
        gate = SafetyGate(allow_walk=True, allow_stairs=True, max_vx=max(speeds),
                          max_wz=max(params.get("max_wz", DEFAULTS["max_wz"]), params.get("min_turn", 0.0)))
        gate.arm()
        robot = SimGo2()
        given = (start["floor"], None, None) if find_start else (start["floor"], list(first[0][:2]), yaw)
        nav = Navigator(robot, building, given, (goal["floor"], goal["position"]), gate, clock=lambda: d.time,
                        relocalize=relocalize, guard=guard, body_height=stand, **params)
        info = dict(mode="localizing" if find_start else "follow", floor=start["floor"], segment=0, progress=0.0,
                    z_error=0.0)
    lidar = L1Lidar(m) if (robot or record) else None
    loc_errors, nav_log = [], []
    recorder = None
    if record:
        from go2_record import Recorder

        recorder = Recorder(record, source="simulation", lidar="L1 emulation (hemisphere, URDF mount)",
                            lidar_frame="body", body_height=stand, scene=str(assets), policy=policy,
                            start=start, goal=goal, odometry="leg odometry from simulated joints, foot contacts and IMU",
                            truth=True, phantoms=[list(map(float, ph)) for ph in phantoms])

    renderer = writer = None
    if video:
        import imageio.v2 as imageio

        renderer = mujoco.Renderer(m, 720, 1280, max_geom=max(10000, 2 * m.ngeom))
        writer = imageio.get_writer(out / "rollout.mp4", fps=20, codec="libx264", quality=7, macro_block_size=None)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.2, -22, math.degrees(yaw) + 180
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]

    frames, events = [], []
    status, max_tilt, distance = "timeout", 0.0, 0.0
    last = d.qpos[:3].copy()
    last_progress_t, last_progress_pos = 0.0, last.copy()
    last_mode, last_floor = None, None
    started = time.time()
    cancelled = False
    reason = ""

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, cancel)
    for k in range(int(seconds / m.opt.timestep)):
        if cancelled:
            status = "cancelled"
            break
        rot = d.xmat[base].reshape(3, 3)
        tilt = float(np.arccos(np.clip(rot[2, 2], -1, 1)))
        max_tilt = max(max_tilt, tilt)
        if not np.isfinite(d.qpos).all() or tilt > 1.2:
            status = "fallen"
            break
        odometry.imu_step(d, m.opt.timestep)
        if lidar is not None and k % 50 == 0:                        # L1 at 10 Hz
            cloud = lidar(d, d.qpos[:3], rot)
            if robot:
                robot.take_cloud(d.time, cloud)
            if recorder:
                recorder.cloud(ROBOT_EPOCH + d.time, d.time + CLOUD_LATENCY, cloud)
        if k % 10 == 0:                                              # 50 Hz: policy, odometry
            heading = math.atan2(rot[1, 0], rot[0, 0])
            s = sensors.read()
            o_pos, o_rpy = odometry.update(d, s)
            if not sensors.ideal:
                s = dict(s, lin_vel=odometry.vel_body.copy())          # a policy that wants it gets the estimate
            if robot:
                robot.publish_state(d.time, o_pos, o_rpy)
                robot.deliver(d.time)
            if recorder:
                recorder.state(ROBOT_EPOCH + d.time, d.time + STATE_LATENCY, o_pos, o_rpy,
                               truth=(d.qpos[0], d.qpos[1], d.qpos[2] - stand, heading))
            if k % 20 == 0:                                          # 25 Hz: navigation
                done = None
                if follower is not None:
                    command = follower.update(Pose(float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2] - stand),
                                                   heading), d.time)
                    info = dict(mode=command.mode, floor=command.floor, segment=command.segment,
                                progress=command.progress, z_error=command.z_error)
                    cmd = np.array([command.vx, command.vy, command.wz])
                    if command.mode == "done":
                        done = ("reached", "")
                    elif command.mode == "fault":
                        done = ("fault", command.message)
                elif d.time > 1.0:                                   # the operator arms once the robot stands
                    o = nav.step()
                    reason = o.get("reason") or reason
                    info = {key: o.get(key, info.get(key)) for key in ("mode", "floor", "segment", "progress", "z_error")}
                    if o.get("pose"):
                        e = (math.hypot(o["pose"][0] - d.qpos[0], o["pose"][1] - d.qpos[1]),
                             abs(wrap(o["pose"][3] - heading)), o["pose"][2] - (d.qpos[2] - stand))
                        loc_errors.append(e)
                        o["truth"] = [float(d.qpos[0]), float(d.qpos[1]), float(d.qpos[2] - stand), heading]
                    nav_log.append(o)
                    cmd = robot.cmd.copy()
                    if nav.follower is not None and nav.follower.finished:
                        done = ("reached", "")
                    elif nav.finished():
                        done = ("fault", nav.failed or nav.follower.fault)
                    elif gate.tripped:
                        done = ("tripped", gate.tripped)
                if done:
                    status = done[0]
                    if done[1]:
                        state["message"] = done[1]
                    break
                if (info["mode"], info["floor"]) != (last_mode, last_floor):
                    events.append({"t": float(d.time), "mode": info["mode"], "floor": info["floor"],
                                   "segment": info["segment"], "position": d.qpos[:3].tolist()})
                    last_mode, last_floor = info["mode"], info["floor"]
            if d.time <= 1:
                cmd = np.zeros(3)
            if 1 < d.time < 1 + spin:
                cmd = np.array([0.0, 0.0, 0.8])
            loco.control(d, s, heading, cmd, sensors)
            pending.append((d.time + sensors.action_delay, loco.target.copy()))
        while pending and pending[0][0] <= d.time + 1e-9:          # the motors get the target after the delay
            active = pending.popleft()[1]
        loco.target = active
        d.ctrl[:] = loco.torque(d)[m.actuator_trnid[:, 0] - 1]
        mujoco.mj_step(m, d)
        sensors.sample(d)
        if k % 25 == 0:                                   # 20 Hz record
            distance += float(np.linalg.norm(d.qpos[:3] - last))
            last = d.qpos[:3].copy()
            frames.append({"t": float(d.time), "qpos": d.qpos.tolist(), "tilt": tilt, "command": cmd.tolist(),
                           **info, "odometry": odometry.pos.tolist()})
            if renderer:
                want = math.degrees(math.atan2(rot[1, 0], rot[0, 0])) + 180
                cam.azimuth += ((want - cam.azimuth + 180) % 360 - 180) * 0.06
                cam.lookat[:] = d.qpos[:3]
                renderer.update_scene(d, camera=cam, scene_option=opt)
                writer.append_data(renderer.render())
        if k % 500 == 0:
            state.update(status="running", sim_seconds=float(d.time), position=d.qpos[:3].tolist(),
                         floor=info["floor"], mode=info["mode"], segment=info["segment"],
                         progress=info["progress"], message=reason if robot and reason else "关节动力学导航中")
            write(statepath, state)
        if d.time - last_progress_t > 15:
            if np.linalg.norm(d.qpos[:3] - last_progress_pos) < 0.15 and not (nav and nav.follower is None):
                status = "blocked"
                state["message"] = reason
                break
            last_progress_t, last_progress_pos = d.time, d.qpos[:3].copy()
    if writer:
        writer.close()
        renderer.close()
    if recorder:
        recorder.close()
    goal_xyz = np.array(route["goal"]["position"])
    nav_follower = nav.follower if nav else follower
    summary = {
        "status": status, "message": state.get("message", "") if status != "reached" else "",
        "sim_seconds": float(d.time), "wall_seconds": time.time() - started,
        "path_length_m": distance, "planned_m": route["distance_m"], "climb_m": float(d.qpos[2] - first[0, 2] - stand),
        "goal_error_m": float(np.linalg.norm(d.qpos[:2] - goal_xyz[:2])),
        "goal_height_error_m": float(d.qpos[2] - stand - goal_xyz[2]),
        "max_tilt_deg": math.degrees(max_tilt), "floors": route["floors"],
        "final_floor": nav_follower.floor if nav_follower else start["floor"],
        "events": events, "frames": len(frames), "record_hz": 20, "physics_hz": 500, "policy_hz": 50,
        "base_teleports_after_init": 0, "policy": loco.name,
        "sensors": "ideal (exact state)" if sensors.ideal else {
            "noise_uniform": sensors.noise, "gyro_bias": sensors.gyro_bias.round(4).tolist(),
            "tilt_bias_deg": sensors.bias["tilt_deg"], "latency_s": sensors.latency, "action_delay_s": sensors.action_delay_cfg,
            "odometry_gyro": {"noise": odometry.gyro_noise, "yaw_rate_bias": odometry.yaw_bias}, "seed": seed},
        "end": d.qpos[:3].tolist(),
        "localization": "simulator pose (walking only)" if robot is None else
        "real Navigator: leg odometry (joints, foot contacts, IMU) + L1 lidar emulation"
        + (", scan matching per floor, 3D cloud matching on stairs" if relocalize else ", no scan matching")
        + (", obstacle guard" if nav.guard else "") + (", start found with the lidar" if find_start else ""),
        "odometry": odometry.stats,
    }
    if robot is not None:
        loc = nav.localizer.stats
        summary["relocalization"] = {k: loc.get(k) for k in ("scans", "accepted", "rejected", "scans3d", "accepted3d",
                                                              "max_shift", "max_turn", "z_drift_removed", "init")}
        summary["cloud_buffer"] = robot.buffer.stats
        stops = [o for o in nav_log if o.get("obstacle", {}).get("state") in ("stop", "blind")]
        summary["obstacle_stop_steps"] = len(stops)
        kinds = [o["obstacle"].get("kind") or "obstacle" for o in stops]
        summary["obstacle_stops_by_kind"] = {k: kinds.count(k) for k in sorted(set(kinds))}
        summary["obstacle_stops_at"] = [[round(v, 2) for v in o["pose"][:2]] + [o["floor"]] for o in stops[:: max(1, len(stops) // 10)]]
        summary["gate"] = gate.tripped or gate.reason
        with (out / "navigator.jsonl").open("w") as f:
            for o in nav_log:
                f.write(json.dumps(o, ensure_ascii=False, default=float) + "\n")
        if loc_errors:
            e = np.array(loc_errors)
            summary["localization_error_m"] = {"mean": float(e[:, 0].mean()), "max": float(e[:, 0].max()),
                                               "final": float(e[-1, 0]),
                                               "max_yaw_deg": math.degrees(float(e[:, 1].max())),
                                               "max_z": float(np.abs(e[:, 2]).max())}
    write(out / "trajectory.json", frames)
    write(out / "summary.json", summary)
    write(statepath, dict(state, status="completed" if status == "reached" else status, stage="complete",
                          message="已到达" if status == "reached" else state.get("message") or status))
    print(json.dumps(summary, ensure_ascii=False, default=float), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--request", type=Path, help='JSON: {"start": {"floor", "position"}, "goal": {...}}; default: F1 -> top floor')
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--video", action="store_true")
    p.add_argument("--scene", type=Path, default=ASSETS, help="folder with building/ and scene.xml (default: the demo building)")
    p.add_argument("--policy", choices=sorted(LOCOMOTION), default=None,
                   help="moe: blind MoE-CTS policy (RoboGauge), the default when exported; rough: Isaac Lab height-scan policy")
    p.add_argument("--max-riser", type=float, help="override the building's step-height limit (m) for this run")
    p.add_argument("--localization", choices=LOCALIZATION, default="sensors",
                   help="sensors (default): the real robot's Navigator with leg odometry and the emulated L1 lidar; "
                        "truth: the simulator's pose (walking only)")
    p.add_argument("--no-relocalize", action="store_true", help="no lidar scan matching (shows the odometry drift)")
    p.add_argument("--no-guard", action="store_true", help="no lidar obstacle guard")
    p.add_argument("--find-start", action="store_true", help="the start pose is not given: find it with the lidar")
    p.add_argument("--record", type=Path, help="also write a recording in the real robot's format (go2_record.py)")
    p.add_argument("--ideal-sensors", action="store_true",
                   help="give the locomotion policy the exact state (no sensor noise, bias or latency)")
    p.add_argument("--seed", type=int, default=0, help="sensor noise and bias")
    p.add_argument("--spin", type=float, default=0.0, help="turn on the spot this many seconds before walking")
    p.add_argument("--phantom", nargs=6, type=float, action="append", default=[],
                   metavar=("X", "Y", "Z_FLOOR", "SX", "SY", "H"), help="a box only the lidar sees (repeatable)")
    a = p.parse_args()
    r = run(json.loads(a.request.read_text()) if a.request else {}, a.out, a.seconds, a.video, assets=a.scene,
            localization=a.localization, relocalize=not a.no_relocalize, policy=a.policy,
            max_riser=a.max_riser, record=a.record, phantoms=a.phantom, spin=a.spin,
            ideal_sensors=a.ideal_sensors, seed=a.seed, find_start=a.find_start, guard=not a.no_guard)
    if r["status"] != "reached":
        raise SystemExit(1)
