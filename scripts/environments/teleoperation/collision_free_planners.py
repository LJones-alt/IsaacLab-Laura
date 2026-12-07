# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pick & place demo recorder with a SWAPPABLE collision-free planner (Lula library).

    --planner rmpflow           reactive RMPflow (stepped every control tick)            [default]
    --planner rmpflow_smoothed  RmpFlowSmoothed (same, with smoothed joint targets)
    --planner rrt               Lula RRT: plans a collision-free joint-space path to each waypoint once, the path is
                                time-parameterised (LulaCSpaceTrajectoryGenerator or linear) and then followed

Every planner sees the same virtual box (walls + ceiling) and produces absolute joint-position targets, which together with
the gripper value form the env action (joint-space ``JointPositionAction`` + gripper). The state machine, recorder and
success logic are identical for all planners, so results are directly comparable.
"""

import argparse
import importlib
import time
from dataclasses import dataclass

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record pick & place demonstrations with a swappable Lula planner.")
parser.add_argument("--task", type=str, default="Dev-IK-Rel-Place-v0", help="Name of the task.")
parser.add_argument("--dataset_file", type=str, default="docs/datasets/lula_dataset2.hdf5", help="HDF5 output path.")
parser.add_argument("--num_demos", type=int, default=1, help="Number of successful demos to record.")
parser.add_argument("--max_episodes", type=int, default=0, help="Give up after this many episodes (0 = 5 x num_demos).")
parser.add_argument("--num_success_steps", type=int, default=10, help="Consecutive success steps that conclude a demo.")
parser.add_argument("--step_hz", type=int, default=0, help="Real-time rate limit in Hz (0 = run as fast as possible).")
parser.add_argument("--verbose_debug", action="store_true", help="Print per-step joint targets and telemetry.")
# --- planner selection -----------------------------------------------------------------------------------------------
parser.add_argument("--planner", choices=["rmpflow", "rmpflow_smoothed", "rrt"], default="rmpflow",
                    help="Which collision-free planner generates the joint targets.")
parser.add_argument("--force_orient", action="store_true",
                    help="Enforce the gripper-down orientation in EVERY phase (default: position-only on approach phases).")
parser.add_argument("--rrt_wall_offset", type=float, default=0.0,
                    help="RRT only: push the box walls outward by this much [m]. RRT needs a collision-free START "
                         "configuration, so a start pose that grazes a wall makes planning impossible.")
parser.add_argument("--rrt_max_iter", type=int, default=20000, help="RRT: maximum iterations per plan.")
parser.add_argument("--rrt_seed", type=int, default=5, help="RRT: random seed (retries use seed+k).")
parser.add_argument("--rrt_retries", type=int, default=3, help="RRT: extra planning attempts (new seeds) after a failure.")
parser.add_argument("--traj_mode", choices=["lula", "linear"], default="lula",
                    help="RRT: how the waypoint path is time-parameterised (lula = LulaCSpaceTrajectoryGenerator).")
parser.add_argument("--traj_vel_scale", type=float, default=0.5, help="RRT: fraction of the joint velocity limits to use.")
parser.add_argument("--traj_acc_scale", type=float, default=0.5, help="RRT/lula: fraction of the acceleration limits.")
parser.add_argument("--path_goal_tol", type=float, default=0.02,
                    help="RRT: TCP error [m] accepted once the planned trajectory has finished.")
parser.add_argument("--replan_dev", type=float, default=0.35,
                    help="RRT: replan when a joint deviates more than this [rad] from the planned trajectory.")
# --- box (robot-base frame) ---------------------------------------------------------------------------------------
parser.add_argument("--x_min", type=float, default=-0.25, help="Box interior x min [m] (back wall).")
parser.add_argument("--x_max", type=float, default=0.40, help="Box interior x max [m] (front wall).")
parser.add_argument("--y_min", type=float, default=-0.73, help="Box interior y min [m].")
parser.add_argument("--y_max", type=float, default=0.73, help="Box interior y max [m].")
parser.add_argument("--z_max", type=float, default=1.2, help="Box interior z max [m] (ceiling).")
# --- scene assets -------------------------------------------------------------------------------------------------
parser.add_argument("--object_asset", type=str, default="object", help="Scene entity that is picked.")
parser.add_argument("--goal_asset", type=str, default="scale", help="Scene entity the object is placed on.")
# --- pick & place points -------------------------------------------------------------------------------------------
parser.add_argument("--grasp_offset", type=float, nargs=3, default=[0.0, 0.0, -0.04], metavar=("X", "Y", "Z"),
                    help="TCP position at grasp, relative to the object root [m].")
parser.add_argument("--place_offset", type=float, nargs=3, default=[0.0, 0.0, 0.13], metavar=("X", "Y", "Z"),
                    help="Where the object root should be at release, relative to the goal asset root [m].")
parser.add_argument("--hover_height", type=float, default=0.15, help="Hover height above the grasp / place points [m].")
parser.add_argument("--grasp_yaw_deg", type=float, default=0.0,
                    help="Extra gripper yaw about world z on top of the start pose's yaw.")
parser.add_argument("--gripper_open", type=float, default=1.0, help="Value of the gripper action dim for 'open'.")
parser.add_argument("--gripper_close", type=float, default=-1.0, help="Value of the gripper action dim for 'close'.")
# --- control ---------------------------------------------------------------------------------------------------------
parser.add_argument("--pos_tol", type=float, default=0.01, help="TCP distance at which a waypoint counts as reached [m].")
parser.add_argument("--phase_timeout", type=float, default=10.0, help="Seconds before a waypoint counts as failed.")
parser.add_argument("--ignore_timeouts", action="store_true",
                    help="Debug: on a timeout / planning failure print a warning and move on instead of failing the episode.")
parser.add_argument("--vel_ff", type=float, default=1.0, help="Velocity feed-forward scale.")
# --- planner world / box ---------------------------------------------------------------------------------------------
parser.add_argument("--walls", choices=["visual", "physics", "none"], default="visual",
                    help="visual: planner obstacles only; physics: also PhysX colliders; none: no box.")
parser.add_argument("--show_walls", action="store_true", help="Render the walls.")
parser.add_argument("--draw_box", action="store_true", help="Draw the box as a debug wireframe in the viewport.")
parser.add_argument("--rmp_param", action="append", default=[], metavar="GROUP/KEY=VALUE",
                    help="Override an RMPflow parameter (repeatable; RMPflow planners only).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

import gymnasium as gym
import numpy as np
import torch
from pxr import UsdGeom

from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_matrix

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.robot_motion.motion_generation")
simulation_app.update()

from isaacsim.core.api.objects.cuboid import FixedCuboid, VisualCuboid  # noqa: E402
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver, RmpFlow  # noqa: E402
from isaacsim.robot_motion.motion_generation.interface_config_loader import (  # noqa: E402
    load_supported_motion_policy_config,
)


def _find_class(name: str):
    """Look a class up in the motion-generation package (and its lula submodules), None if this build lacks it."""
    for mod in (
        "isaacsim.robot_motion.motion_generation",
        "isaacsim.robot_motion.motion_generation.lula",
        "isaacsim.robot_motion.motion_generation.lula.path_planners",
        "isaacsim.robot_motion.motion_generation.lula.motion_policies",
        "isaacsim.robot_motion.motion_generation.lula.trajectory_generator",
    ):
        try:
            return getattr(importlib.import_module(mod), name)
        except Exception:
            continue
    return None


RmpFlowSmoothed = _find_class("RmpFlowSmoothed")
RRT = _find_class("RRT")
LulaCSpaceTrajectoryGenerator = _find_class("LulaCSpaceTrajectoryGenerator")
try:
    from isaacsim.robot_motion.motion_generation.interface_config_loader import load_supported_path_planner_config
except Exception:
    load_supported_path_planner_config = None

X_MIN, X_MAX = float(args_cli.x_min), float(args_cli.x_max)
Y_MIN, Y_MAX = float(args_cli.y_min), float(args_cli.y_max)
Z_MIN, Z_MAX = 0.0, float(args_cli.z_max)
WALL_T = 0.02
MAX_TCP_Z = Z_MAX - 0.30

TCP_OFFSET_Z = 0.1034
GRASP_WAIT = 1.0
RELEASE_WAIT = 1.0
HOLD_AFTER_RELEASE = 3.0
JOINT_VEL_DEFAULT = np.array([2.175] * 4 + [2.61] * 3)  # Franka joint velocity limits [rad/s]


@dataclass
class Phase:
    name: str
    goal: np.ndarray | None
    gripper: float
    wait: float | None = None
    enforce_orient: bool = False  # Position-only by default for approach


class RateLimiter:
    def __init__(self, hz: int):
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env: gym.Env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()
        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def draw_walls(origin, colour=(0.0, 1.0, 0.0, 1.0)):
    from isaacsim.util.debug_draw import _debug_draw

    draw = _debug_draw.acquire_debug_draw_interface()
    c = [
        [X_MIN, Y_MIN, Z_MIN], [X_MAX, Y_MIN, Z_MIN], [X_MAX, Y_MAX, Z_MIN], [X_MIN, Y_MAX, Z_MIN],
        [X_MIN, Y_MIN, Z_MAX], [X_MAX, Y_MIN, Z_MAX], [X_MAX, Y_MAX, Z_MAX], [X_MIN, Y_MAX, Z_MAX],
    ]  # fmt: skip
    c = [list(np.array(p) + origin) for p in c]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    draw.clear_lines()
    draw.draw_lines([c[a] for a, _ in edges], [c[b] for _, b in edges], [colour] * 12, [2.0] * 12)


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    if isinstance(x, (tuple, list)):
        return type(x)(_to_numpy(i) for i in x)
    return x


class _NumpyPrimProxy:
    """Wraps an Isaac Sim prim so every getter returns numpy (Lula chokes on the torch-backend CUDA tensors)."""

    def __init__(self, prim):
        object.__setattr__(self, "_prim", prim)

    @property
    def __class__(self):
        return type(self._prim)

    def __getattr__(self, name):
        attr = getattr(self._prim, name)
        if callable(attr):

            def wrapped(*args, **kwargs):
                return _to_numpy(attr(*args, **kwargs))

            return wrapped
        return _to_numpy(attr)


def apply_rmp_overrides(rmp_cfg: dict, overrides: list[str]) -> dict:
    import tempfile

    import yaml

    with open(rmp_cfg["rmpflow_config_path"]) as f:
        data = yaml.safe_load(f)
    params = data.get("rmp_params", {})
    print(f"[DIAG] collision_rmp defaults: {params.get('collision_rmp')}")
    if not overrides:
        return rmp_cfg
    for item in overrides:
        path, val = item.split("=")
        group, key = path.split("/")
        if group in params and key in params[group]:
            print(f"[INFO] override {group}/{key}: {params[group][key]} -> {val}")
            params[group][key] = float(val)
        else:
            print(f"[WARN] '{path}' not found in rmp_params, ignored")
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(data, tmp)
    tmp.close()
    return {**rmp_cfg, "rmpflow_config_path": tmp.name}


def build_box_walls(origin: np.ndarray, grow: float = 0.0) -> list:
    """Box walls; ``grow`` pushes every wall outward by that distance (used to relax the box for RRT)."""
    if args_cli.walls == "none":
        return []
    cuboid_cls = FixedCuboid if args_cli.walls == "physics" else VisualCuboid
    x0, x1, y0, y1, z1 = X_MIN - grow, X_MAX + grow, Y_MIN - grow, Y_MAX + grow, Z_MAX + grow
    t, sz = WALL_T, z1 - Z_MIN
    sx, sy = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    zc = Z_MIN + (sz + t) / 2.0
    specs = {
        "back": ((x0 - t / 2, cy, zc), (t, sy + 2 * t, sz + t)),
        "front": ((x1 + t / 2, cy, zc), (t, sy + 2 * t, sz + t)),
        "left": ((cx, y0 - t / 2, zc), (sx, t, sz + t)),
        "right": ((cx, y1 + t / 2, zc), (sx, t, sz + t)),
        "ceiling": ((cx, cy, z1 + t / 2), (sx + 2 * t, sy + 2 * t, t)),
    }
    walls = []
    for name, (pos, size) in specs.items():
        wall = cuboid_cls(
            prim_path=f"/World/RmpBox/{name}",
            name=f"rmp_box_{name}",
            position=np.array(pos) + origin,
            scale=np.array(size),
            size=1.0,
            color=np.array([0.6, 0.7, 0.9]),
        )
        if not args_cli.show_walls:
            UsdGeom.Imageable(wall.prim).MakeInvisible()
        walls.append(_NumpyPrimProxy(wall))
    return walls


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def top_down_rot(yaw: float = 0.0) -> np.ndarray:
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


def rot_to_quat(rot: np.ndarray) -> np.ndarray:
    return quat_from_matrix(torch.as_tensor(rot, dtype=torch.float32)).numpy().astype(np.float64)


# ----------------------------------------------------------------------------------------------------------------------
# Swappable planners. All of them expose the same small interface:
#   active_joints, cfg, reactive, failed, finished, reset(), set_goal(pos, quat_or_None, q), compute(q, qd, dt) -> (q_t, qd_t)
# ----------------------------------------------------------------------------------------------------------------------
def _base_pose(robot):
    return (
        robot.data.root_pos_w[0].cpu().numpy().astype(np.float64),
        robot.data.root_quat_w[0].cpu().numpy().astype(np.float64),
    )


class ReactivePlanner:
    """RmpFlow / RmpFlowSmoothed: a reactive policy that is stepped every control tick."""

    reactive = True

    def __init__(self, label, cls, cfg, walls, robot):
        self.label, self.cls, self.cfg, self.walls, self.robot = label, cls, cfg, walls, robot
        self.failed = False
        self.finished = False  # a reactive policy never "finishes": the controller checks the TCP error
        self.pos, self.quat = None, None
        self.stats = {}
        self._build()
        self.active_joints = list(self.impl.get_active_joints())

    def _build(self):
        impl = self.cls(**self.cfg)
        for wall in self.walls:
            impl.add_cuboid(wall, static=True)
        impl.update_world()
        impl.set_robot_base_pose(*_base_pose(self.robot))
        self.impl = impl

    def reset(self):
        self._build()
        self.failed = False

    def set_goal(self, pos, quat, q):
        self.pos, self.quat = pos, quat

    def compute(self, q, qd, dt):
        if self.quat is None:
            self.impl.set_end_effector_target(target_position=self.pos, target_orientation=None)
        else:
            self.impl.set_end_effector_target(self.pos, self.quat)
        return self.impl.compute_joint_targets(q, qd, np.empty(0), np.empty(0), dt)


class _LinearTraj:
    """Piecewise-linear joint-space path, each segment timed by the slowest joint."""

    def __init__(self, waypoints: np.ndarray, vmax: np.ndarray):
        self.wp = np.asarray(waypoints, dtype=np.float64)
        seg = np.max(np.abs(np.diff(self.wp, axis=0)) / vmax, axis=1)
        self.t = np.r_[0.0, np.cumsum(np.maximum(seg, 0.02))]
        self.duration = float(self.t[-1])

    def sample(self, t: float):
        t = float(np.clip(t, 0.0, self.duration))
        i = int(min(np.searchsorted(self.t, t, side="right") - 1, len(self.wp) - 2))
        dt = self.t[i + 1] - self.t[i]
        a = (t - self.t[i]) / dt
        q = self.wp[i] + a * (self.wp[i + 1] - self.wp[i])
        v = np.zeros_like(q) if t >= self.duration else (self.wp[i + 1] - self.wp[i]) / dt
        return q, v


class _LulaTraj:
    """Wraps a LulaTrajectory (time-optimal, velocity/acceleration/jerk limited)."""

    def __init__(self, traj):
        self.traj = traj
        self.duration = float(traj.end_time - traj.start_time)

    def sample(self, t: float):
        t_abs = float(np.clip(self.traj.start_time + t, self.traj.start_time, self.traj.end_time))
        q, v = self.traj.get_joint_targets(t_abs)
        return np.asarray(q, dtype=np.float64), np.asarray(v, dtype=np.float64)


class RrtPlanner:
    """Lula RRT: plans a collision-free joint-space path once per goal, then follows it as a timed trajectory."""

    reactive = False

    def __init__(self, label, cfg, walls, robot):
        self.label, self.cfg, self.walls, self.robot = label, cfg, walls, robot
        self.failed = False
        self.traj = None
        self.t = 0.0
        self.goal = None
        self._goal_key = None
        self._clock = 0.0  # sim time since the planner was created (the trajectory clock restarts on every plan)
        self._last_replan = -1e9
        self.stats = {"plans": 0, "failures": 0, "replans": 0, "plan_ms": 0.0}
        self._diagnosed = False
        self.gen = None
        self.vmax = JOINT_VEL_DEFAULT * args_cli.traj_vel_scale
        self._build()
        self.active_joints = list(self.impl.get_active_joints())
        if args_cli.traj_mode == "lula" and LulaCSpaceTrajectoryGenerator is not None:
            try:
                self.gen = LulaCSpaceTrajectoryGenerator(
                    robot_description_path=cfg["robot_description_path"], urdf_path=cfg["urdf_path"]
                )
                self.gen.set_c_space_velocity_limits(np.asarray(self.gen.get_c_space_velocity_limits()) * args_cli.traj_vel_scale)
                self.gen.set_c_space_acceleration_limits(
                    np.asarray(self.gen.get_c_space_acceleration_limits()) * args_cli.traj_acc_scale
                )
                self.vmax = np.asarray(self.gen.get_c_space_velocity_limits(), dtype=np.float64)
            except Exception as e:
                self.gen = None
                print(f"[WARN] LulaCSpaceTrajectoryGenerator unavailable ({e!r}); using linear time-parameterisation")
        print(f"[INFO] RRT trajectory mode: {'lula' if self.gen is not None else 'linear'} | joint vel caps {np.round(self.vmax, 2)}")

    def _build(self):
        impl = RRT(**self.cfg)
        for fn, val in (("set_max_iterations", args_cli.rrt_max_iter), ("set_random_seed", args_cli.rrt_seed)):
            try:
                getattr(impl, fn)(val)
            except Exception as e:
                print(f"[WARN] RRT.{fn} not available ({e!r})")
        for wall in self.walls:
            impl.add_cuboid(wall, static=True)
        impl.update_world()
        impl.set_robot_base_pose(*_base_pose(self.robot))
        self.impl = impl

    def reset(self):
        self._build()
        self.traj, self.t, self.goal, self._goal_key, self.failed = None, 0.0, None, None, False
        self._diagnosed = False

    # -- planning ------------------------------------------------------------------------------------------------
    def diagnose_start(self, q: np.ndarray):
        """RRT needs a valid (in-limits, collision-free) START. Test it against each wall separately to find the culprit."""
        print(f"[DIAG] RRT rejected the start configuration {np.round(q, 4)}. Testing it against each obstacle ...")
        subsets = [("no walls", [])] + [(str(getattr(w, "name", f"wall{i}")), [w]) for i, w in enumerate(self.walls)]
        rows = []
        for label, ws in subsets:
            try:
                impl = RRT(**self.cfg)
                for w in ws:
                    impl.add_cuboid(w, static=True)
                impl.update_world()
                impl.set_robot_base_pose(*_base_pose(self.robot))
                impl.set_cspace_target(q + 0.02)  # a tiny c-space move: only succeeds if the start itself is valid
                ok = impl.compute_path(q, np.empty(0)) is not None
            except Exception as e:
                ok = f"error {e!r}"
            rows.append((label, ok))
            print(f"    start valid with only [{label}] as obstacle: {ok}")
        if rows[0][1] is not True:
            print("    -> invalid even with NO walls: a joint limit or a self-collision in the RRT robot model "
                  "(check the start joint values above, e.g. q4)")
        else:
            bad = [lbl for lbl, ok in rows[1:] if ok is not True]
            print(f"    -> the start pose collides with: {bad}. Try --rrt_wall_offset 0.05 (RRT walls only), "
                  "move that wall with --x_min/--x_max/--y_min/--y_max/--z_max, or start from a pose further from it.")

    def _time_parameterize(self, path: np.ndarray):
        keep = [0]
        for i in range(1, len(path)):
            if np.linalg.norm(path[i] - path[keep[-1]]) > 1e-6:
                keep.append(i)
        path = path[keep]
        if len(path) < 2:  # already at the goal
            return _LinearTraj(np.vstack([path[0], path[0] + 1e-9]), self.vmax)
        if self.gen is not None:
            try:
                traj = self.gen.compute_c_space_trajectory(path)
                if traj is not None:
                    return _LulaTraj(traj)
            except Exception as e:
                print(f"[WARN] Lula trajectory generation failed ({e!r}); falling back to linear")
        return _LinearTraj(path, self.vmax)

    def _plan(self, pos, quat, q) -> bool:
        path, ms = None, 0.0
        for attempt in range(1 + max(0, args_cli.rrt_retries)):
            try:
                if attempt > 0 and hasattr(self.impl, "set_random_seed"):
                    self.impl.set_random_seed(args_cli.rrt_seed + attempt)
                self.impl.set_end_effector_target(target_translation=pos, target_orientation=quat)
                t0 = time.time()
                path = self.impl.compute_path(q, np.empty(0))
                ms += (time.time() - t0) * 1000.0
            except Exception as e:
                print(f"[WARN] RRT planning raised {e!r}")
                path = None
            if path is not None and len(path) > 0:
                break
        self.stats["plans"] += 1
        self.stats["plan_ms"] += ms
        if path is None or len(path) == 0:
            self.stats["failures"] += 1
            self.failed, self.traj = True, None
            if not self._diagnosed:
                self._diagnosed = True
                self.diagnose_start(np.asarray(q, dtype=np.float64))
            print(f"[PLAN] RRT FAILED ({1 + max(0, args_cli.rrt_retries)} attempts, {ms:.0f} ms) to {np.round(pos, 3)}")
            return False
        self.traj = self._time_parameterize(np.asarray(path, dtype=np.float64))
        self.t, self.failed = 0.0, False
        print(f"[PLAN] RRT: {len(path)} waypoints, planned in {ms:.0f} ms, trajectory {self.traj.duration:.2f} s")
        return True

    def set_goal(self, pos, quat, q):
        key = (tuple(np.round(pos, 5)), None if quat is None else tuple(np.round(quat, 4)))
        if key == self._goal_key:
            return
        self._goal_key = key
        self.goal = (np.array(pos), None if quat is None else np.array(quat))
        self._plan(pos, quat, q)

    @property
    def finished(self) -> bool:
        return self.traj is not None and self.t >= self.traj.duration - 1e-9

    def compute(self, q, qd, dt):
        if self.traj is None:
            return q.copy(), np.zeros_like(q)
        self.t = min(self.t + dt, self.traj.duration)
        self._clock += dt
        q_des, v_des = self.traj.sample(self.t)
        if (
            not self.finished
            and self.goal is not None
            and np.max(np.abs(q - q_des)) > args_cli.replan_dev
            and self._clock - self._last_replan > 1.0
        ):
            print(f"[PLAN] arm deviates {np.max(np.abs(q - q_des)):.2f} rad from the trajectory - replanning")
            self.stats["replans"] += 1
            self._last_replan = self._clock
            if self._plan(self.goal[0], self.goal[1], q):
                q_des, v_des = self.traj.sample(0.0)
        return q_des, v_des


def make_planner(name: str, walls: list, robot):
    try:
        pairs_p = get_pairs("get_supported_robot_policy_pairs")
        pairs_r = get_pairs("get_supported_robot_path_planner_pairs")
        print(f"[INFO] library support for Franka -> policies: {pairs_p.get('Franka')} | path planners: {pairs_r.get('Franka')}")
    except Exception:
        pass
    if name in ("rmpflow", "rmpflow_smoothed"):
        cls = RmpFlow if name == "rmpflow" else RmpFlowSmoothed
        if cls is None:
            raise RuntimeError("RmpFlowSmoothed is not available in this Isaac Sim build")
        cfg = apply_rmp_overrides(load_supported_motion_policy_config("Franka", "RMPflow"), args_cli.rmp_param)
        return ReactivePlanner(name, cls, cfg, walls, robot)
    if name == "rrt":
        if RRT is None or load_supported_path_planner_config is None:
            raise RuntimeError("Lula RRT / load_supported_path_planner_config are not available in this Isaac Sim build")
        if args_cli.rmp_param:
            print("[WARN] --rmp_param only applies to the RMPflow planners; ignored for RRT")
        return RrtPlanner(name, load_supported_path_planner_config("Franka", "RRT"), walls, robot)
    raise ValueError(name)


def get_pairs(fn_name: str) -> dict:
    for mod in ("isaacsim.robot_motion.motion_generation", "isaacsim.robot_motion.motion_generation.interface_config_loader"):
        try:
            return getattr(importlib.import_module(mod), fn_name)()
        except Exception:
            continue
    return {}


# ----------------------------------------------------------------------------------------------------------------------
# State machine
# ----------------------------------------------------------------------------------------------------------------------
class LulaPickPlace:
    def __init__(self, env, robot, walls: list):
        self.env, self.robot = env, robot
        self.device = env.device
        self.dt = float(env.step_dt)
        self.hand_id = robot.find_bodies("panda_hand")[0][0]
        self.tcp_offset = torch.tensor([[0.0, 0.0, TCP_OFFSET_Z]], device=self.device)

        self.action_dim = env.action_manager.total_action_dim
        terms = dict(zip(env.action_manager.active_terms, env.action_manager.action_term_dim))
        if self.action_dim != 8:
            raise RuntimeError(f"Expected an 8-dim action (7 arm joint positions + gripper) but the env has: {terms}")
        print(f"[INFO] action terms: {terms}")

        self.planner = make_planner(args_cli.planner, walls, robot)
        self.cfg = self.planner.cfg
        print(f"[INFO] planner: {self.planner.label} | active joints: {self.planner.active_joints}")
        self.arm_ids = list(robot.find_joints(self.planner.active_joints, preserve_order=True)[0])
        self.action_perm = self._action_permutation()

        try:
            stiff = robot.data.joint_stiffness[0, self.arm_ids].cpu().numpy().astype(np.float64)
            damp = robot.data.joint_damping[0, self.arm_ids].cpu().numpy().astype(np.float64)
            self.lead_tau = args_cli.vel_ff * np.divide(damp, stiff, out=np.zeros_like(damp), where=stiff > 1e-6)
        except Exception as e:
            print(f"[WARN] could not read joint stiffness/damping ({e!r}); velocity feed-forward disabled")
            self.lead_tau = np.zeros(len(self.arm_ids))
        self.joint_limits = robot.data.soft_joint_pos_limits[0, self.arm_ids].cpu().numpy().astype(np.float64)
        print(f"[INFO] velocity feed-forward lead time per arm joint [s]: {np.round(self.lead_tau, 3)}")

        try:
            self.kin = LulaKinematicsSolver(
                robot_description_path=self.cfg["robot_description_path"], urdf_path=self.cfg["urdf_path"]
            )
        except Exception as e:
            self.kin = None
            print(f"[WARN] Lula kinematics solver unavailable ({e!r}); using a top-down gripper with yaw 0")

        self.phases: list[Phase] = []
        self.idx = 0
        self.phase_t = 0.0
        self.failed = False
        self.finished = False
        self.err = 0.0
        self.target_pos = np.zeros(3)
        self.target_quat = rot_to_quat(top_down_rot(0.0))
        self._last_tcp = self._last_final = np.zeros(3)

    def _action_permutation(self) -> list[int]:
        try:
            term = self.env.action_manager.get_term("arm_action")
            ids = term._joint_ids
            if isinstance(ids, slice):
                ids = list(range(self.robot.num_joints))[ids]
            perm = [self.arm_ids.index(j) for j in list(ids)]
            if perm != list(range(len(perm))):
                print(f"[INFO] reordering planner joints to match the action term: {perm}")
            return perm
        except Exception as e:
            print(f"[WARN] could not verify the arm action joint order ({e!r}); assuming panda_joint1..7")
            return list(range(7))

    def _gripper_down_quat(self, extra_yaw: float) -> np.ndarray:
        rot = top_down_rot(0.0)
        if self.kin is not None:
            try:
                q0 = self.robot.data.joint_pos[0, self.arm_ids].cpu().numpy().astype(np.float64)
                _, r_fk = self.kin.compute_forward_kinematics(self.cfg["end_effector_frame_name"], q0)
                r_base = matrix_from_quat(self.robot.data.root_quat_w[0:1])[0].cpu().numpy().astype(np.float64)
                r_w = r_base @ np.asarray(r_fk, dtype=np.float64)
                x = r_w[:, 0].copy()
                x[2] = 0.0
                print(f"[DIAG] start TCP approach axis (z): {np.round(r_w[:, 2], 3)}  (~[0 0 -1] = pointing down)")
                if r_w[2, 2] < -0.8 and np.linalg.norm(x) > 1e-3:
                    x /= np.linalg.norm(x)
                    z = np.array([0.0, 0.0, -1.0])
                    rot = np.stack([x, np.cross(z, x), z], axis=1)
                else:
                    print("[WARN] the start TCP does not point down; using a top-down gripper with yaw 0")
            except Exception as e:
                print(f"[WARN] Lula FK failed ({e!r}); using a top-down gripper with yaw 0")
        return rot_to_quat(rot_z(extra_yaw) @ rot)

    def reset(self):
        self.planner.reset()
        obj_pos = self.env.scene[args_cli.object_asset].data.root_pos_w[0].cpu().numpy().astype(np.float64)
        goal_pos = self.env.scene[args_cli.goal_asset].data.root_pos_w[0].cpu().numpy().astype(np.float64)
        origin = self.robot.data.root_pos_w[0].cpu().numpy().astype(np.float64)
        self.target_quat = self._gripper_down_quat(np.deg2rad(args_cli.grasp_yaw_deg))

        grasp_off = np.array(args_cli.grasp_offset)
        grasp = obj_pos + grasp_off
        place = goal_pos + np.array(args_cli.place_offset) + grasp_off
        hover = np.array([0.0, 0.0, args_cli.hover_height])

        def capped(p: np.ndarray, label: str) -> np.ndarray:
            p = p.copy()
            if p[2] > origin[2] + MAX_TCP_Z:
                print(f"[WARN] {label} z={p[2]:.2f} is above box clearance ({origin[2] + MAX_TCP_Z:.2f}); clamping")
                p[2] = origin[2] + MAX_TCP_Z
            return p

        above_obj = capped(grasp + hover, "hover over object")
        above_goal = capped(place + hover, "hover over goal")
        o, c = args_cli.gripper_open, args_cli.gripper_close
        f = args_cli.force_orient  # enforce the orientation everywhere (useful to compare planners fairly)

        self.phases = [
            Phase("pre-grasp hover", above_obj, o, enforce_orient=f),
            Phase("descend to object", grasp, o, enforce_orient=True),
            Phase("close gripper", None, c, wait=GRASP_WAIT, enforce_orient=True),
            Phase("lift", above_obj, c, enforce_orient=True),
            Phase("transfer", above_goal, c, enforce_orient=True),
            Phase("descend to place", place, c, enforce_orient=True),
            Phase("release", None, o, wait=RELEASE_WAIT, enforce_orient=True),
            Phase("retreat", above_goal, o, enforce_orient=f),
            Phase("settle", None, o, wait=HOLD_AFTER_RELEASE, enforce_orient=f),
        ]
        self.idx, self.phase_t = 0, 0.0
        self.failed = self.finished = False
        self.target_pos = self._tcp()

        print("\n[DIAG] New Episode Initialized:")
        print(f"  Planner         : {self.planner.label}")
        print(f"  Object Position : {np.round(obj_pos, 3)}")
        print(f"  Goal Position   : {np.round(goal_pos, 3)}")
        print(f"  Grasp Target    : {np.round(grasp, 3)}")
        print(f"  Pre-Grasp Hover : {np.round(above_obj, 3)}")
        print(f"  Place Target    : {np.round(place, 3)}")
        print(f"  Above Goal Hover: {np.round(above_goal, 3)}\n")
        self._announce()

    def _tcp(self) -> np.ndarray:
        hand_pos = self.robot.data.body_pos_w[:, self.hand_id]
        hand_quat = self.robot.data.body_quat_w[:, self.hand_id]
        return (hand_pos + quat_apply(hand_quat, self.tcp_offset))[0].cpu().numpy().astype(np.float64)

    def status(self) -> str:
        ph = self.phases[min(self.idx, len(self.phases) - 1)]
        diff = self._last_tcp - self._last_final
        return (
            f"[{self.planner.label}|{ph.name}] t={self.phase_t:4.1f}s err={self.err * 1000:6.1f} mm "
            f"(dx={diff[0] * 1000:+5.1f}, dy={diff[1] * 1000:+5.1f}, dz={diff[2] * 1000:+5.1f}) | "
            f"TCP {np.round(self._last_tcp, 3)} -> goal {np.round(self._last_final, 3)}"
        )

    def get_action(self) -> torch.Tensor:
        ph = self.phases[min(self.idx, len(self.phases) - 1)]
        tcp = self._tcp()
        if ph.goal is not None:
            self.target_pos = ph.goal
        final = self.target_pos
        self._last_tcp, self._last_final = tcp, final

        q = self.robot.data.joint_pos[0, self.arm_ids].cpu().numpy().astype(np.float64)
        qd = self.robot.data.joint_vel[0, self.arm_ids].cpu().numpy().astype(np.float64)

        # --- the swappable part: any planner turns (goal, current joint state) into joint targets -----------------
        self.planner.set_goal(self.target_pos, self.target_quat if ph.enforce_orient else None, q)
        q_target, qd_target = self.planner.compute(q, qd, self.dt)
        q_cmd = np.clip(q_target + self.lead_tau * qd_target, self.joint_limits[:, 0], self.joint_limits[:, 1])
        if not np.all(np.isfinite(q_cmd)):
            print("[SAFETY] non-finite planner output - holding the current joint positions")
            q_cmd = q.copy()

        if args_cli.verbose_debug:
            print(f"[DEBUG][{self.planner.label}|{ph.name}] TCP: {np.round(tcp, 3)} | Goal: {np.round(final, 3)} | "
                  f"Err: {np.linalg.norm(tcp - final) * 1000:.1f}mm")
            print(f"  q: {np.round(q, 3)}\n  q_target: {np.round(q_target, 3)}\n  qd_target: {np.round(qd_target, 3)}\n"
                  f"  q_cmd: {np.round(q_cmd, 3)}")

        action = torch.zeros(1, self.action_dim, device=self.device)
        action[0, :7] = torch.as_tensor(q_cmd, dtype=torch.float32, device=self.device)[self.action_perm]
        action[0, 7] = ph.gripper

        if not self.finished and not self.failed:
            self.phase_t += self.dt
            self.err = float(np.linalg.norm(tcp - final))
            if ph.wait is not None:
                reached = self.phase_t >= ph.wait
            else:
                reached = self.err < args_cli.pos_tol or (
                    not self.planner.reactive and self.planner.finished and self.err < args_cli.path_goal_tol
                )
            if self.planner.failed and ph.wait is None:
                self._fail(f"'{ph.name}': {self.planner.label} found no collision-free path to {np.round(final, 3)}")
            elif reached:
                print(f"[INFO] Phase '{ph.name}' completed (err={self.err * 1000:.1f}mm, t={self.phase_t:.2f}s)")
                self._advance()
            elif self.phase_t > args_cli.phase_timeout:
                self._fail(
                    f"'{ph.name}' timed out at t={self.phase_t:.1f}s: TCP {np.round(tcp, 3)} vs goal {np.round(final, 3)} "
                    f"(diff {np.round(tcp - final, 3)})"
                )
        return action

    def _fail(self, msg: str):
        if args_cli.ignore_timeouts:
            print(f"[WARN] {msg} - continuing (--ignore_timeouts)")
            self._advance()
        else:
            self.failed = True
            print(f"[ERROR] {msg}")

    def _announce(self):
        ph = self.phases[self.idx]
        goal = "hold" if ph.goal is None else np.round(ph.goal, 3)
        print(f"[INFO] phase {self.idx + 1}/{len(self.phases)}: {ph.name} | TCP goal {goal} | orient {'on' if ph.enforce_orient else 'off'}")

    def _advance(self):
        self.idx += 1
        self.phase_t = 0.0
        if self.idx >= len(self.phases):
            self.finished = True
        else:
            self._announce()


# ----------------------------------------------------------------------------------------------------------------------
# Recording plumbing
# ----------------------------------------------------------------------------------------------------------------------
def setup_output_directories() -> tuple[str, str]:
    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"[INFO] Created output directory: {output_dir}")
    return output_dir, output_file_name


def create_environment_config(output_dir: str, output_file_name: str):
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.env_name = args_cli.task.split(":")[-1]

    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    else:
        print("[WARN] No success termination term found in the environment - nothing can be exported!")

    env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False

    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    return env_cfg, success_term


def process_success_condition(env, success_term, success_step_count: int) -> tuple[int, bool]:
    if success_term is None:
        return success_step_count, False
    if bool(success_term.func(env, **success_term.params)[0]):
        success_step_count += 1
        if success_step_count >= args_cli.num_success_steps:
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], dtype=torch.bool, device=env.device))
            env.recorder_manager.export_episodes([0])
            print("[INFO] Goal reached! Demonstration exported.")
            return success_step_count, True
    else:
        success_step_count = 0
    return success_step_count, False


def run_collection(env, success_term, rate_limiter):
    robot = env.scene["robot"]
    origin = robot.data.root_pos_w[0].cpu().numpy().astype(np.float64)

    grow = args_cli.rrt_wall_offset if args_cli.planner == "rrt" else 0.0
    if grow:
        print(f"[INFO] RRT walls pushed outward by {grow:.3f} m")
    walls = build_box_walls(origin, grow)
    controller = LulaPickPlace(env, robot, walls)
    if args_cli.draw_box:
        draw_walls(origin)

    max_episodes = args_cli.max_episodes if args_cli.max_episodes > 0 else 5 * args_cli.num_demos

    def reset_episode():
        env.sim.reset()
        env.recorder_manager.reset()
        env.reset()
        controller.reset()

    print("\n" + "=" * 70)
    print(f"DEMONSTRATION RECORDER | planner: {controller.planner.label}")
    print(f"Target demos: {args_cli.num_demos} | max episodes: {max_episodes} | env step dt: {controller.dt:.4f} s")
    print("=" * 70 + "\n")

    reset_episode()
    total_attempts = 1
    successful_demos = 0
    success_step_count, step = 0, 0
    log_every = max(1, int(round(1.0 / controller.dt)))

    while simulation_app.is_running():
        action = controller.get_action()
        _, _, terminated, truncated, _ = env.step(action)
        step += 1
        if step % log_every == 0:
            print("   ", controller.status())

        if bool(terminated.any() or truncated.any()):
            print("[WARN] environment terminated the episode early - this episode is discarded")
            total_attempts += 1
            success_step_count = 0
            if total_attempts > max_episodes:
                break
            controller.reset()
            continue

        success_step_count, exported_now = process_success_condition(env, success_term, success_step_count)
        if exported_now:
            successful_demos += 1
            print(f"[INFO] Recorded {successful_demos}/{args_cli.num_demos} demos (Total attempts so far: {total_attempts})")
            if successful_demos >= args_cli.num_demos:
                break
            total_attempts += 1
            success_step_count = 0
            reset_episode()
        elif controller.failed or controller.finished:
            why = "planner failed / timed out" if controller.failed else "finished without the success condition"
            print(f"[WARN] episode {total_attempts} ended without success ({why})")
            total_attempts += 1
            success_step_count = 0
            if total_attempts > max_episodes:
                print(f"[WARN] reached max_episodes={max_episodes}, stopping")
                break
            reset_episode()

        if env.sim.is_stopped():
            break
        if rate_limiter:
            rate_limiter.sleep(env)

    stats = getattr(controller.planner, "stats", {})
    print("\n" + "=" * 70)
    print("[DONE] Collection Summary:")
    print(f"  Planner                : {controller.planner.label}")
    print(f"  Total Attempts Made    : {total_attempts}")
    print(f"  Successful Completions : {successful_demos}")
    print(f"  Success Rate           : {(successful_demos / total_attempts) * 100:.1f}%")
    if stats.get("plans"):
        print(f"  RRT plans / failures / replans : {stats['plans']} / {stats['failures']} / {stats['replans']}"
              f"  (mean plan time {stats['plan_ms'] / stats['plans']:.0f} ms)")
    print("=" * 70 + "\n")


def main():
    output_dir, output_file_name = setup_output_directories()
    env_cfg, success_term = create_environment_config(output_dir, output_file_name)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    rate_limiter = RateLimiter(args_cli.step_hz) if args_cli.step_hz > 0 else None
    try:
        run_collection(env, success_term, rate_limiter)
    finally:
        env.close()
    print(f"[INFO] HDF5 dataset written to: {os.path.abspath(args_cli.dataset_file)}")


if __name__ == "__main__":
    main()
    simulation_app.close()