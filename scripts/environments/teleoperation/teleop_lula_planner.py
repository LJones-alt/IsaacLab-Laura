# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spacemouse teleoperation through Lula RMPflow (joint-space env, no IK, no APF).

The spacemouse gives a *delta end-effector command* (dx, dy, dz, rx, ry, rz, gripper) exactly like in teleop_se3_agent.py.
Instead of feeding it to differential IK, the deltas move a task-space target ("carrot") and RMPflow plans collision-free
joint motion towards it. What goes into ``env.step`` is a joint-space action:

    action = [ 7 absolute arm joint-position targets | gripper open(+1)/close(-1) ]

Safety layers (all active at once):
  1. RMPflow itself: avoids the virtual box (walls + ceiling), joint limits and self-collisions.
  2. The carrot is clamped inside the box (with a margin) and above a minimum TCP height.
  3. The target is always anchored to the real TCP (TCP + device delta * lookahead, at most ``--max_lead`` ahead): zero
     input = the pose is latched and held, and nothing can wind up while RMPflow holds the arm back.
  4. Orientation: gripper-down start orientation, tilt limited to ``--max_tilt_deg`` (or fully held).
  5. Per-step joint-velocity cap on the commanded joint targets.

    ./isaaclab.sh -p scripts/.../teleop_spacemouse_lula.py --task Dev-IK-Rel-Place-v0 --teleop_device spacemouse
"""

import argparse
import sys
import time
from collections.abc import Callable
from enum import Enum

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Spacemouse teleoperation through Lula RMPflow.")
parser.add_argument("--task", type=str, default="Dev-IK-Rel-Place-v0", help="Name of the task (must have a joint-space action).")
parser.add_argument("--teleop_device", type=str, default="spacemouse", help="spacemouse, keyboard or gamepad.")
parser.add_argument("--sensitivity", type=float, default=1.0, help="Device sensitivity factor (as in teleop_se3_agent.py).")
# --- how device deltas become target motion --------------------------------------------------------------------------
parser.add_argument("--pos_scale", type=float, default=0.5, help="Scale on the device position delta per env step.")
parser.add_argument("--rot_scale", type=float, default=0.5, help="Scale on the device rotation delta per env step.")
parser.add_argument("--orientation", choices=["teleop", "hold", "free"], default="teleop",
                    help="teleop: device rotation deltas move the target orientation; hold: gripper stays pointing down; "
                         "free: position-only target (orientation not controlled; can avoid orientation/joint-limit lockups).")
parser.add_argument("--lookahead", type=float, default=0.6,
                    help="Target = TCP + device_delta * lookahead (anchored to the real TCP, so it never winds up). "
                         "RMPflow's attractor saturates beyond ~1-2 cm, so keep the lead small for fine control.")
parser.add_argument("--max_tilt_deg", type=float, default=30.0, help="Max tilt of the gripper away from pointing straight down.")
# --- safety ----------------------------------------------------------------------------------------------------------
parser.add_argument("--max_lead", type=float, default=0.03, help="Max distance the target may be ahead of the TCP [m].")
parser.add_argument("--max_rot_lead_deg", type=float, default=10.0,
                    help="Max angle the target orientation may be ahead of the real TCP orientation [deg].")
parser.add_argument("--box_margin", type=float, default=0.06, help="TCP target stays this far inside the box walls [m].")
parser.add_argument("--min_tcp_z", type=float, default=0.03, help="Lowest TCP height above the robot base plane [m].")
parser.add_argument("--joint_vel_scale", type=float, default=1.0, help="Scale on the per-joint velocity caps.")
parser.add_argument("--vel_ff", type=float, default=1.0,
                    help="Velocity feed-forward scale: q_cmd = q_target + vel_ff * (damping/stiffness) * qdot_target.")
# --- RMPflow / box ---------------------------------------------------------------------------------------------------
parser.add_argument("--walls", choices=["visual", "physics", "none"], default="visual",
                    help="visual: RMPflow obstacles only; physics: also PhysX colliders; none: no box.")
parser.add_argument("--show_walls", action="store_true", help="Render the walls (they would appear in camera images!).")
parser.add_argument("--no_draw_box", action="store_true", help="Do not draw the box wireframe in the viewport.")
parser.add_argument("--rmp_param", action="append", default=[], metavar="GROUP/KEY=VALUE",
                    help="Override an RMPflow parameter (repeatable).")
# --- optional recording ----------------------------------------------------------------------------------------------
parser.add_argument("--record", action="store_true", help="Record the joint-space actions as HDF5 demonstrations.")
parser.add_argument("--dataset_file", type=str, default="docs/datasets/lula_teleop_dataset.hdf5", help="HDF5 output path.")
parser.add_argument("--num_demos", type=int, default=10, help="Stop after this many successful demos (with --record).")
parser.add_argument("--num_success_steps", type=int, default=10, help="Consecutive success steps that conclude a demo.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

import gymnasium as gym
import numpy as np
import torch
from pxr import UsdGeom

from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.devices.teleop_device_factory import create_teleop_device
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_from_matrix

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

# Lula / RMPflow live in an Isaac Sim extension that is NOT enabled by default in Isaac Lab's kit file.
from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.robot_motion.motion_generation")
simulation_app.update()

from isaacsim.core.api.objects.cuboid import FixedCuboid, VisualCuboid  # noqa: E402
from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver, RmpFlow  # noqa: E402
from isaacsim.robot_motion.motion_generation.interface_config_loader import (  # noqa: E402
    load_supported_motion_policy_config,
)

# ----------------------------------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------------------------------
# Box around the robot, in the robot-base frame (floor = Z_MIN is the table/ground and is not an RMPflow obstacle).
X_MIN, X_MAX = -0.25, 0.40
Y_MIN, Y_MAX = -0.73, 0.73
Z_MIN, Z_MAX = 0.0, 0.9
WALL_T = 0.02
MAX_TCP_Z = Z_MAX - 0.30  # highest TCP a vertical hand can have without touching the ceiling

TCP_OFFSET_Z = 0.1034  # Lula's "right_gripper" frame relative to panda_hand
# per-joint velocity caps [rad/s], taken from get_desired_vel() in teleop_se3_agent.py
JOINT_VEL_MAX = np.array([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610])
DEADBAND = 1e-4  # device values below this are treated as zero


class Status(Enum):
    OK = 0  # target tracked
    CLAMPED = 1  # the request was limited by the box / lead / tilt limits
    BLOCKED = 2  # RMPflow is holding the arm back (obstacle, joint limit) while the target is ahead


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def draw_walls(draw, origin, colour=(0.0, 1.0, 0.0, 1.0)):
    """Draws the box as a wireframe in the viewport (viewport overlay only)."""
    c = [
        [X_MIN, Y_MIN, Z_MIN], [X_MAX, Y_MIN, Z_MIN], [X_MAX, Y_MAX, Z_MIN], [X_MIN, Y_MAX, Z_MIN],
        [X_MIN, Y_MIN, Z_MAX], [X_MAX, Y_MIN, Z_MAX], [X_MAX, Y_MAX, Z_MAX], [X_MIN, Y_MAX, Z_MAX],
    ]  # fmt: skip
    c = [list(np.array(p) + origin) for p in c]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    draw.clear_lines()
    draw.draw_lines([c[a] for a, _ in edges], [c[b] for _, b in edges], [colour] * 12, [2.0] * 12)


def _to_numpy(x):
    """Recursively convert torch tensors (possibly on GPU) to float64 numpy arrays."""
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
    def __class__(self):  # keep isinstance(..., FixedCuboid) checks inside Lula working
        return type(self._prim)

    def __getattr__(self, name):
        attr = getattr(self._prim, name)
        if callable(attr):

            def wrapped(*args, **kwargs):
                return _to_numpy(attr(*args, **kwargs))

            return wrapped
        return _to_numpy(attr)


def apply_rmp_overrides(rmp_cfg: dict, overrides: list[str]) -> dict:
    """Print RMPflow's collision parameters and optionally write a modified copy of the config yaml."""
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


def build_box_walls(origin: np.ndarray) -> list:
    """Four side walls + ceiling around the robot (the floor is the table / ground and is left out on purpose)."""
    if args_cli.walls == "none":
        return []
    cuboid_cls = FixedCuboid if args_cli.walls == "physics" else VisualCuboid  # VisualCuboid has no collider
    t, sz = WALL_T, Z_MAX - Z_MIN
    sx, sy = X_MAX - X_MIN, Y_MAX - Y_MIN
    cx, cy = (X_MIN + X_MAX) / 2.0, (Y_MIN + Y_MAX) / 2.0
    zc = Z_MIN + (sz + t) / 2.0
    specs = {  # name -> (centre, size), robot-base frame
        "back": ((X_MIN - t / 2, cy, zc), (t, sy + 2 * t, sz + t)),
        "front": ((X_MAX + t / 2, cy, zc), (t, sy + 2 * t, sz + t)),
        "left": ((cx, Y_MIN - t / 2, zc), (sx, t, sz + t)),
        "right": ((cx, Y_MAX + t / 2, zc), (sx, t, sz + t)),
        "ceiling": ((cx, cy, Z_MAX + t / 2), (sx + 2 * t, sy + 2 * t, t)),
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
        if not args_cli.show_walls:  # keep the walls out of the recorded camera images
            UsdGeom.Imageable(wall.prim).MakeInvisible()
        walls.append(_NumpyPrimProxy(wall))
    return walls


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def top_down_rot(yaw: float = 0.0) -> np.ndarray:
    """Rotation matrix (columns = x, y, z axes) of a gripper pointing straight down; yaw = 0 -> quat (0, 1, 0, 0)."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


def rot_to_quat(rot: np.ndarray) -> np.ndarray:
    return quat_from_matrix(torch.as_tensor(rot, dtype=torch.float32)).numpy().astype(np.float64)


def rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-9:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


def matrix_to_rotvec(rot: np.ndarray) -> np.ndarray:
    angle = float(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]) / (2.0 * np.sin(angle))
    return axis * angle


def orthonormalize(rot: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(rot)
    return u @ vt


def tilt_deg(rot: np.ndarray) -> float:
    """Angle between the gripper approach axis and straight down."""
    return float(np.degrees(np.arccos(np.clip(-rot[2, 2], -1.0, 1.0))))


def print_dashboard(lines: list[str], first_run=[True]):
    """Overwrites a fixed multi-line block in the terminal using ANSI escape codes."""
    if not first_run[0]:
        sys.stdout.write(f"\033[{len(lines)}A\033[J")
    first_run[0] = False
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


# ----------------------------------------------------------------------------------------------------------------------
# RMPflow teleop controller
# ----------------------------------------------------------------------------------------------------------------------
class LulaTeleop:
    """Turns delta end-effector commands into safe, collision-free joint-position actions with RMPflow."""

    def __init__(self, env, robot, walls: list, rmp_cfg: dict):
        self.env, self.robot, self.walls, self.rmp_cfg = env, robot, walls, rmp_cfg
        self.device = env.device
        self.dt = float(env.step_dt)  # one RMPflow call per env step
        self.hand_id = robot.find_bodies("panda_hand")[0][0]
        self.tcp_offset = torch.tensor([[0.0, 0.0, TCP_OFFSET_Z]], device=self.device)

        self.action_dim = env.action_manager.total_action_dim
        terms = dict(zip(env.action_manager.active_terms, env.action_manager.action_term_dim))
        if self.action_dim != 8:
            raise RuntimeError(
                f"Expected a joint-space action (7 arm joint positions + gripper = 8 dims) but the env has: {terms}. "
                "This script needs the env variant whose arm action is a JointPositionAction."
            )
        print(f"[INFO] action terms: {terms}")

        self.rmpflow = self._make_planner()
        active = list(self.rmpflow.get_active_joints())
        self.arm_ids = list(robot.find_joints(active, preserve_order=True)[0])
        print(f"[INFO] RMPflow active joints: {active}")
        self.action_perm = self._action_permutation()

        # Velocity feed-forward for the position-only action. The PD drive is  tau = k (q_cmd - q) - c qd,  so
        # q_cmd = q_plan + (c / k) * qd_plan gives the same behaviour as commanding the planned velocity directly.
        try:
            stiff = robot.data.joint_stiffness[0, self.arm_ids].cpu().numpy().astype(np.float64)
            damp = robot.data.joint_damping[0, self.arm_ids].cpu().numpy().astype(np.float64)
            self.lead_tau = args_cli.vel_ff * np.divide(damp, stiff, out=np.zeros_like(damp), where=stiff > 1e-6)
        except Exception as e:
            print(f"[WARN] could not read joint stiffness/damping ({e!r}); velocity feed-forward disabled")
            self.lead_tau = np.zeros(len(self.arm_ids))
        self.joint_limits = robot.data.soft_joint_pos_limits[0, self.arm_ids].cpu().numpy().astype(np.float64)
        self.max_step = args_cli.joint_vel_scale * JOINT_VEL_MAX * (self.dt + self.lead_tau)
        print(f"[INFO] velocity feed-forward lead [s]: {np.round(self.lead_tau, 3)} | joint vel caps [rad/s]: "
              f"{np.round(args_cli.joint_vel_scale * JOINT_VEL_MAX, 2)}")

        try:  # Lula forward kinematics, used to read the TCP yaw the robot starts with
            self.kin = LulaKinematicsSolver(
                robot_description_path=rmp_cfg["robot_description_path"], urdf_path=rmp_cfg["urdf_path"]
            )
        except Exception as e:
            self.kin = None
            print(f"[WARN] Lula kinematics solver unavailable ({e!r}); using a top-down gripper with yaw 0")

        self.origin = robot.data.root_pos_w[0].cpu().numpy().astype(np.float64)
        m = args_cli.box_margin
        self.ws_lo = self.origin + np.array([X_MIN + m, Y_MIN + m, max(Z_MIN, args_cli.min_tcp_z)])
        self.ws_hi = self.origin + np.array([X_MAX - m, Y_MAX - m, MAX_TCP_Z])

        self.target_pos = np.zeros(3)
        self.target_R = top_down_rot(0.0)
        self.target_quat = rot_to_quat(self.target_R)
        self.gripper = 1.0
        self.status = Status.OK
        self.flags: list[str] = []
        self.q_cmd = np.zeros(7)
        self._prev_tcp = np.zeros(3)
        self._stuck_t = 0.0
        self.hold_pos = np.zeros(3)  # latched pose while there is no position input
        self.holding = True
        self.rot_holding = True
        self.r_base = np.eye(3)
        self.orient_err = float("nan")

    # -- setup ---------------------------------------------------------------------------------------------------
    def _make_planner(self) -> RmpFlow:
        rmp = RmpFlow(**self.rmp_cfg)
        for wall in self.walls:
            rmp.add_cuboid(wall, static=True)
        rmp.update_world()
        rmp.set_robot_base_pose(
            self.robot.data.root_pos_w[0].cpu().numpy().astype(np.float64),
            self.robot.data.root_quat_w[0].cpu().numpy().astype(np.float64),
        )
        return rmp

    def _action_permutation(self) -> list[int]:
        """Index list so that ``q_rmp[perm]`` is ordered like the env's arm action term."""
        try:
            term = self.env.action_manager.get_term("arm_action")
            ids = term._joint_ids
            if isinstance(ids, slice):
                ids = list(range(self.robot.num_joints))[ids]
            perm = [self.arm_ids.index(j) for j in list(ids)]
            if perm != list(range(len(perm))):
                print(f"[INFO] reordering RMPflow joints to match the action term: {perm}")
            return perm
        except Exception as e:
            print(f"[WARN] could not verify the arm action joint order ({e!r}); assuming panda_joint1..7")
            return list(range(7))

    def _gripper_down_rot(self) -> np.ndarray:
        """Exactly vertical, gripper-down orientation that keeps the yaw of the start pose."""
        rot = top_down_rot(0.0)
        if self.kin is not None:
            try:
                q0 = self.robot.data.joint_pos[0, self.arm_ids].cpu().numpy().astype(np.float64)
                _, r_fk = self.kin.compute_forward_kinematics(self.rmp_cfg["end_effector_frame_name"], q0)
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
        return rot

    # -- per-episode ---------------------------------------------------------------------------------------------
    def reset(self):
        """Call after env.reset(): fresh planner, target = where the TCP is now."""
        self.rmpflow = self._make_planner()
        self.origin = self.robot.data.root_pos_w[0].cpu().numpy().astype(np.float64)
        self.target_R = self._gripper_down_rot()
        self.target_quat = rot_to_quat(self.target_R)
        self.target_pos = self._tcp()
        self.hold_pos, self.holding, self.rot_holding = self.target_pos.copy(), True, True
        self.r_base = matrix_from_quat(self.robot.data.root_quat_w[0:1])[0].cpu().numpy().astype(np.float64)
        self._prev_tcp = self.target_pos.copy()
        self.q_cmd = self.robot.data.joint_pos[0, self.arm_ids].cpu().numpy().astype(np.float64)
        self.gripper, self.status, self.flags, self._stuck_t = 1.0, Status.OK, [], 0.0
        print(f"[INFO] teleop target initialised at the TCP: {np.round(self.target_pos, 3)}")

    def _tcp(self) -> np.ndarray:
        hand_pos = self.robot.data.body_pos_w[:, self.hand_id]
        hand_quat = self.robot.data.body_quat_w[:, self.hand_id]
        return (hand_pos + quat_apply(hand_quat, self.tcp_offset))[0].cpu().numpy().astype(np.float64)

    # -- control -------------------------------------------------------------------------------------------------
    def _actual_rot(self, q: np.ndarray) -> np.ndarray | None:
        """World-frame orientation of Lula's TCP frame at joint positions q (forward kinematics)."""
        if self.kin is None:
            return None
        try:
            _, r_fk = self.kin.compute_forward_kinematics(self.rmp_cfg["end_effector_frame_name"], q)
            return self.r_base @ np.asarray(r_fk, dtype=np.float64)
        except Exception:
            return None

    def get_action(self, cmd: np.ndarray | None) -> torch.Tensor:
        """cmd = [dx, dy, dz, rx, ry, rz, gripper] from the device (None = teleop paused) -> (1, 8) joint action."""
        tcp = self._tcp()
        flags: list[str] = []
        q = self.robot.data.joint_pos[0, self.arm_ids].cpu().numpy().astype(np.float64)
        qd = self.robot.data.joint_vel[0, self.arm_ids].cpu().numpy().astype(np.float64)

        if cmd is None:
            dpos, drot = np.zeros(3), np.zeros(3)
        else:
            dpos = np.where(np.abs(cmd[0:3]) < DEADBAND, 0.0, cmd[0:3]) * args_cli.pos_scale
            drot = np.where(np.abs(cmd[3:6]) < DEADBAND, 0.0, cmd[3:6]) * args_cli.rot_scale
            self.gripper = float(cmd[6])
        moving = bool(np.any(dpos != 0.0))
        rotating = args_cli.orientation == "teleop" and bool(np.any(drot != 0.0))

        # 1) position target, anchored to the real TCP: moving -> a short lead along the device direction,
        #    no input -> latch the pose where the arm is and hold it (nothing keeps pulling the arm afterwards)
        if moving:
            self.holding = False
            lead = dpos * args_cli.lookahead
            n = float(np.linalg.norm(lead))
            if n > args_cli.max_lead:
                lead *= args_cli.max_lead / n
                flags.append("lead")
            wanted = tcp + lead
        else:
            if not self.holding:
                self.hold_pos, self.holding = tcp.copy(), True
            wanted = self.hold_pos
        target = np.clip(wanted, self.ws_lo, self.ws_hi)
        if np.any(np.abs(target - wanted) > 1e-9):
            flags.append("box")
        self.target_pos = target

        # 2) orientation target
        r_act = self._actual_rot(q)
        if r_act is not None:
            self.orient_err = float(np.degrees(np.linalg.norm(matrix_to_rotvec(self.target_R @ r_act.T))))
        if args_cli.orientation == "teleop" and r_act is not None:
            if rotating:
                self.rot_holding = False
                r_new = orthonormalize(rotvec_to_matrix(drot) @ self.target_R)  # delta in the base frame, like relative IK
                if tilt_deg(r_new) <= args_cli.max_tilt_deg or tilt_deg(r_new) < tilt_deg(self.target_R):
                    self.target_R = r_new
                else:
                    flags.append("tilt")
                err_vec = matrix_to_rotvec(self.target_R @ r_act.T)  # never let the target run far ahead of the arm
                ang = float(np.degrees(np.linalg.norm(err_vec)))
                if ang > args_cli.max_rot_lead_deg:
                    self.target_R = orthonormalize(
                        rotvec_to_matrix(err_vec * (args_cli.max_rot_lead_deg / ang)) @ r_act
                    )
                    flags.append("rot-lead")
            elif not self.rot_holding:  # rotation input stopped: latch the orientation the arm actually has
                self.target_R, self.rot_holding = orthonormalize(r_act), True
            self.target_quat = rot_to_quat(self.target_R)

        # 3) RMPflow: collision-free joint targets towards the target
        if args_cli.orientation == "free":
            self.rmpflow.set_end_effector_target(target_position=self.target_pos, target_orientation=None)
        else:
            self.rmpflow.set_end_effector_target(self.target_pos, self.target_quat)
        q_target, qd_target = self.rmpflow.compute_joint_targets(q, qd, np.empty(0), np.empty(0), self.dt)
        q_cmd = q_target + self.lead_tau * qd_target
        q_cmd = q + np.clip(q_cmd - q, -self.max_step, self.max_step)  # joint-velocity cap
        q_cmd = np.clip(q_cmd, self.joint_limits[:, 0], self.joint_limits[:, 1])
        if not np.all(np.isfinite(q_cmd)):
            print("[SAFETY] non-finite RMPflow output - holding the current joint positions")
            q_cmd = q.copy()
        self.q_cmd = q_cmd

        # 4) status: BLOCKED = the operator is commanding motion but the TCP is not moving
        speed = float(np.linalg.norm(tcp - self._prev_tcp)) / self.dt
        self._prev_tcp = tcp
        self._stuck_t = self._stuck_t + self.dt if ((moving or rotating) and speed < 0.005) else 0.0
        if self._stuck_t > 0.5:
            self.status = Status.BLOCKED
        elif flags:
            self.status = Status.CLAMPED
        else:
            self.status = Status.OK
        self.flags = flags

        action = torch.zeros(1, self.action_dim, device=self.device)
        action[0, :7] = torch.as_tensor(q_cmd, dtype=torch.float32, device=self.device)[self.action_perm]
        action[0, 7] = self.gripper  # +1 open / -1 close, straight from the device (BinaryJointPositionAction)
        return action

    def dashboard(self, cmd, action) -> list[str]:
        tcp = self._tcp()
        q = self.robot.data.joint_pos[0, self.arm_ids].cpu().numpy()
        margin = np.minimum(q - self.joint_limits[:, 0], self.joint_limits[:, 1] - q)
        j = int(np.argmin(margin))
        return [
            "================== RMPFLOW SPACEMOUSE TELEOP (joint-space) ==================",
            f" [Device cmd]   : {np.round(cmd, 4) if cmd is not None else 'paused'}",
            f" [TCP]          : {np.round(tcp, 3)}   [target]: {np.round(self.target_pos, 3)}   "
            f"[lead]: {np.linalg.norm(self.target_pos - tcp) * 1000:5.1f} mm",
            f" [Orientation]  : tilt {tilt_deg(self.target_R):4.1f} deg (limit {args_cli.max_tilt_deg:.0f}) | "
            f"target-vs-actual error {self.orient_err:5.1f} deg | mode {args_cli.orientation}",
            f" [Joint limits] : closest = joint {j + 1}, {margin[j]:.2f} rad from its limit",
            f" [Current q]    : {np.round(q, 3)}",
            f" [Action q_cmd] : {np.round(action[0, :7].cpu().numpy(), 3)}   gripper {action[0, 7].item():+.0f}",
            f" [Status]       : {self.status.name:8s} {','.join(self.flags):<12s} (box/lead/tilt/rot-lead = request was limited)",
            "=============================================================================",
        ]


# ----------------------------------------------------------------------------------------------------------------------
# Environment / device / recording plumbing
# ----------------------------------------------------------------------------------------------------------------------
def create_environment_config():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None
    success_term = None
    if args_cli.record:
        output_dir = os.path.dirname(args_cli.dataset_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        if hasattr(env_cfg.terminations, "success"):
            success_term = env_cfg.terminations.success
            env_cfg.terminations.success = None  # evaluated manually so the demo is exported before the reset
        else:
            print("[WARN] No success termination term found in the environment - nothing can be exported!")
        env_cfg.observations.policy.concatenate_terms = False
        env_cfg.recorders = ActionStateRecorderManagerCfg()
        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
        env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    return env_cfg, success_term


def create_teleop_interface(env_cfg, callbacks: dict[str, Callable[[], None]]):
    """Device from the env cfg if it defines one, otherwise a default Se3 device (as in teleop_se3_agent.py)."""
    if hasattr(env_cfg, "teleop_devices") and args_cli.teleop_device in env_cfg.teleop_devices.devices:
        return create_teleop_device(args_cli.teleop_device, env_cfg.teleop_devices.devices, callbacks)
    print(f"[WARN] No teleop device '{args_cli.teleop_device}' in the env config. Creating default.")
    s = args_cli.sensitivity
    name = args_cli.teleop_device.lower()
    if name == "keyboard":
        dev = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.05 * s, rot_sensitivity=0.05 * s))
    elif name == "spacemouse":
        dev = Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=0.05 * s, rot_sensitivity=0.05 * s))
    elif name == "gamepad":
        dev = Se3Gamepad(Se3GamepadCfg(pos_sensitivity=0.1 * s, rot_sensitivity=0.1 * s))
    else:
        raise ValueError(f"Unsupported teleop device: {args_cli.teleop_device} (keyboard, spacemouse, gamepad)")
    for key, callback in callbacks.items():
        try:
            dev.add_callback(key, callback)
        except (ValueError, TypeError) as e:
            print(f"[WARN] Failed to add callback for key {key}: {e}")
    return dev


def process_success_condition(env, success_term, success_step_count: int) -> tuple[int, bool]:
    if success_term is None:
        return success_step_count, False
    if bool(success_term.func(env, **success_term.params)[0]):
        success_step_count += 1
        if success_step_count >= args_cli.num_success_steps:
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], dtype=torch.bool, device=env.device))
            env.recorder_manager.export_episodes([0])
            print("\n[INFO] Goal reached! Demonstration exported.")
            return success_step_count, True
    else:
        success_step_count = 0
    return success_step_count, False


def main():
    env_cfg, success_term = create_environment_config()
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # ---- teleop callbacks -------------------------------------------------------------------------------------
    should_reset = False
    teleoperation_active = True

    def request_reset():
        nonlocal should_reset
        should_reset = True
        print("\nReset triggered - environment will reset on the next step")

    def start_teleoperation():
        nonlocal teleoperation_active
        teleoperation_active = True
        print("\nTeleoperation activated")

    def stop_teleoperation():
        nonlocal teleoperation_active
        teleoperation_active = False
        print("\nTeleoperation deactivated (holding position)")

    callbacks = {"R": request_reset, "START": start_teleoperation, "STOP": stop_teleoperation, "RESET": request_reset}
    teleop = create_teleop_interface(env_cfg, callbacks)
    print(f"Using teleop device: {teleop}")

    # ---- RMPflow controller -----------------------------------------------------------------------------------
    robot = env.scene["robot"]
    origin = robot.data.root_pos_w[0].cpu().numpy().astype(np.float64)
    walls = build_box_walls(origin)
    rmp_cfg = apply_rmp_overrides(load_supported_motion_policy_config("Franka", "RMPflow"), args_cli.rmp_param)
    controller = LulaTeleop(env, robot, walls, rmp_cfg)

    draw = None
    if not args_cli.no_draw_box:
        try:
            from isaacsim.util.debug_draw import _debug_draw

            draw = _debug_draw.acquire_debug_draw_interface()
        except Exception as e:
            print(f"[WARN] debug draw unavailable ({e!r}); the box will not be drawn")
    colours = {Status.OK: (0.0, 1.0, 0.0, 1.0), Status.CLAMPED: (1.0, 1.0, 0.0, 1.0), Status.BLOCKED: (1.0, 0.0, 0.0, 1.0)}
    drawn_status = None

    def reset_episode():
        env.sim.reset()
        if args_cli.record:
            env.recorder_manager.reset()
        env.reset()
        teleop.reset()
        controller.reset()

    reset_episode()
    print("Teleoperation started. Press 'R' (spacemouse right button) to reset the environment.\n")

    success_step_count, step = 0, 0
    while simulation_app.is_running():
        try:
            cmd = None
            if teleoperation_active:
                raw = torch.as_tensor(teleop.advance()).detach().cpu().numpy().astype(np.float64).flatten()
                if raw.shape[0] != 7:
                    raise RuntimeError(f"Expected a 7-dim device command (6 delta pose + gripper), got {raw.shape}")
                cmd = raw
            action = controller.get_action(cmd)

            _, _, terminated, truncated, _ = env.step(action)
            step += 1

            if draw is not None and controller.status != drawn_status:
                draw_walls(draw, origin, colours[controller.status])
                drawn_status = controller.status
            if step % 5 == 0:
                print_dashboard(controller.dashboard(cmd, action))

            if bool(terminated.any() or truncated.any()):  # the env reset itself (e.g. object dropped)
                print("\n[WARN] environment terminated the episode - restarting the planner")
                controller.reset()
                success_step_count = 0
                continue

            if args_cli.record:
                success_step_count, exported_now = process_success_condition(env, success_term, success_step_count)
                if exported_now:
                    total = env.recorder_manager.exported_successful_episode_count
                    print(f"[INFO] Recorded {total}/{args_cli.num_demos} demos")
                    if total >= args_cli.num_demos:
                        break
                    success_step_count = 0
                    reset_episode()
                    continue

            if should_reset:
                should_reset = False
                success_step_count = 0
                reset_episode()
                print("Environment reset complete")
        except Exception as e:
            import traceback

            print(f"[ERROR] during the simulation step: {e}\n{traceback.format_exc()}")
            break

    env.close()
    print("Environment closed")


if __name__ == "__main__":
    main()
    simulation_app.close()