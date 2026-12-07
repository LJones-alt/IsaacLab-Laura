# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard teleoperation with Isaac Lab manipulation environments and APF safety (slowdown version).

There is no "push" any more. The user's joint velocity qd is only ever SLOWED, and only the part that
is heading toward the hazard. Everything is driven by the learned safety value V (an abstract safety
score, not a distance) and its joint-space gradient direction g (unit vector that INCREASES V):

    s(V) = smoothstep((V - H_REC) / (H_OK - H_REC)) ** slow_curve      1 = free ... 0 = critical

    s = 1 (V >= H_OK)  : no modification
    0 < s < 1 (risk)   : harmful motion is slowed following the curve
    s = 0 (V <= H_REC) : critical - only motion that does not lower V is allowed

Three ways of slowing (--slow_mode):

    uniform : scale ALL joints by the same factor when the command heads toward the hazard (keeps the joint-space
              direction, so the end-effector path/orientation is preserved). At s = 0 any motion that lowers V is
              blocked outright, so it can stick at the boundary if you push even slightly into it.
    joint   : scale ONLY the joints whose own contribution g_i * qd_i is negative (hurts V); joints that help or
              are neutral are untouched. At s = 0 the hurting joints are frozen, so dV/dt >= 0 by construction.
    project : just remove the inward component of qd along g, progressively (your original qd_safe, no push).

Self-motion assist (--null_assist): a 7-DOF arm can move its elbow without moving the hand (1-D null space of the hand-pose
jacobian). While the safety value is low, the arm drifts along that null space toward higher V, so the hand pose is held to
first order. A small probe step along the chosen direction must score strictly higher V with the learned model before the
assist is applied.

Safer-pose search (H key, or --reconfig_auto): the hand pose has a 1-D family of alternative IK solutions (different arm angle).
The script traces that curve in both directions, scores every waypoint with the learned model, and drives the arm along it to
a safer configuration. The first step must be safer, V may not dip on the way, and a key press / V drop / timeout cancels.

Joint-limit barrier (applied LAST, it is a hard physical constraint and only ever slows): each joint heading toward a
limit is slowed along a smoothstep from --limit_brake rad away down to 0 at --limit_stop rad away. Motion away from a
limit is never touched. Limits are read from the sim asset and printed at start-up.
"""

"""Launch Isaac Sim Simulator first."""

from enum import Enum
# from PIL import ImageSequence
# from six.moves import urllib_robotparser
import argparse
from collections.abc import Callable
import os
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Keyboard teleoperation for Isaac Lab environments with APF.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument(
    "--teleop_device",
    type=str,
    default="keyboard",
    help="Device for interacting with environment. Examples: keyboard, spacemouse, gamepad, handtracking, manusvive",
)
parser.add_argument("--task", type=str, default="Dev-IK-Rel-v0", help="Name of the task.")
parser.add_argument("--real_robot", type=bool, default=False, help="Use real robot.")
parser.add_argument("--retrain", type=bool, default=False, help="Retrain APF on new sim")
parser.add_argument("--sensitivity", type=float, default=1.0, help="Sensitivity factor.")
parser.add_argument(
    "--enable_pinocchio",
    action="store_true",
    default=False,
    help="Enable Pinocchio.",
)
parser.add_argument(
    "--apf_model",
    type=str,
    default="docs/apf/safety_wall_model.pth",
    help="Path to the pre-trained APF model.",
)
parser.add_argument(
    "--slow_mode",
    type=str,
    default="uniform",
    choices=["project", "uniform", "joint"],
    help="How to slow the command near the hazard: uniform (scale all joints), joint (only joints that hurt), "
         "project (remove inward component only).",
)
parser.add_argument(
    "--slow_curve",
    type=float,
    default=1.0,
    help="Power on the smoothstep slowdown curve. >1 slows earlier and harder across the risk band, "
         "<1 slows later and only close to the critical point.",
)
parser.add_argument(
    "--gate_width",
    type=float,
    default=0.25,
    help="Softness of the 'is this motion harmful?' test. uniform: cosine cone around tangent motion; "
         "joint: fraction of the largest per-joint contribution. Smaller = more abrupt gate. The gate always becomes "
         "strict at the critical point.",
)
parser.add_argument(
    "--limit_brake",
    type=float,
    default=0.25,
    help="Distance (rad) from a joint limit at which a joint heading toward it starts to slow down.",
)
parser.add_argument(
    "--limit_stop",
    type=float,
    default=0.05,
    help="Distance (rad) from a joint limit at which motion toward it is fully stopped.",
)
parser.add_argument(
    "--limit_mode",
    type=str,
    default="joint",
    choices=["joint", "uniform"],
    help="joint: slow only the joint nearing its limit; uniform: scale ALL joints by the most-limited joint's factor "
         "(keeps the commanded direction, but the whole motion slows/stops).",
)
parser.add_argument(
    "--null_assist",
    type=float,
    default=0.0,
    help="Max speed (rad/s) of the self-motion (null-space) move that raises the safety value while holding the hand pose. "
         "Scaled by (1 - s) so it is off when free and full at the critical point. 0 disables.",
)
parser.add_argument(
    "--null_relax",
    type=float,
    default=0.0,
    help="0 = strictly hold the hand pose (to first order). 0..1 lets the assist trade some hand pose for safety "
         "when the free motion alone cannot raise V.",
)
parser.add_argument(
    "--no_limit_stop",
    action="store_true",
    default=False,
    help="Disable the joint-limit barrier (for A/B comparison).",
)
parser.add_argument(
    "--arm_stiffness",
    type=float,
    default=0.0,
    help="Override the arm joints' PD stiffness (kp) in the robot cfg before the env is created. 0 = keep the env's value. "
         "(FRANKA_PANDA_HIGH_PD_CFG uses 400 on all seven arm joints.)",
)
parser.add_argument(
    "--arm_damping",
    type=float,
    default=0.0,
    help="Override the arm joints' PD damping (kd). 0 = keep the env's value. (FRANKA_PANDA_HIGH_PD_CFG uses 80.)",
)
parser.add_argument(
    "--vel_ff",
    type=float,
    default=1.0,
    help="Scale on the joint-velocity target sent with the position target. 1 = full feed-forward (current), "
         "0 = position-only targets like the env's IK action (damping then resists motion).",
)
parser.add_argument(
    "--qdot_scale",
    type=float,
    default=1.0,
    help="Scale on the joint-speed clamps (QDOT_MAX). The clamps shorten the position-target lead, which feels soft.",
)
parser.add_argument(
    "--env_ik_term",
    type=str,
    default="",
    help="Name of the env's IK action term (e.g. arm_action). If set, IK targets come from that term, i.e. identical maths "
         "to env.step (incl. TCP offset in the jacobian) without stepping the env. A wrong name prints the available terms.",
)
parser.add_argument(
    "--reconfig_auto",
    action="store_true",
    default=False,
    help="Automatically start a safer-pose search when stuck in the critical region (otherwise press H).",
)
parser.add_argument("--reconfig_step", type=float, default=0.05, help="Joint-space spacing (rad) of waypoints along the self-motion curve.")
parser.add_argument("--reconfig_max_pts", type=int, default=70, help="Max waypoints traced in each direction.")
parser.add_argument("--reconfig_min_gain", type=float, default=0.001, help="Required rise in safety value (V-units) to accept a plan.")
parser.add_argument("--reconfig_dip", type=float, default=0.0005, help="V may not fall below V0 - dip (V-units) along the plan; also aborts a running plan.")
parser.add_argument("--reconfig_speed", type=float, default=0.4, help="Max joint speed (rad/s) while following the plan.")
parser.add_argument("--reconfig_tol", type=float, default=0.03, help="Waypoint reached when every joint is within this many rad.")
parser.add_argument("--reconfig_timeout", type=float, default=10.0, help="Abort a plan after this many seconds.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401
if "handtracking" in args_cli.teleop_device.lower():
    app_launcher_args["xr"] = True

# launch omniverse app
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import torch
import omni.log
from isaacsim.util.debug_draw import _debug_draw

from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.devices.teleop_device_factory import create_teleop_device
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.safety.apf import APF , Hazard

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab_tasks.utils import parse_env_cfg
if args_cli.real_robot:
    from isaaclab.sim2real.bridgeclient import BridgeClient
import time
from isaaclab.utils.forwards_kinematics import ForwardsDynamics
from isaaclab.safety.safety_barrier import JP_APF
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
import isaaclab.sim as sim_utils

class Status(Enum):
    OK = 0,
    RISK = 1,
    RECOVERY = 2


def smoothstep(x: float) -> float:
    return x * x * (3.0 - 2.0 * x)


def slowdown_profile(V: float, h_ok: float, h_crit: float, curve_pow: float) -> float:
    """1.0 while V >= h_ok (free) -> 0.0 at V <= h_crit (critical), smooth in between."""
    x = min(max((V - h_crit) / (h_ok - h_crit), 0.0), 1.0)
    return smoothstep(x) ** curve_pow


def apply_safety_slowdown(qd, g, V, h_ok, h_crit, mode, curve_pow, gate, eps=1e-9):
    """Slow the user's joint velocity qd (7,) according to the safety value V.

    g is the UNIT joint-space direction that increases V. Only motion that lowers V is touched; motion that
    raises V or leaves it unchanged is passed through. Returns (command, s) with s the slowdown factor.
    """
    s = slowdown_profile(V, h_ok, h_crit, curve_pow)
    if s >= 1.0:
        return qd.clone(), s

    if mode == "project":
        inward = torch.clamp(torch.dot(g, qd), max=0.0)                  # <= 0 : part of qd that lowers V
        command = qd - (1.0 - s) * inward * g

    elif mode == "uniform":
        qn = qd.norm()
        if qn < eps:
            return qd.clone(), s
        cos = torch.dot(g, qd) / qn                                      # -1 straight at hazard, 0 tangent, +1 away
        # cone of "tolerated" near-tangent motion narrows with s: strict at s = 0 (any inward motion is blocked)
        w = torch.clamp(-cos / (gate * s + eps), min=0.0, max=1.0)       # 0 = harmless, 1 = harmful
        command = qd * (1.0 - (1.0 - s) * w)                             # same factor on every joint -> direction kept

    elif mode == "joint":
        c = g * qd                                                       # each joint's contribution to dV/dt
        cmax = c.abs().max()
        if cmax < eps:
            return qd.clone(), s
        # gate narrows with s, so at s = 0 ANY joint that lowers V is fully slowed (frozen)
        w = torch.clamp(-c / (gate * s * cmax + eps), min=0.0, max=1.0)  # 1 = this joint hurts V
        command = qd * (1.0 - (1.0 - s) * w)

    else:
        raise ValueError(f"unknown slow mode {mode}")

    return command, s


def apply_joint_limit_stop(qd, q, q_lo, q_hi, brake, stop, mode, eps=1e-6):
    """Slow joints that are heading toward a joint limit (hard constraint: apply last; only ever slows).

    Per joint, d = distance to the limit it is moving toward; factor = smoothstep((d - stop) / (brake - stop)):
    1 beyond `brake`, 0 within `stop`. Motion away from a limit, and idle joints, are untouched.
    Returns (command, per_joint_scale).
    """
    d = torch.where(qd > 0.0, q_hi - q, q - q_lo)
    x = torch.clamp((d - stop) / (brake - stop), min=0.0, max=1.0)
    s_vec = torch.where(torch.abs(qd) > eps, smoothstep(x), torch.ones_like(qd))
    if mode == "uniform":
        s_vec = s_vec.min() * torch.ones_like(qd)
    return qd * s_vec, s_vec


def null_space_direction(J, g, relax, rank_tol=1e-3):
    """Unit joint direction that raises V while (to first order) holding the hand pose, and how effective it is.

    A 7-DOF arm has a 1-D self-motion (elbow swivel) that leaves the 6-D hand pose unchanged. N projects onto it
    (N = I - V_r V_r^T from the SVD of the hand jacobian J). D = N + relax * (I - N) lets the assist trade some hand
    pose for safety (relax = 0 holds the pose). Returns (n, eta): n = D g / |D g| and eta = |D g| in [0, 1] for a unit g,
    i.e. how much of the safe direction the free motion can use. g^T D g >= 0, so the first-order change in V is >= 0.
    """
    _, S, Vh = torch.linalg.svd(J)
    r = int((S > rank_tol).sum())
    I7 = torch.eye(7, device=J.device, dtype=J.dtype)
    N = I7 - Vh[:r].T @ Vh[:r]
    D = N + relax * (I7 - N)
    Dg = D @ g
    eta = float(Dg.norm())
    if eta < 1e-6:
        return torch.zeros_like(g), 0.0
    return Dg / eta, eta


# ---------------------------------------------------------------------------------------------------------------
# Safer-pose search (numpy): trace the arm's self-motion curve = every joint configuration with the SAME hand pose.
# Panda kinematics (modified DH, base frame). Only the hand pose of the CURRENT configuration is used as the target,
# so the flange/TCP offset and the sim's frame conventions cancel out.
# ---------------------------------------------------------------------------------------------------------------
_PANDA_DH = [(0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
             (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2)]


def _dh(a, d, al, th):
    ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
    return np.array([[ct, -st, 0.0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0.0, 0.0, 0.0, 1.0]])


def panda_frames(q):
    T = np.eye(4)
    Ts = []
    for (a, d, al), th in zip(_PANDA_DH, q):
        T = T @ _dh(a, d, al, th)
        Ts.append(T)
    return Ts, T @ _dh(0.0, 0.107, 0.0, 0.0)


def panda_fk(q):
    return panda_frames(q)[1]


def panda_jac(q):
    """Geometric jacobian (6, 7) of the flange in the base frame (linear rows first)."""
    Ts, Te = panda_frames(q)
    pe = Te[:3, 3]
    J = np.zeros((6, 7))
    for i, T in enumerate(Ts):
        z, p = T[:3, 2], T[:3, 3]
        J[:3, i] = np.cross(z, pe - p)
        J[3:, i] = z
    return J


def _rotvec(R):
    return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def trace_self_motion(q0, lo, hi, step=0.05, max_pts=70, margin=0.07, pos_tol=5e-4, rot_tol=2e-3):
    """Waypoints (two arrays of shape (K, 7), both starting at q0) of the 1-D family of configurations that keep the
    hand pose of q0. Each step follows the null direction of the jacobian, then a few damped Newton steps pull the pose
    error back to ~0. Stops at joint limits (with margin), at a near-singularity, or if the pose cannot be held."""
    q0 = np.asarray(q0, dtype=float)
    T_goal = panda_fk(q0)

    def err6(q):
        T = panda_fk(q)
        return np.concatenate([T_goal[:3, 3] - T[:3, 3], _rotvec(T_goal[:3, :3] @ T[:3, :3].T)])

    branches = []
    for sign in (1.0, -1.0):
        pts, q, n_prev = [q0.copy()], q0.copy(), None
        for _ in range(max_pts):
            _, S, Vh = np.linalg.svd(panda_jac(q))
            if S[-1] < 0.02:                                  # near a singularity: null direction ill-defined
                break
            n = Vh[-1] * sign if n_prev is None else Vh[-1]
            if n_prev is not None and n @ n_prev < 0:
                n = -n                                        # keep a consistent direction along the curve
            n_prev = n
            q_new = q + step * n
            for _ in range(4):                                # back onto the pose manifold
                e = err6(q_new)
                if np.linalg.norm(e[:3]) < pos_tol and np.linalg.norm(e[3:]) < rot_tol:
                    break
                Jn = panda_jac(q_new)
                q_new = q_new + Jn.T @ np.linalg.solve(Jn @ Jn.T + 1e-4 * np.eye(6), e)
            e = err6(q_new)
            if np.linalg.norm(e[:3]) > 2e-3 or np.linalg.norm(e[3:]) > 1e-2:
                break                                         # lost the manifold
            if np.any(q_new < lo + margin) or np.any(q_new > hi - margin):
                break                                         # keep clear of the joint limits
            pts.append(q_new.copy())
            q = q_new
        branches.append(np.array(pts))
    return branches


def choose_target(Vs, V0, h_ok, min_gain, dip_tol):
    """How far to travel along one branch (Vs[0] is the start value). The FIRST step must be safer, V may never dip
    below V0 - dip_tol on the way, and we stop at the first waypoint back in the free zone. Returns (index, V) or None."""
    if len(Vs) < 2 or not Vs[1] > V0:
        return None
    best_i, best_v = None, V0 + min_gain
    for i in range(1, len(Vs)):
        if Vs[i] < V0 - dip_tol:
            break
        if Vs[i] > best_v:
            best_i, best_v = i, Vs[i]
        if Vs[i] >= h_ok:
            break
    return None if best_i is None else (best_i, best_v)


def pick_jacobian_index(robot, hand_body_idx, min_axis=0.5):
    """Jacobian row of a body rigidly attached AFTER joint 7 (hand / link7 / finger). A body before joint 7 has a zero
    joint-7 column, which makes a pure joint-7 spin look like a null-space motion (the 'spinning hand' symptom)."""
    jacs = robot.root_physx_view.get_jacobians()[0]              # (bodies, 6, dofs)
    candidates = (hand_body_idx - 1, hand_body_idx) if robot.is_fixed_base else (hand_body_idx, hand_body_idx - 1)
    for idx in candidates:
        if 0 <= idx < jacs.shape[0] and float(jacs[idx, 3:6, 6].norm()) > min_axis:
            return idx
    raise RuntimeError("no jacobian row with a non-zero joint-7 column found for the hand; check the body/jacobian indexing")


def draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=(1.0, 1.0, 0.0, 1.0)):
    """Draws a wireframe box representing the APF boundaries."""
    corners = [
        [x_min, y_min, z_min], [x_max, y_min, z_min],
        [x_max, y_max, z_min], [x_min, y_max, z_min],
        [x_min, y_min, z_max], [x_max, y_min, z_max],
        [x_max, y_max, z_max], [x_min, y_max, z_max]
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    point_list_1 = []
    point_list_2 = []
    for start, end in edges:
        point_list_1.append(corners[start])
        point_list_2.append(corners[end])
        
    colors = [colour] * len(point_list_1)
    sizes = [2.0] * len(point_list_1)
    draw_interface.draw_lines(point_list_1, point_list_2, colors, sizes)


def get_desired_vel(env, actions, robot, ik_controller):
    current_q = robot.data.joint_pos[:, 0:7]
    hand_body_idx = robot.find_bodies("panda_hand")[0]
    ee_frame = env.scene["ee_frame"]
    ee_pos = ee_frame.data.target_pos_w[:, 0, :] - env.scene.env_origins
    ee_quat = ee_frame.data.target_quat_w[:, 0, :]
    
    ee_body_idx = ee_frame.body_physx_index if hasattr(ee_frame, "body_physx_index") else 7
    jacobian = robot.root_physx_view.get_jacobians()[:, hand_body_idx, :, 0:7]
    delta_pose = actions[:, 0:6]
    ik_controller.set_command(delta_pose, ee_pos=ee_pos, ee_quat=ee_quat)
    q_target = ik_controller.compute(
        ee_pos=ee_pos,
        ee_quat=ee_quat,
        jacobian=jacobian,
        joint_pos=current_q,
    )

    dt = env.physics_dt
    commanded_joint_vel = (q_target - current_q) / dt
    commanded_joint_vel = torch.where(
        torch.abs(commanded_joint_vel) < 1e-5,
        torch.tensor(0.0, device=commanded_joint_vel.device, dtype=commanded_joint_vel.dtype),
        commanded_joint_vel
    )
    QDOT_MAX = torch.tensor([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610], device=env.device) * 0.25
    q_dot_des = torch.clamp(commanded_joint_vel, -QDOT_MAX, QDOT_MAX)
    
    return q_dot_des, q_target


def get_desired_vel_env_term(env, term, actions, robot, joint_ids):
    """IK targets from the env's own action term (same maths as env.step, incl. the TCP offset in the jacobian),
    without stepping the env. apply_actions() writes the joint position target into the robot buffer; we read it back and
    overwrite it later with the safety-filtered target."""
    term.process_actions(actions[:, : term.action_dim])
    term.apply_actions()
    q_target = robot.data.joint_pos_target[:, joint_ids].clone()
    current_q = robot.data.joint_pos[:, joint_ids]
    commanded_joint_vel = (q_target - current_q) / env.physics_dt
    commanded_joint_vel = torch.where(torch.abs(commanded_joint_vel) < 1e-5, torch.zeros_like(commanded_joint_vel), commanded_joint_vel)
    QDOT_MAX = torch.tensor([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610], device=env.device) * args_cli.qdot_scale
    return torch.clamp(commanded_joint_vel, -QDOT_MAX, QDOT_MAX), q_target


def print_live_dashboard(data, first_run=[True]):
    """Overwrites a fixed multi-line block in the terminal using ANSI escape codes."""
    lines = [
        "==================== ROBOT TELEOP & SAFETY DASHBOARD ====================",
        f" [Teleop Actions]   : {data['action'].detach().cpu().numpy().round(4)}",
        f" [Desired q]        : {data['q_des'].detach().cpu().numpy().round(4)}",
        f" [Robot Joint Pos]  : {data['joint_pos'].detach().cpu().numpy().round(4)}",
        f" [Safety Status]    : {data['status'].name} (Val: {data['safety_val']:.4f})",
        f" [Slowdown s]       : {data['slow_s']:.3f}  (mode={data['mode']}, 1=free 0=critical)",
        f" [Per-joint scale]  : {data['scale_vec'].detach().cpu().numpy().round(2)}",
        f" [Null-space assist]: {data['null_status']}  eta={data['null_eta']:.2f}  dir={data['null_dir'].detach().cpu().numpy().round(2)}",
        f" [Safer-pose search]: {data['reconfig_status']}",
        f" [Limit scale]      : {data['limit_scale'].detach().cpu().numpy().round(2)}",
        f" [Limit margin rad] : {data['limit_margin'].detach().cpu().numpy().round(3)}",
        f" [Desired q_dot]    : {data['q_dot'].detach().cpu().numpy().round(4)}",
        f" [Command Modifier] : {data['command_mod'].detach().cpu().numpy().round(4)}",
        f" [Final Command]    : {data['command'].detach().cpu().numpy().round(4)}",
        "========================================================================="
    ]
    output = "\n".join(lines)
    num_lines = len(lines)
    
    if not first_run[0]:
        sys.stdout.write(f"\033[{num_lines}A\033[J")
    else:
        first_run[0] = False
        
    sys.stdout.write(output + "\n")
    sys.stdout.flush()


def main() -> None:
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None
    if "Lift" in args_cli.task or "Cube" in args_cli.task:
        if hasattr(env_cfg.commands, "object_pose"):
            env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)

    if args_cli.arm_stiffness > 0.0 or args_cli.arm_damping > 0.0:
        for name, act in env_cfg.scene.robot.actuators.items():
            if any("panda_joint" in e for e in act.joint_names_expr):
                if args_cli.arm_stiffness > 0.0:
                    act.stiffness = args_cli.arm_stiffness
                if args_cli.arm_damping > 0.0:
                    act.damping = args_cli.arm_damping
                print(f"[INFO] actuator group '{name}': stiffness={act.stiffness} damping={act.damping}")

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    carb_settings = {"rtx.reflections.enabled": True}
    renderCfg = sim_utils.RenderCfg(
        rendering_mode="balanced",
        carb_settings=carb_settings
    )
    
    #env.sim.SimulationCfg(renderer=renderCfg)

    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose", 
        use_relative_mode=True, 
        ik_method="dls"
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=env.num_envs, device=env.device)
    print(f"[INFO] Made Controller ")

    hazards = [Hazard(x=0, y=0, z=0, r=0, name='obstacle1')]

    x_min=-0.2
    x_max=0.40
    y_min=-0.73
    y_max=0.73 
    z_min=-0.1 
    z_max=0.9

    apf_name = "no_obs_top_down"
    retrain = args_cli.retrain
    apf = APF(hazards, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, z_min=z_min, z_max=z_max, plot_graph=True, name=apf_name, retrain=retrain)
    test_obst = [0.0, 0.0, 0.0, 0.0]
    joint_apf = JP_APF(device=torch.device("cuda:0"), obst=test_obst)
    joint_apf.model.eval()    
    
    robot_state = Status.OK

    draw_interface = _debug_draw.acquire_debug_draw_interface()
    draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max)

    should_reset_recording_instance = False
    teleoperation_active = True
    reconfig_requested = False

    def reset_recording_instance() -> None:
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True
        print("\nReset triggered")

    def start_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = True
        print("\nTeleoperation activated")

    def stop_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = False
        print("\nTeleoperation deactivated")

    def request_reconfig() -> None:
        nonlocal reconfig_requested
        reconfig_requested = True
        print("\nSafer-pose search requested")

    teleoperation_callbacks: dict[str, Callable[[], None]] = {
        "H": request_reconfig,
        "R": reset_recording_instance,
        "START": start_teleoperation,
        "STOP": stop_teleoperation,
        "RESET": reset_recording_instance,
    }

    sensitivity = args_cli.sensitivity
    if args_cli.teleop_device.lower() == "keyboard":
        teleop_interface = Se3Keyboard(
            Se3KeyboardCfg(pos_sensitivity=0.005 * sensitivity, rot_sensitivity=0.05 * sensitivity)
        )
    elif args_cli.teleop_device.lower() == "spacemouse":
        teleop_interface = Se3SpaceMouse(
            Se3SpaceMouseCfg(pos_sensitivity=0.05 * sensitivity, rot_sensitivity=0.05 * sensitivity)
        )
    elif args_cli.teleop_device.lower() == "gamepad":
        teleop_interface = Se3Gamepad(
            Se3GamepadCfg(pos_sensitivity=0.1 * sensitivity, rot_sensitivity=0.1 * sensitivity)
        )
    else:
        omni.log.error(f"Unsupported teleop device: {args_cli.teleop_device}")
        env.close()
        simulation_app.close()
        return

    for key, callback in teleoperation_callbacks.items():
        try:
            teleop_interface.add_callback(key, callback)
        except Exception as e:
            omni.log.warn(f"Failed to add callback for key {key}: {e}")

    print(f"Using teleop device: {teleop_interface}")

    env.reset()
    teleop_interface.reset()

    print("Teleoperation started. Press 'R' to reset the environment.\n")
    if args_cli.real_robot:
        bridge = BridgeClient()
    prev_gripper_action = None
    safety_val = 0.1
    held_q_target = None
    robot = env.unwrapped.scene["robot"]

    # ---------- tunables (safety-value units, NOT metres) ----------
    H_OK       = 0.01     # safety_val at/above this -> no slowdown
    H_REC      = 0.0001   # safety_val at/below this -> critical: only motion that does not lower safety_val
    H_EXIT_REC = 0.01     # status colouring only: must climb above this to leave RECOVERY
    QDOT_MAX   = torch.tensor([1.175, 1.175, 1.175, 1.175, 1.610, 1.610, 1.610], device=env.device) * args_cli.qdot_scale
    last_safe_q = robot.data.joint_pos[0, 0:7].clone()
    dt = env.physics_dt
    joint_ids, _ = robot.find_joints(["panda_joint.*"])
    gripper_joint_ids, _ = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"])

    # joint limits straight from the sim asset (check these against the hardware spec once)
    if args_cli.limit_brake <= args_cli.limit_stop:
        raise ValueError("--limit_brake must be larger than --limit_stop")
    limits = robot.data.joint_pos_limits[0, joint_ids, :]
    q_lo, q_hi = limits[:, 0].clone(), limits[:, 1].clone()
    print(f"[INFO] joint limits lo: {q_lo.cpu().numpy().round(4)}")
    print(f"[INFO] joint limits hi: {q_hi.cpu().numpy().round(4)}")
    hand_body_idx = robot.find_bodies("panda_hand")[0][0]
    jac_idx = pick_jacobian_index(robot, hand_body_idx)
    print(f"[INFO] jacobian row {jac_idx} used for the hand (panda_hand body index {hand_body_idx}, fixed_base={robot.is_fixed_base})")
    try:
        print(f"[INFO] arm stiffness: {robot.data.joint_stiffness[0, joint_ids].cpu().numpy().round(1)}")
        print(f"[INFO] arm damping  : {robot.data.joint_damping[0, joint_ids].cpu().numpy().round(1)}")
    except Exception as e:
        print(f"[WARN] could not read actuator gains: {e}")

    arm_term = None
    if args_cli.env_ik_term:
        try:
            arm_term = env.action_manager.get_term(args_cli.env_ik_term)
            print(f"[INFO] IK targets come from env action term '{args_cli.env_ik_term}'")
        except Exception as e:
            print(f"[WARN] env action term '{args_cli.env_ik_term}' not usable ({e}); available: {env.action_manager.active_terms}")

    plan = None
    reconfig_status = "idle (press H)"
    stuck_steps = 0
    last_reconfig_t = -1e9

    def search_safer_pose(q_now_t):
        """Trace the self-motion curve both ways, score every waypoint with the learned model, and return a plan."""
        q0 = q_now_t.detach().cpu().numpy().astype(np.float64)
        lo = q_lo.detach().cpu().numpy().astype(np.float64)
        hi = q_hi.detach().cpu().numpy().astype(np.float64)
        branches = trace_self_motion(q0, lo, hi, step=args_cli.reconfig_step, max_pts=args_cli.reconfig_max_pts,
                                     margin=args_cli.limit_stop + 0.02)
        zero_qd = torch.zeros((1, 7), device=env.device)

        def V_of(q_np):
            qt = torch.as_tensor(q_np, dtype=torch.float32, device=env.device)
            return joint_apf.get_joint_vals(qt, zero_qd, 0.009)[0].detach().reshape(-1)[0].item()

        V0 = V_of(q0)
        best = None
        n_cand = 0
        for pts in branches:
            if len(pts) < 2:
                continue
            n_cand += len(pts) - 1
            Vs = [V0] + [V_of(pt) for pt in pts[1:]]
            pick = choose_target(Vs, V0, H_OK, args_cli.reconfig_min_gain, args_cli.reconfig_dip)
            if pick is not None and (best is None or pick[1] > best[1]):
                best = (pts[: pick[0] + 1], pick[1])
        if best is None:
            return None, f"no safer pose on the self-motion curve ({n_cand} candidates, V0={V0:+.4f})"
        pts, Vt = best
        wps = torch.as_tensor(pts[1:], dtype=torch.float32, device=env.device)
        return {"wps": wps, "j": 0, "V0": V0, "t0": time.time()}, f"plan: {wps.shape[0]} waypoints, V {V0:+.4f} -> {Vt:+.4f}"

    while simulation_app.is_running():
        try:
            with torch.enable_grad():
                action = teleop_interface.advance()
                actions = action.repeat(env.num_envs, 1).to(env.device)
                teleop_active_input = torch.any(torch.abs(actions[:, 0:6]) > 1e-4)
                
                if teleop_active_input:
                    if arm_term is not None:
                        q_dot_des, _ = get_desired_vel_env_term(env, arm_term, actions, robot, joint_ids)
                    else:
                        q_dot_des, _ = get_desired_vel(env, actions, robot, ik_controller)
                else:
                    q_dot_des = torch.zeros((env.num_envs, 7), device=env.device)
                    if held_q_target is None:
                        held_q_target = robot.data.joint_pos[:, 0:7].clone() 
                    q_des = held_q_target

                joint_pos = robot.data.joint_pos[0, 0:7]
                joint_vels = robot.data.joint_vel[0, 0:7]
                
                safety_val_t0, joint_vels_t0 = joint_apf.get_joint_vals(joint_pos, q_dot_des, 0.009)
                safety_val = safety_val_t0[0].cpu().squeeze().tolist()
                
                # ---------- status (colour / dashboard only; control uses the continuous profile) ----------
                if robot_state == Status.RECOVERY and safety_val < H_EXIT_REC:
                    pass                                   # stay in recovery until clearly out
                elif safety_val >= H_OK:
                    robot_state = Status.OK
                elif safety_val >= H_REC:
                    robot_state = Status.RISK
                else:
                    robot_state = Status.RECOVERY
                
                wall_color = {Status.OK: (0.,1.,0.,1.), Status.RISK: (1.,1.,0.,1.), Status.RECOVERY: (1.,0.,0.,1.)}[robot_state]
                draw_interface.clear_lines()
                draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=wall_color)
                obs_dict = env.observation_manager.compute_group("policy")
                
                if args_cli.real_robot:
                    if bridge is not None:
                        bridge.publish_joints(obs_dict['abs_joint_pos'][0])
                    if actions[0, -1] > 0:
                        gripper_action = 1
                        if gripper_action != prev_gripper_action:
                            bridge.open_gripper()
                    else:
                        gripper_action = -1
                        if gripper_action != prev_gripper_action:
                            bridge.close_gripper()   
                    prev_gripper_action = gripper_action

                # ---------- direction (unit, joint space) that INCREASES the safety value ----------
                q_now = robot.data.joint_pos[0, 0:7]
                qd = q_dot_des[0]
                grad = joint_vels_t0[0].squeeze(0)    # (1,7) -> (7,)
                grad_norm = grad.norm()
                if grad_norm > 1e-6:
                    g = grad / grad_norm
                else:
                    # gradient vanished: fall back to heading toward the last known-safe config
                    d = last_safe_q - q_now
                    g = d / d.norm() if d.norm() > 1e-6 else torch.zeros_like(d)
                if robot_state == Status.OK:
                    last_safe_q = q_now.clone()

                # ---------- slow only what is heading toward the hazard ----------
                command, slow_s = apply_safety_slowdown(
                    qd, g, safety_val, H_OK, H_REC,
                    args_cli.slow_mode, args_cli.slow_curve, args_cli.gate_width,
                )

                # ---------- self-motion assist: use the arm's redundancy to reach a safer configuration ----------
                # Moves only in the null space of the hand-pose jacobian (elbow swivel), so the hand pose is held to
                # first order. Weighted by (1 - s); a probe step must be strictly safer before we commit to it.
                null_status, null_eta, null_dir = "off", 0.0, torch.zeros(7, device=env.device)
                if args_cli.null_assist > 0.0 and slow_s < 1.0:
                    J_full = robot.root_physx_view.get_jacobians()[0, jac_idx, :, 0:7]       # (6, 7)
                    n_dir, null_eta = null_space_direction(J_full, g, args_cli.null_relax)
                    null_dir = n_dir
                    if null_eta < 1e-3:
                        null_status = "no-gain"            # safe direction is orthogonal to the free motion
                    else:
                        null_status = "blocked"            # no probe step was both inside the limits and safer
                        for step in (0.04, 0.02, 0.01):
                            q_probe = q_now + step * n_dir
                            inside = torch.all(q_probe > q_lo + args_cli.limit_stop) and torch.all(q_probe < q_hi - args_cli.limit_stop)
                            if not inside:
                                continue
                            V_probe = joint_apf.get_joint_vals(q_probe, q_dot_des, 0.009)[0].detach().reshape(-1)[0].item()
                            if V_probe > safety_val + 1e-6:
                                command = command + (args_cli.null_assist * (1.0 - slow_s) * null_eta) * n_dir
                                null_status = f"ok dV={V_probe - safety_val:+.1e}"
                                break

                # ---------- safer-pose reconfiguration: follow the self-motion curve to a better IK solution ----------
                # Same hand pose, different arm angle. Start with the H key (or --reconfig_auto when stuck). The first
                # step must be safer, V may not dip on the way, and any key press / V drop / timeout cancels the plan.
                stuck_steps = stuck_steps + 1 if (slow_s < 0.02 and not bool(teleop_active_input)) else 0
                if (args_cli.reconfig_auto and plan is None and stuck_steps * dt > 0.5
                        and time.time() - last_reconfig_t > 4.0):
                    reconfig_requested = True
                if reconfig_requested:
                    print(f"[RECONFIG]")
                    reconfig_requested = False
                    last_reconfig_t = time.time()
                    if plan is not None:
                        plan, reconfig_status = None, "cancelled"
                    else:
                        plan, reconfig_status = search_safer_pose(q_now)
                if plan is not None:
                    if bool(teleop_active_input):
                        plan, reconfig_status = None, "cancelled (user input)"
                    elif safety_val < plan["V0"] - args_cli.reconfig_dip:
                        plan, reconfig_status = None, f"aborted: V fell to {safety_val:+.4f}"
                    elif time.time() - plan["t0"] > args_cli.reconfig_timeout:
                        plan, reconfig_status = None, "aborted: timeout"
                    else:
                        wps = plan["wps"]
                        d = wps[plan["j"]] - q_now
                        dmax = float(d.abs().max())
                        if dmax < args_cli.reconfig_tol:
                            if plan["j"] >= wps.shape[0] - 1:
                                plan, reconfig_status = None, f"done, V={safety_val:+.4f}"
                            else:
                                plan["j"] += 1
                                d = wps[plan["j"]] - q_now
                                dmax = float(d.abs().max())
                        if plan is not None:
                            command = d * min(3.0, args_cli.reconfig_speed / (dmax + 1e-9))
                            reconfig_status = f"moving {plan['j'] + 1}/{wps.shape[0]}  V={safety_val:+.4f}"

                # ---------- joint-limit stop: hard constraint, applied last, only ever slows ----------
                if args_cli.no_limit_stop:
                    limit_scale = torch.ones_like(qd)
                else:
                    command, limit_scale = apply_joint_limit_stop(
                        command, q_now, q_lo, q_hi, args_cli.limit_brake, args_cli.limit_stop, args_cli.limit_mode,
                    )
                limit_margin = torch.minimum(q_hi - q_now, q_now - q_lo)

                command = torch.clamp(command, -QDOT_MAX, QDOT_MAX)
                command_modifier = command - qd

                nz = qd.abs() > 1e-6
                scale_vec = torch.where(nz, command / torch.where(nz, qd, torch.ones_like(qd)), torch.ones_like(qd))

                # ---------- position target consistent with the command ----------
                moving = command.norm() > 1e-4
                modified = (command - qd).abs().max() > 1e-6
                if moving or modified or robot_state != Status.OK or held_q_target is None:
                    held_q_target = (q_now + command * dt).unsqueeze(0)   # re-anchor to where we are
                held_q_target = torch.maximum(torch.minimum(held_q_target, q_hi), q_lo)   # never target past a limit
                q_des = held_q_target.expand(env.num_envs, -1)
                dashboard_data = {
                    "action": actions[0],
                    "q_des": q_des[0],
                    "q_dot": q_dot_des[0],
                    "joint_pos": joint_pos,
                    "status": robot_state,
                    "safety_val": safety_val,
                    "slow_s": slow_s,
                    "mode": args_cli.slow_mode,
                    "scale_vec": scale_vec,
                    "limit_scale": limit_scale,
                    "null_status": null_status,
                    "null_eta": null_eta,
                    "null_dir": null_dir,
                    "reconfig_status": reconfig_status,
                    "limit_margin": limit_margin,
                    "command": command,
                    "command_mod" : command_modifier
                }


                ## gripper 
                gripper_teleop_val = actions[:, -1]
                gripper_target_pos = torch.where(
                    gripper_teleop_val > 0.0,
                    torch.tensor(0.04, device=env.device),
                    torch.tensor(0.0, device=env.device)
                ).repeat(env.num_envs, 1)
                gripper_targets = gripper_target_pos.repeat(1, 2)
                robot.set_joint_position_target(gripper_targets, joint_ids=gripper_joint_ids)
                robot.set_joint_position_target(q_des, joint_ids=joint_ids)
                robot.set_joint_velocity_target(args_cli.vel_ff * command.unsqueeze(0).expand(env.num_envs, -1), joint_ids=joint_ids)
                robot.write_data_to_sim()
                
                env.sim.step(render=True)
                env.scene.update(dt=env.physics_dt)
                print_live_dashboard(dashboard_data)

                if args_cli.real_robot:
                    time.sleep(0.02)

                if should_reset_recording_instance:
                    env.reset()
                    held_q_target = None
                    last_safe_q = robot.data.joint_pos[0, 0:7].clone()
                    plan, reconfig_status = None, "idle (press H)"
                    should_reset_recording_instance = False
        except Exception as e:
            import traceback
            omni.log.error(f"Error during simulation step: {e}\n{traceback.format_exc()}")
            break

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()