# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Keyboard teleoperation for Isaac Lab manipulation envs with a whole-body OSCBF safety filter.

Pipeline each env step:
    device delta-pose  ->  nominal joint velocity (DLS IK)  ->  WholeBodyCBF.filter  ->  safe joint velocity
                       ->  action for the env

--control_mode joint_pos  (default) swaps the env's arm action term for absolute joint-position targets
                          (q + q_dot_safe * dt).  The CBF output is applied exactly, including the
                          null-space motion that keeps the elbow inside the box.  Use this for safety.
--control_mode ik_rel     keeps the env's relative diff-IK action term and sends J q_dot_safe dt / scale.
                          The env IK is min-norm, so null-space motion is dropped (shown on the dashboard).
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import time
from collections.abc import Callable
from enum import Enum

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Keyboard teleoperation with a whole-body CBF safety filter.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--teleop_device", type=str, default="keyboard",
                    help="Device for interacting with environment. Examples: keyboard, spacemouse, gamepad, handtracking")
parser.add_argument("--task", type=str, default="Dev-IK-Rel-Place-v0", help="Name of the task.")
parser.add_argument("--sensitivity", type=float, default=1.0, help="Sensitivity factor.")
parser.add_argument("--enable_pinocchio", action="store_true", default=False, help="Enable Pinocchio.")
# --- CBF options
parser.add_argument("--control_mode", type=str, default="joint_pos", choices=["joint_pos", "ik_rel"],
                    help="joint_pos: send CBF joint targets directly. ik_rel: keep env diff-IK action term.")
parser.add_argument("--no_cbf", action="store_true", default=False, help="Bypass the CBF (same pipeline, no filtering).")
parser.add_argument("--cbf_alpha", type=float, default=10.0, help="CBF class-K gain for walls / joint limits.")
parser.add_argument("--cbf_margin", type=float, default=0.0, help="Extra wall clearance [m] on top of sphere radii.")
parser.add_argument("--w_op", type=float, default=10.0, help="OSCBF weight on end-effector twist deviation (Wo).")
parser.add_argument("--w_joint", type=float, default=1.0, help="OSCBF weight on null-space deviation (Wj).")
parser.add_argument("--vel_scale", type=float, default=0.25,
                    help="Scales the device command (twist) before the CBF. Full spacemouse deflection at 1.0 is ~1.25 m/s.")
parser.add_argument("--max_lin_vel", type=float, default=0.3, help="Cap on nominal EE linear speed [m/s].")
parser.add_argument("--max_ang_vel", type=float, default=1.0, help="Cap on nominal EE angular speed [rad/s].")
parser.add_argument("--cbf_singularity", action="store_true", default=False,
                    help="Add the manipulability barrier h = mu(q) - mu_eps (paper Eq. 43).")
parser.add_argument("--mu_eps", type=float, default=0.01, help="Manipulability threshold for --cbf_singularity.")
parser.add_argument("--draw_spheres", action="store_true", default=False, help="Draw CBF sphere centres.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)

if args_cli.enable_pinocchio:
    # Import pinocchio before AppLauncher to force the use of the version installed by IsaacLab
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

from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.devices.openxr import remove_camera_configs
from isaaclab.devices.teleop_device_factory import create_teleop_device
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.safety.cbf import WholeBodyCBF

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab_tasks.utils import parse_env_cfg
from isaacsim.util.debug_draw import _debug_draw

# --------------------------------------------------------------------------- #
# Safe set (env frame, metres)
# --------------------------------------------------------------------------- #
BOUNDS = dict(x=(-0.2, 0.40), y=(-0.73, 0.73), z=(0.0, 0.9))


class Status(Enum):
    OK = 0          # no barrier active: command passes through
    RISK = 1        # at least one barrier active: CBF is modifying the command
    RECOVERY = 2    # some sphere is outside the safe set (h < 0): CBF is pushing it back in


def draw_walls(draw, bounds, origin, colour=(1.0, 1.0, 0.0, 1.0)):
    """Wireframe box of the safe set (shifted to this env's origin)."""
    (x0, x1), (y0, y1), (z0, z1) = bounds["x"], bounds["y"], bounds["z"]
    c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
         [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
    c = [[p[0] + origin[0], p[1] + origin[1], p[2] + origin[2]] for p in c]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    draw.draw_lines([c[a] for a, _ in edges], [c[b] for _, b in edges], [colour] * 12, [2.0] * 12)


def dls_pinv(J, lam=0.01):
    """Damped least-squares pseudo-inverse (same damping as Isaac Lab's DLS diff-IK)."""
    return J.T @ np.linalg.inv(J @ J.T + lam**2 * np.eye(J.shape[0]))


def nominal_joint_vel(J, twist, qmax, v_lin, v_ang):
    """Operational twist -> joint velocity WITHOUT distorting its direction.

    1) cap the Cartesian speed (linear / angular, uniformly),
    2) if any joint would exceed its limit, scale the whole joint vector uniformly.
    Per-joint clipping must be avoided: it changes the direction of the joint vector, so the EE moves
    somewhere else (and twists) as soon as one joint saturates.
    """
    n_lin, n_ang = np.linalg.norm(twist[:3]), np.linalg.norm(twist[3:])
    twist = twist * min(1.0, v_lin / max(n_lin, 1e-9), v_ang / max(n_ang, 1e-9))
    qd = dls_pinv(J) @ twist
    r = np.max(np.abs(qd) / qmax)
    return qd / r if r > 1.0 else qd


def print_live_dashboard(d, first_run=[True]):
    """Overwrites a fixed multi-line block in the terminal using ANSI escape codes."""
    f = lambda x: np.array2string(np.asarray(x), precision=3, suppress_small=True, max_line_width=200)
    lines = [
        "==================== ROBOT TELEOP & CBF SAFETY DASHBOARD ====================",
        f" [Mode]            : {d['mode']}   CBF {'ON' if d['cbf_on'] else 'OFF'}   solve {d['ms']:.1f} ms",
        f" [Safety Status]   : {d['status'].name:9s} h_wall_min={d['h_wall']:+.4f}  h_self_min={d['h_self']:+.4f}",
        f" [Active barriers] : {d['active']}",
        f" [Teleop action]   : {f(d['action'])}",
        f" [q  current]      : {f(d['q'])}",
        f" [qd nominal]      : {f(d['qd_nom'])}",
        f" [qd safe]         : {f(d['qd_safe'])}",
        f" [CBF correction]  : EE twist bent {d['ee_err']:.4f}   null-space used {d['ns_mod']:.4f}   slack {d['slack']:.4f}",
        f" [Dropped by IK]   : {d['dropped']:.4f} rad/s  (only non-zero in ik_rel mode)",
        "=============================================================================",
    ]
    if not first_run[0]:
        sys.stdout.write(f"\033[{len(lines)}A\033[J")
    else:
        first_run[0] = False
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def main() -> None:
    """Run keyboard teleoperation with the whole-body CBF safety filter."""
    # ------------------------------------------------------------------ env
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None
    if "Lift" in args_cli.task:
        env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)
        env_cfg.terminations.object_reached_goal = DoneTerm(func=mdp.object_reached_goal)

    if args_cli.xr:
        env_cfg = remove_camera_configs(env_cfg)
        env_cfg.sim.render.antialiasing_mode = "DLSS"

    # scale of the env's relative diff-IK action term (read BEFORE we possibly replace it)
    ik_scale = 1.0#float(getattr(env_cfg.actions.arm_action, "scale", 1.0))

    if args_cli.control_mode == "joint_pos":
        # absolute joint-position targets for the 7 arm joints; the gripper action term is untouched
        env_cfg.actions.arm_action = JointPositionActionCfg(
            asset_name="robot", joint_names=["panda_joint.*"], scale=1.0, use_default_offset=False
        )

    try:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    except Exception as e:
        omni.log.error(f"Failed to create environment: {e}")
        simulation_app.close()
        return

    # ------------------------------------------------------------------ teleop callbacks
    should_reset = False
    teleoperation_active = not args_cli.xr

    def reset_recording_instance() -> None:
        nonlocal should_reset
        should_reset = True
        print("Reset triggered - Environment will reset on next step")

    def start_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = True
        print("Teleoperation activated")

    def stop_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = False
        print("Teleoperation deactivated")

    callbacks: dict[str, Callable[[], None]] = {
        "R": reset_recording_instance,
        "START": start_teleoperation,
        "STOP": stop_teleoperation,
        "RESET": reset_recording_instance,
    }

    teleop_interface = None
    try:
        if hasattr(env_cfg, "teleop_devices") and args_cli.teleop_device in env_cfg.teleop_devices.devices:
            teleop_interface = create_teleop_device(args_cli.teleop_device, env_cfg.teleop_devices.devices, callbacks)
        else:
            omni.log.warn(f"No teleop device '{args_cli.teleop_device}' in env config. Creating default.")
            s = args_cli.sensitivity
            name = args_cli.teleop_device.lower()
            if name == "keyboard":
                teleop_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.05 * s, rot_sensitivity=0.05 * s))
            elif name == "spacemouse":
                teleop_interface = Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=0.05 * s, rot_sensitivity=0.05 * s))
            elif name == "gamepad":
                teleop_interface = Se3Gamepad(Se3GamepadCfg(pos_sensitivity=0.1 * s, rot_sensitivity=0.1 * s))
            else:
                omni.log.error(f"Unsupported teleop device: {args_cli.teleop_device}")
                env.close(); simulation_app.close(); return
            for key, cb in callbacks.items():
                try:
                    teleop_interface.add_callback(key, cb)
                except (ValueError, TypeError) as e:
                    omni.log.warn(f"Failed to add callback for key {key}: {e}")
    except Exception as e:
        omni.log.error(f"Failed to create teleop device: {e}")
        env.close(); simulation_app.close(); return

    print(f"Using teleop device: {teleop_interface}")
    env.reset()
    teleop_interface.reset()

    # ------------------------------------------------------------------ CBF
    robot = env.scene["robot"]
    ee_frame = env.scene["ee_frame"]
    origins = env.scene.env_origins.cpu().numpy()
    dt = float(env.step_dt)
    cbf = WholeBodyCBF(
        bounds=BOUNDS,
        alpha_wall=args_cli.cbf_alpha,
        alpha_joint=args_cli.cbf_alpha,
        wall_margin=args_cli.cbf_margin,
        W_op=args_cli.w_op,
        W_joint=args_cli.w_joint,
        singularity=args_cli.cbf_singularity,
        mu_eps=args_cli.mu_eps,
    )
    use_cbf = not args_cli.no_cbf
    qmax = cbf.qdot_max

    # sanity: analytic kinematics vs sim (catches wrong base pose / frame / body offset)
    q0 = robot.data.joint_pos[0, :7].cpu().numpy().astype(np.float64)
    tcp_sim = (ee_frame.data.target_pos_w[0, 0] - env.scene.env_origins[0]).cpu().numpy()
    tcp_cbf = cbf.tcp_position(q0)
    print(f"[CBF] TCP analytic vs sim error: {np.linalg.norm(tcp_sim - tcp_cbf) * 1000:.2f} mm "
          f"(should be < ~2 mm; if not, set base_pos / hand_offset)")
    h0 = cbf._constraints(q0)[3]
    if h0 < 0:
        print(f"[CBF] WARNING: start pose is {abs(h0) * 100:.1f} cm outside the safe set (sphere radii/walls); "
              f"the CBF will push it back in.")
    print(f"[CBF] control_mode={args_cli.control_mode}  dt={dt:.4f}s  alpha*dt={args_cli.cbf_alpha * dt:.2f} (keep <~1)  ik_scale={ik_scale}")
    if args_cli.control_mode == "ik_rel":
        print("[CBF] ik_rel: env diff-IK is min-norm, so CBF null-space motion is dropped -> elbow constraints are NOT guaranteed.")

    draw = _debug_draw.acquire_debug_draw_interface()
    n_env = env.num_envs
    robot_state = Status.OK
    print("Teleoperation started. Press 'R' to reset the environment.")

    # ------------------------------------------------------------------ main loop
    while simulation_app.is_running():
        try:
            with torch.inference_mode():
                action = teleop_interface.advance()                        # (6 delta pose + gripper,)
                actions = action.repeat(n_env, 1).to(env.device)
                q_t = robot.data.joint_pos[:, :7]
                q_np = q_t.cpu().numpy().astype(np.float64)
                dx = actions[:, :6].cpu().numpy() * ik_scale               # delta pose the env would apply

                qd_nom = np.zeros((n_env, 7)); qd_safe = np.zeros((n_env, 7)); Js = []
                t0 = time.perf_counter()
                for e in range(n_env):
                    J = cbf.hand_jacobian(q_np[e]); Js.append(J)
                    twist = dx[e] / dt * args_cli.vel_scale
                    qd_nom[e] = nominal_joint_vel(J, twist, qmax, args_cli.max_lin_vel, args_cli.max_ang_vel)
                    qd_safe[e] = cbf.filter(q_np[e], qd_nom[e], J=J) if use_cbf else qd_nom[e]
                ms = (time.perf_counter() - t0) * 1e3
                info = cbf.last_info if use_cbf else dict(h_wall_min=np.nan, h_self_min=np.nan, active=[],
                                                          ee_twist_err=0.0, nullspace_mod=0.0, slack=0.0)

                # ---- build env action
                gripper = actions[:, 6:7]
                if args_cli.control_mode == "joint_pos":
                    target = torch.as_tensor(q_np + qd_safe * dt, device=env.device, dtype=actions.dtype)
                    env_action = torch.cat([target, gripper], dim=-1)
                    dropped = 0.0
                else:
                    dx_safe = np.stack([Js[e] @ qd_safe[e] * dt for e in range(n_env)]) / ik_scale
                    env_action = torch.cat([torch.as_tensor(dx_safe, device=env.device, dtype=actions.dtype), gripper], -1)
                    dropped = float(np.linalg.norm(qd_safe[0] - dls_pinv(Js[0]) @ (Js[0] @ qd_safe[0])))

                # ---- status + visuals (env 0)
                if use_cbf:
                    if info["h_wall_min"] < -0.003:   # >3 mm outside
                        robot_state = Status.RECOVERY
                    elif len(info["active"]) > 0:
                        robot_state = Status.RISK
                    else:
                        robot_state = Status.OK
                colour = {Status.OK: (0., 1., 0., 1.), Status.RISK: (1., 1., 0., 1.), Status.RECOVERY: (1., 0., 0., 1.)}[robot_state]
                draw.clear_lines(); draw.clear_points()
                draw_walls(draw, BOUNDS, origins[0], colour)
                if args_cli.draw_spheres:
                    P, _ = cbf.sphere_kinematics(q_np[0])
                    pts = (P + origins[0]).tolist()
                    draw.draw_points(pts, [(0.2, 0.6, 1.0, 1.0)] * len(pts), [100.0] * len(pts))

                print_live_dashboard(dict(
                    mode=args_cli.control_mode, cbf_on=use_cbf, ms=ms, status=robot_state,
                    h_wall=info["h_wall_min"], h_self=info["h_self_min"],
                    active=sorted({f"{t[0]}:{t[1]}" for t in info["active"]}) or "-",
                    action=actions[0].cpu().numpy(), q=q_np[0], qd_nom=qd_nom[0], qd_safe=qd_safe[0],
                    ee_err=info["ee_twist_err"], ns_mod=info["nullspace_mod"], slack=info["slack"], dropped=dropped,
                ))

                if teleoperation_active:
                    env.step(env_action)
                else:
                    env.sim.render()

                if should_reset:
                    env.reset()
                    teleop_interface.reset()
                    should_reset = False
                    print("Environment reset complete")
        except Exception as e:
            import traceback
            omni.log.error(f"Error during simulation step: {e}\n{traceback.format_exc()}")
            break

    env.close()
    print("Environment closed")


if __name__ == "__main__":
    main()
    simulation_app.close()