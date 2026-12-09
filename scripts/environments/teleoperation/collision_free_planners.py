# Spacemouse teleoperation through Lula RMPflow, sent to an IsaacLab gym environment.
#
# Pipeline each env step:
#   spacemouse delta  ->  moves the visible target frame (/World/target)
#   RMPflow           ->  reads robot state + target + walls, outputs joint-position targets
#   env.step(action)  ->  action is what RMPflow outputs (see below)
#
# ACTION SENT TO THE ENV  (shape [num_envs, 8], float32)
#   action[:, 0:7] = absolute joint position targets (rad) for panda_joint1..panda_joint7
#                    -> matches JointPositionActionCfg(joint_names=["panda_joint.*"], scale=1.0,
#                       use_default_offset=False) in the env cfg, i.e. the raw action IS the joint target
#   action[:, 7]   = gripper command passed through from the teleop device (+1 open, -1 close)
#                    -> matches a binary gripper action (negative = close)
# RMPflow also computes joint velocity targets; a JointPositionAction can't take them, so they are dropped.
#
#   ./isaaclab.sh -p scripts/teleop_rmpflow_env.py --task <your-task> --teleop_device spacemouse
#
# Spacemouse: move/twist = move/rotate the target (world frame), left button = toggle gripper,
# right button = reset the environment.

"""Launch Isaac Sim Simulator first."""

import argparse
from collections.abc import Callable

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="RMPflow + spacemouse teleoperation for Isaac Lab environments.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments (must be 1).")
parser.add_argument("--task", type=str, default="Dev-IK-Rel-Place-v0", help="Name of the task.")
parser.add_argument(
    "--teleop_device", type=str, default="spacemouse", help="Teleop device: spacemouse, keyboard or gamepad."
)
parser.add_argument("--pos_speed", type=float, default=0.15, help="Target speed at full deflection (m/s).")
parser.add_argument("--rot_speed", type=float, default=0.8, help="Target rotation speed at full deflection (rad/s).")
parser.add_argument(
    "--ws_min", type=float, nargs=3, default=[-0.2, -0.7, 0.02], help="Lower bound of target workspace box (m)."
)
parser.add_argument(
    "--ws_max", type=float, nargs=3, default=[0.3, 0.7, 0.9], help="Upper bound of target workspace box (m)."
)
parser.add_argument(
    "--fallback_target_pos", type=float, nargs=3, default=[0.2, 0.2, 0.3], help="Used only if the EE pose lookup fails."
)
parser.add_argument("--hide_target", action="store_true", default=False, help="Hide the target frame (e.g. for cameras).")
parser.add_argument("--hide_walls", action="store_true", default=False, help="Hide the wall visuals (e.g. for cameras).")
parser.add_argument(
    "--max_lag", type=float, default=0.35, help="Re-sync RMPflow's internal state to the robot if the command leads by more (rad)."
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import sys

import gymnasium as gym
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

import omni.log

from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.lift import mdp
from isaaclab_tasks.utils import parse_env_cfg

from isaacsim.core.utils.extensions import enable_extension

# The extension is not necessarily loaded by IsaacLab's kit file, so make sure it is.
enable_extension("isaacsim.robot_motion.motion_generation")

from isaacsim.core.api.objects.cuboid import VisualCuboid  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage  # noqa: E402
from isaacsim.robot_motion.motion_generation import RmpFlow  # noqa: E402
from isaacsim.robot_motion.motion_generation.interface_config_loader import (  # noqa: E402
    load_supported_motion_policy_config,
)
from pxr import UsdGeom  # noqa: E402


# ---------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------
def _to_np(x):
    """Convert (nested) torch tensors to numpy (IsaacLab runs the core API on the torch/CUDA backend)."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, (tuple, list)):
        return tuple(_to_np(i) for i in x)
    return x


def _pose_np(pose):
    pos, quat = _to_np(pose)
    return np.asarray(pos, dtype=np.float64).reshape(3), np.asarray(quat, dtype=np.float64).reshape(4)


def _wxyz_to_rot(q):
    return R.from_quat([q[1], q[2], q[3], q[0]])


def _rot_to_wxyz(rot: R):
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z])


class NumpyVisualCuboid(VisualCuboid):
    """VisualCuboid whose getters always return numpy, so it can be handed to Lula's add_obstacle()."""

    def get_world_pose(self, *args, **kwargs):
        return _pose_np(super().get_world_pose(*args, **kwargs))

    def get_local_pose(self, *args, **kwargs):
        return _pose_np(super().get_local_pose(*args, **kwargs))

    def get_local_scale(self, *args, **kwargs):
        return np.asarray(_to_np(super().get_local_scale(*args, **kwargs)), dtype=np.float64).reshape(-1)

    def get_world_scale(self, *args, **kwargs):
        return np.asarray(_to_np(super().get_world_scale(*args, **kwargs)), dtype=np.float64).reshape(-1)

    def get_size(self, *args, **kwargs):
        return _to_np(super().get_size(*args, **kwargs))


def hide_prim(prim_path: str):
    UsdGeom.Imageable(get_current_stage().GetPrimAtPath(prim_path)).MakeInvisible()


def create_teleop_device(name: str):
    """Plain 6-DoF + gripper device. Sensitivity 1.0 -> output ~[-1, 1]; speed is set by --pos/rot_speed."""
    name = name.lower()
    if name == "spacemouse":
        return Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=1.0, rot_sensitivity=1.0))
    if name == "keyboard":
        return Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=1.0, rot_sensitivity=1.0))
    if name == "gamepad":
        return Se3Gamepad(Se3GamepadCfg(pos_sensitivity=1.0, rot_sensitivity=1.0))
    raise ValueError(f"Unsupported teleop device '{name}'. Use spacemouse, keyboard or gamepad.")


def print_live_dashboard(data, first_run=[True]):
    """Overwrites a fixed multi-line block in the terminal using ANSI escape codes."""
    lines = [
        "==================== RMPFLOW TELEOP DASHBOARD ====================",
        f" [Teleop device]  : {np.round(data['teleop'], 3)}",
        f" [Target pos]     : {np.round(data['target_pos'], 3)}",
        f" [Action q_des]   : {np.round(data['action'][0:7], 4)}",
        f" [Action gripper] : {np.round(data['action'][7], 2)}",
        f" [Current q]      : {np.round(data['q'], 4)}",
        f" [Cmd lead (rad)] : {data['lag']:.3f}",
        "==================================================================",
    ]
    if not first_run[0]:
        sys.stdout.write(f"\033[{len(lines)}A\033[J")
    else:
        first_run[0] = False
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------------------------------------
# RMPflow teleop controller
# ---------------------------------------------------------------------------------------------------------
class RmpFlowTeleopController:
    """Teleop device moves the target frame, RMPflow turns (robot state, target, walls) into env actions."""

    def __init__(self, env, teleop):
        self.env = env
        self.robot = env.scene["robot"]
        self.teleop = teleop
        self.device = env.device
        self.origin = env.scene.env_origins[0].cpu().numpy().astype(np.float64)
        self.ws_min = self.origin + np.array(args_cli.ws_min)
        self.ws_max = self.origin + np.array(args_cli.ws_max)
        self.last_teleop = np.zeros(7)
        self.q_cmd = None  # RMPflow's own rollout state (commanded joint pos/vel of the arm)
        self.qd_cmd = None
        self.last_lag = 0.0

    # ------------------------------------------------------------------ scene objects (target + walls)
    def create_scene_objects(self):
        # Visible, draggable target frame.
        add_reference_to_stage(f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd", "/World/target")
        self.target = SingleXFormPrim("/World/target", scale=[0.04, 0.04, 0.04])
        if args_cli.hide_target:
            hide_prim("/World/target")

        # Thin walls RMPflow has to avoid (same place as before, relative to the env origin).
        wall_positions = {
            "/World/Wall": [-0.2, 0.0, 0.2],
            "/World/WallFront": [0.4, 0.0, 0.2],
        }
        self.obstacles = [
            NumpyVisualCuboid(path, position=self.origin + np.array(pos), size=1.7, scale=np.array([0.001, 1.0, 1.0]))
            for path, pos in wall_positions.items()
        ]
        if args_cli.hide_walls:
            for path in wall_positions:
                hide_prim(path)

    # ------------------------------------------------------------------ RMPflow setup
    def setup_rmpflow(self):
        self.rmpflow = RmpFlow(**load_supported_motion_policy_config("Franka", "RMPflow"))
        for obstacle in self.obstacles:
            self.rmpflow.add_obstacle(obstacle)

        self.active_names = list(self.rmpflow.get_active_joints())
        self.watched_names = list(self.rmpflow.get_watched_joints())
        self.active_ids, _ = self.robot.find_joints(self.active_names, preserve_order=True)
        self.watched_ids = (
            self.robot.find_joints(self.watched_names, preserve_order=True)[0] if self.watched_names else []
        )

        # Check the env action layout matches what we output: [7 arm joint targets, 1 gripper].
        am = self.env.action_manager
        layout = dict(zip(am.active_terms, am.action_term_dim))
        print(f"[INFO] Env action terms: {layout} (total {am.total_action_dim})")
        if am.total_action_dim != 8:
            raise RuntimeError(
                f"Env expects a {am.total_action_dim}-dim action {layout}, but RMPflow outputs 8 "
                "(7 absolute joint targets + 1 gripper). Use the joint-position arm action in the env cfg."
            )

        # Order of the arm joints inside the env's action term (normally panda_joint1..7 = Lula's order).
        arm_term = am.get_term("arm_action")
        term_names = list(getattr(arm_term, "_joint_names", self.active_names))
        self.action_order = [self.active_names.index(n) for n in term_names]

    # ------------------------------------------------------------------ target <-> robot
    def _resync_state(self):
        """Restart RMPflow's internal rollout from the robot's measured state."""
        self.q_cmd = self.robot.data.joint_pos[0].cpu().numpy()[self.active_ids].astype(np.float64)
        self.qd_cmd = self.robot.data.joint_vel[0].cpu().numpy()[self.active_ids].astype(np.float64)

    def sync_target_to_ee(self):
        """Put the target exactly on the current end effector so the arm doesn't jump at start/reset."""
        self._resync_state()
        q = self.robot.data.joint_pos[0].cpu().numpy()
        base_pos = self.robot.data.root_pos_w[0].cpu().numpy().astype(np.float64)
        base_rot = _wxyz_to_rot(self.robot.data.root_quat_w[0].cpu().numpy().astype(np.float64))
        try:
            pos_b, rot_b = self.rmpflow.get_end_effector_pose(q[self.active_ids])
            pos_w = base_pos + base_rot.apply(np.asarray(pos_b, dtype=np.float64).reshape(3))
            quat_w = _rot_to_wxyz(base_rot * R.from_matrix(np.asarray(rot_b, dtype=np.float64).reshape(3, 3)))
        except Exception as e:  # noqa: BLE001
            omni.log.warn(f"EE pose lookup failed ({e}); using --fallback_target_pos with a downward gripper.")
            pos_w = self.origin + np.array(args_cli.fallback_target_pos)
            quat_w = euler_angles_to_quats(np.radians(np.array([0.0, 180.0, 0.0])))
        self.target.set_world_pose(pos_w, quat_w)

    def _move_target(self, action: np.ndarray, dt: float):
        delta_pos = action[0:3] * args_cli.pos_speed * dt
        delta_rot = action[3:6] * args_cli.rot_speed * dt
        # Only write when commanding motion, so dragging the target in the viewport still works.
        if np.any(delta_pos != 0.0) or np.any(delta_rot != 0.0):
            pos, quat = _pose_np(self.target.get_world_pose())
            pos = np.clip(pos + delta_pos, self.ws_min, self.ws_max)
            quat = _rot_to_wxyz(R.from_rotvec(delta_rot) * _wxyz_to_rot(quat))
            self.target.set_world_pose(pos, quat)

    # ------------------------------------------------------------------ one env step
    def compute_action(self) -> torch.Tensor:
        dt = self.env.step_dt

        teleop_action = np.asarray(_to_np(self.teleop.advance()), dtype=np.float64).reshape(-1)
        self.last_teleop = teleop_action
        self._move_target(teleop_action, dt)

        target_pos, target_quat = _pose_np(self.target.get_world_pose())
        self.rmpflow.set_end_effector_target(target_pos, target_quat)
        self.rmpflow.update_world()
        self.rmpflow.set_robot_base_pose(
            self.robot.data.root_pos_w[0].cpu().numpy(), self.robot.data.root_quat_w[0].cpu().numpy()
        )

        q = self.robot.data.joint_pos[0].cpu().numpy()
        qd = self.robot.data.joint_vel[0].cpu().numpy()
        empty = np.empty(0)

        # Roll RMPflow forward from its OWN previous command, not from the measured state. The env only takes
        # joint POSITION targets, so the drive's damping (kd) is never fed a velocity target. If RMPflow were
        # fed the measured state, its position target would only be ~qd*dt ahead of the arm and the damped
        # drive would hold the arm almost still. Rolling out its own state lets the command lead the arm
        # properly, and the PD drive follows it.
        q_cmd, qd_cmd = self.rmpflow.compute_joint_targets(
            self.q_cmd,
            self.qd_cmd,
            q[self.watched_ids] if self.watched_names else empty,
            qd[self.watched_ids] if self.watched_names else empty,
            dt,
        )
        self.q_cmd, self.qd_cmd = np.asarray(q_cmd, dtype=np.float64), np.asarray(qd_cmd, dtype=np.float64)

        # Safety: if the arm can't keep up (contact, joint limit...), restart the rollout from the real state
        # so the command can't run away from the robot.
        self.last_lag = float(np.max(np.abs(self.q_cmd - q[self.active_ids])))
        if self.last_lag > args_cli.max_lag:
            self._resync_state()

        gripper = teleop_action[6] if teleop_action.size > 6 else 1.0
        action = np.concatenate([self.q_cmd[self.action_order], [gripper]])
        self.last_action, self.last_q = action, q[self.active_ids]
        return torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)


# ---------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------
def main() -> None:
    if args_cli.num_envs != 1:
        omni.log.error("This script drives a single environment; use --num_envs 1.")
        simulation_app.close()
        return

    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None
    if "Lift" in args_cli.task:
        env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)
        env_cfg.terminations.object_reached_goal = DoneTerm(func=mdp.object_reached_goal)

    try:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    except Exception as e:
        omni.log.error(f"Failed to create environment: {e}")
        simulation_app.close()
        return

    # Flags for controlling teleoperation flow
    should_reset = False
    teleoperation_active = True

    def reset_instance() -> None:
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
        "R": reset_instance,
        "START": start_teleoperation,
        "STOP": stop_teleoperation,
        "RESET": reset_instance,
    }

    try:
        teleop_interface = create_teleop_device(args_cli.teleop_device)
        for key, callback in callbacks.items():
            try:
                teleop_interface.add_callback(key, callback)
            except (ValueError, TypeError) as e:
                omni.log.warn(f"Failed to add callback for key {key}: {e}")
    except Exception as e:
        omni.log.error(f"Failed to create teleop device: {e}")
        env.close()
        simulation_app.close()
        return
    print(f"Using teleop device: {teleop_interface}")

    # reset environment, then build the scene objects + planner on top of it
    env.reset()
    teleop_interface.reset()

    controller = RmpFlowTeleopController(env, teleop_interface)
    controller.create_scene_objects()
    controller.setup_rmpflow()
    controller.sync_target_to_ee()
    print("Teleoperation started. Press the right spacemouse button ('R') to reset the environment.")

    while simulation_app.is_running():
        try:
            with torch.inference_mode():
                if should_reset:
                    env.reset()
                    teleop_interface.reset()
                    controller.sync_target_to_ee()
                    should_reset = False
                    print("Environment reset complete")

                action = controller.compute_action()
                print_live_dashboard(
                    {
                        "teleop": controller.last_teleop,
                        "target_pos": _pose_np(controller.target.get_world_pose())[0],
                        "action": controller.last_action,
                        "q": controller.last_q,
                        "lag": controller.last_lag,
                    }
                )
                if teleoperation_active:
                    _obs, _reward, terminated, truncated, _info = env.step(action)
                    # The env auto-resets on termination; re-attach the target to the new EE pose.
                    if bool(torch.any(terminated | truncated)):
                        controller.sync_target_to_ee()
                else:
                    env.sim.render()
        except Exception as e:
            import traceback

            omni.log.error(f"Error during simulation step: {e}\n{traceback.format_exc()}")
            break

    env.close()
    print("Environment closed")


if __name__ == "__main__":
    main()
    simulation_app.close()