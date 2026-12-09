# Standalone IsaacLab RMPflow (Franka + Lula) with spacemouse teleoperation.
#
# The spacemouse moves the "/World/target" frame; RMPflow drives the arm to follow it while steering
# around the walls, so teleop commands can never push the arm through an obstacle.
#
#   ./isaaclab.sh -p scripts/rmpflow_franka_teleop.py --teleop_device spacemouse
#   ./isaaclab.sh -p scripts/rmpflow_franka_teleop.py --teleop_device keyboard      # no hardware needed
#
# Spacemouse: move/twist = translate/rotate the target (world frame), left button = toggle gripper,
# right button = reset the robot and target. You can still drag /World/target with the mouse too.

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Franka RMPflow (Lula) + spacemouse teleop in IsaacLab.")
parser.add_argument("--target_pos", type=float, nargs=3, default=[0.2, 0.2, 0.05], help="Initial target position (m).")
parser.add_argument(
    "--target_rpy_deg", type=float, nargs=3, default=[0.0, 180.0, 0.0], help="Initial target roll/pitch/yaw (deg)."
)
parser.add_argument(
    "--teleop_device", type=str, default="spacemouse", help="Teleop device: spacemouse, keyboard or gamepad."
)
parser.add_argument("--pos_speed", type=float, default=0.15, help="Target speed at full deflection (m/s).")
parser.add_argument("--rot_speed", type=float, default=0.8, help="Target rotation speed at full deflection (rad/s).")
parser.add_argument(
    "--ws_min", type=float, nargs=3, default=[-0.2, -0.7, 0.02], help="Lower bound of the target workspace box (m)."
)
parser.add_argument(
    "--ws_max", type=float, nargs=3, default=[0.3, 0.7, 0.9], help="Upper bound of the target workspace box (m)."
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

from isaacsim.core.utils.extensions import enable_extension

# The extension is not necessarily loaded by IsaacLab's kit file, so make sure it is.
enable_extension("isaacsim.robot_motion.motion_generation")

from isaacsim.core.api.objects.cuboid import VisualCuboid  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.robot_motion.motion_generation import RmpFlow  # noqa: E402
from isaacsim.robot_motion.motion_generation.interface_config_loader import (  # noqa: E402
    load_supported_motion_policy_config,
)


def _to_np(x):
    """Convert (nested) torch tensors to numpy. IsaacLab runs the Isaac Sim core API on the torch/CUDA
    backend, so prim getters return CUDA tensors, whereas Lula expects numpy arrays."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, (tuple, list)):
        return tuple(_to_np(i) for i in x)
    return x


def _pose_np(pose):
    pos, quat = _to_np(pose)
    return np.asarray(pos, dtype=np.float64).reshape(3), np.asarray(quat, dtype=np.float64).reshape(4)


def _rotate_world(quat_wxyz: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Apply a world-frame rotation (axis-angle vector, rad) to a wxyz quaternion."""
    q = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    x, y, z, w = (R.from_rotvec(rotvec) * q).as_quat()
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


def create_teleop_device(name: str):
    """Same fallback devices as teleop_se3_agent.py. Sensitivity 1.0 -> output normalised to ~[-1, 1];
    the actual speed is set by --pos_speed / --rot_speed."""
    name = name.lower()
    if name == "spacemouse":
        return Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=1.0, rot_sensitivity=1.0))
    if name == "keyboard":
        return Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=1.0, rot_sensitivity=1.0))
    if name == "gamepad":
        return Se3Gamepad(Se3GamepadCfg(pos_sensitivity=1.0, rot_sensitivity=1.0))
    raise ValueError(f"Unsupported teleop device '{name}'. Use spacemouse, keyboard or gamepad.")


class FrankaRmpFlowTeleop:
    """RMPflow follows the target frame; teleop commands move the target frame."""

    def __init__(self, robot: Articulation, device: str, teleop):
        self.robot = robot
        self.device = device
        self.teleop = teleop
        self.ws_min = np.array(args_cli.ws_min)
        self.ws_max = np.array(args_cli.ws_max)

    # ------------------------------------------------------------------ setup
    def setup(self, target: SingleXFormPrim, obstacles: list):
        self.target = target

        rmp_config = load_supported_motion_policy_config("Franka", "RMPflow")
        self.rmpflow = RmpFlow(**rmp_config)

        # Every wall must be registered with Lula, otherwise RMPflow ignores it.
        for obstacle in obstacles:
            self.rmpflow.add_obstacle(obstacle)

        # Map Lula's joint names -> IsaacLab articulation joint indices.
        self.active_names = list(self.rmpflow.get_active_joints())
        self.watched_names = list(self.rmpflow.get_watched_joints())
        self.active_ids, _ = self.robot.find_joints(self.active_names, preserve_order=True)
        if self.watched_names:
            self.watched_ids, _ = self.robot.find_joints(self.watched_names, preserve_order=True)
        else:
            self.watched_ids = []

        # Gripper fingers are not controlled by RMPflow; the teleop gripper command drives them directly.
        self.finger_ids, _ = self.robot.find_joints("panda_finger_joint.*")

    def reset_target(self):
        self.target.set_world_pose(
            np.array(args_cli.target_pos), euler_angles_to_quats(np.radians(np.array(args_cli.target_rpy_deg)))
        )

    # ------------------------------------------------------------------ teleop -> target frame
    def _apply_teleop(self, dt: float):
        action = np.asarray(_to_np(self.teleop.advance()), dtype=np.float64).reshape(-1)
        delta_pos = action[0:3] * args_cli.pos_speed * dt
        delta_rot = action[3:6] * args_cli.rot_speed * dt

        # Only write the target when the device is actually commanding motion, so dragging it
        # with the mouse in the viewport still works.
        if np.any(delta_pos != 0.0) or np.any(delta_rot != 0.0):
            pos, quat = _pose_np(self.target.get_world_pose())
            pos = np.clip(pos + delta_pos, self.ws_min, self.ws_max)
            quat = _rotate_world(quat, delta_rot)
            self.target.set_world_pose(pos, quat)

        # Gripper command: negative = close, positive = open (same convention as the IK-Rel envs).
        gripper_closed = action.size > 6 and action[6] < 0.0
        finger_target = torch.full((1, len(self.finger_ids)), 0.0 if gripper_closed else 0.04, device=self.device)
        self.robot.set_joint_position_target(finger_target, joint_ids=self.finger_ids)

    # ------------------------------------------------------------------ per-step update
    def update(self, step: float):
        self._apply_teleop(step)

        target_position, target_orientation = _pose_np(self.target.get_world_pose())
        self.rmpflow.set_end_effector_target(target_position, target_orientation)

        # Track any movements of the obstacles
        self.rmpflow.update_world()

        # Track any movements of the robot base
        base_pos = self.robot.data.root_pos_w[0].cpu().numpy()
        base_quat = self.robot.data.root_quat_w[0].cpu().numpy()
        self.rmpflow.set_robot_base_pose(base_pos, base_quat)

        # Current robot state -> RMPflow -> next joint targets for the active (arm) joints
        q = self.robot.data.joint_pos[0].cpu().numpy()
        qd = self.robot.data.joint_vel[0].cpu().numpy()
        empty = np.empty(0)
        q_target, qd_target = self.rmpflow.compute_joint_targets(
            q[self.active_ids],
            qd[self.active_ids],
            q[self.watched_ids] if self.watched_names else empty,
            qd[self.watched_ids] if self.watched_names else empty,
            step,
        )

        q_target = torch.as_tensor(q_target, dtype=torch.float32, device=self.device).unsqueeze(0)
        qd_target = torch.as_tensor(qd_target, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.robot.set_joint_position_target(q_target, joint_ids=self.active_ids)
        self.robot.set_joint_velocity_target(qd_target, joint_ids=self.active_ids)


def design_scene():
    """Ground, light, Franka, target frame and the wall obstacles."""
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    robot = Articulation(
        cfg=FRANKA_PANDA_HIGH_PD_CFG.replace(
            prim_path="/World/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                joint_pos={
                    "panda_joint1": 0.0,
                    "panda_joint2": -0.6917,
                    "panda_joint3": 0.0054,
                    "panda_joint4": -2.4,
                    "panda_joint5": -0.0218,
                    "panda_joint6": 1.7427,
                    "panda_joint7": 0.7547,
                    "panda_finger_joint.*": 0.04,
                }
            ),
        )
    )

    # Draggable target frame (same asset as the original example).
    add_reference_to_stage(f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/frame_prim.usd", "/World/target")
    target = SingleXFormPrim("/World/target", scale=[0.04, 0.04, 0.04])
    target.set_world_pose(
        np.array(args_cli.target_pos), euler_angles_to_quats(np.radians(np.array(args_cli.target_rpy_deg)))
    )

    # Thin walls RMPflow has to avoid: one behind the robot and one in front of it.
    wall_positions = {
        "/World/Wall": [-0.25, 0.0, 0.2],
        "/World/WallFront": [0.35, 0.0, 0.2],
    }
    obstacles = [
        NumpyVisualCuboid(path, position=np.array(pos), size=1.7, scale=np.array([0.001, 1.0, 1.0]))
        for path, pos in wall_positions.items()
    ]
    return robot, target, obstacles


def reset_robot(robot: Articulation, sim: sim_utils.SimulationContext):
    """After sim.reset() the articulation is still at the USD's zero joint state, so the IsaacLab default
    pose has to be written into the sim explicitly (also used for the reset button)."""
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.set_joint_velocity_target(torch.zeros_like(joint_vel))
    robot.write_data_to_sim()
    robot.reset()
    robot.update(sim.get_physics_dt())


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60.0, device=args_cli.device))
    sim.set_camera_view([2.0, 1.5, 2.0], [0.0, 0.0, 0.0])

    robot, target, obstacles = design_scene()
    sim.reset()  # initialises physics + the articulation
    reset_robot(robot, sim)

    # Teleop device + callbacks (right spacemouse button = reset, as in the teleop script).
    should_reset = False

    def request_reset():
        nonlocal should_reset
        should_reset = True
        print("Reset triggered")

    teleop = create_teleop_device(args_cli.teleop_device)
    for key in ("R", "RESET"):
        try:
            teleop.add_callback(key, request_reset)
        except (ValueError, TypeError) as e:
            print(f"[WARN] Could not add callback for key {key}: {e}")
    teleop.reset()
    print(f"Using teleop device: {teleop}")

    scenario = FrankaRmpFlowTeleop(robot, sim.device, teleop)
    scenario.setup(target, obstacles)
    scenario.reset_target()
    print("[INFO] Setup complete. Move the target with the teleop device; the arm follows via RMPflow.")

    sim_dt = sim.get_physics_dt()
    while simulation_app.is_running():
        if should_reset:
            reset_robot(robot, sim)
            scenario.reset_target()
            teleop.reset()
            should_reset = False
            print("Reset complete")
        scenario.update(sim_dt)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)


if __name__ == "__main__":
    main()
    simulation_app.close()