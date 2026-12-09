# Standalone IsaacLab port of the Isaac Sim "RMPflow Example" extension (Franka + Lula RMPflow).
# Same structure and scene as rrt_franka_example.py (two thin walls, draggable target frame).
#
#   ./isaaclab.sh -p scripts/rmpflow_franka_example.py
#   ./isaaclab.sh -p scripts/rmpflow_franka_example.py --headless --target_pos 0.5 0.0 0.7
#
# Unlike RRT, RMPflow is reactive: drag "/World/target" in the viewport while the sim runs and the
# arm follows it every frame, steering around the walls.

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Franka RMPflow (Lula) example in IsaacLab.")
parser.add_argument("--target_pos", type=float, nargs=3, default=[0.2, 0.2, 0.05], help="Initial target position (m).")
parser.add_argument(
    "--target_rpy_deg", type=float, nargs=3, default=[0.0, 180.0, 0.0], help="Initial target roll/pitch/yaw (deg)."
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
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
    get_supported_robot_policy_pairs,
    load_supported_motion_policy_config,
)
from isaaclab.assets import RigidObjectCfg, ArticulationCfg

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


class FrankaRmpFlowExample:
    """Same logic as the extension's scenario.py, but driven directly by the simulation loop."""

    def __init__(self, robot: Articulation, device: str):
        self.robot = robot
        self.device = device

    # ------------------------------------------------------------------ setup
    def setup(self, target: SingleXFormPrim, obstacles: list):
        self.target = target

        # Loading RMPflow can be done quickly for supported robots
        print("Supported Robots with a Provided RMPflow Config:", list(get_supported_robot_policy_pairs().keys()))
        rmp_config = load_supported_motion_policy_config("Franka", "RMPflow")
        self.rmpflow = RmpFlow(**rmp_config)

        # Every wall must be registered with Lula, otherwise RMPflow ignores it.
        for obstacle in obstacles:
            self.rmpflow.add_obstacle(obstacle)

        # Map Lula's joint names -> IsaacLab articulation joint indices
        # (replaces ArticulationMotionPolicy, which needs the Isaac Sim core SingleArticulation).
        self.active_names = list(self.rmpflow.get_active_joints())
        self.watched_names = list(self.rmpflow.get_watched_joints())
        self.active_ids, _ = self.robot.find_joints(self.active_names, preserve_order=True)
        if self.watched_names:
            self.watched_ids, _ = self.robot.find_joints(self.watched_names, preserve_order=True)
        else:
            self.watched_ids = []

    def reset(self):
        """Put the target back at its initial pose (RMPflow itself is stateless)."""
        self.target.set_world_pose(
            np.array(args_cli.target_pos), euler_angles_to_quats(np.radians(np.array(args_cli.target_rpy_deg)))
        )

    # ------------------------------------------------------------------ per-step update
    def update(self, step: float):
        # Step is the time elapsed on this frame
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

    robot = Articulation(cfg=FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="/World/Robot", 
        init_state=ArticulationCfg.InitialStateCfg(
                # init
                joint_pos={
                    "panda_joint1": 0.0,
                    "panda_joint2": -0.6917,
                    "panda_joint3": 0.0054,
                    "panda_joint4": -2.4, #-2.0,#-2.4073,
                    "panda_joint5": -0.0218,
                    "panda_joint6": 1.7427,
                    "panda_joint7": 0.7547,
                    "panda_finger_joint.*": 0.04,
                }
            )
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
        "/World/Wall": [-0.2, 0.0, 0.2],
        "/World/WallFront": [0.35, 0.0, 0.2],
    }
    obstacles = [
        NumpyVisualCuboid(path, position=np.array(pos), size=1.7, scale=np.array([0.001, 1.0, 1.0]))
        for path, pos in wall_positions.items()
    ]
    return robot, target, obstacles


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60.0, device=args_cli.device))
    sim.set_camera_view([2.0, 1.5, 2.0], [0.0, 0.0, 0.0])

    robot, target, obstacles = design_scene()
    sim.reset()  # initialises physics + the articulation

    # After sim.reset() the articulation is still at the USD's zero joint state.
    # Write the IsaacLab default pose into the sim explicitly.
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.write_data_to_sim()
    robot.reset()
    robot.update(sim.get_physics_dt())

    scenario = FrankaRmpFlowExample(robot, sim.device)
    scenario.setup(target, obstacles)
    scenario.reset()
    print("[INFO] Setup complete. Drag /World/target in the viewport; the arm follows it.")

    sim_dt = sim.get_physics_dt()
    while simulation_app.is_running():
        scenario.update(sim_dt)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)


if __name__ == "__main__":
    main()
    simulation_app.close()