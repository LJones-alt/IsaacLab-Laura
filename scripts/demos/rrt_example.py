# Standalone IsaacLab port of the Isaac Sim "RRT Example" extension (Franka + Lula RRT).
#
# Run it like any other IsaacLab script (no extension, no Load/Reset/Run UI):
#
#   ./isaaclab.sh -p scripts/rrt_franka_example.py
#   ./isaaclab.sh -p scripts/rrt_franka_example.py --headless --target_pos 0.45 0.5 0.7
#
# With the GUI open, drag the "/World/target" frame in the viewport while the sim is running;
# the arm replans (every --replan_every frames) whenever the target has moved.

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Franka RRT (Lula) example in IsaacLab.")
parser.add_argument("--target_pos", type=float, nargs=3, default=[0.2, 0.2, 0.05], help="Initial target position (m).")
parser.add_argument(
    "--target_rpy_deg", type=float, nargs=3, default=[135.0, 0.0, 180.0], help="Initial target roll/pitch/yaw (deg)."
)
parser.add_argument("--max_iterations", type=int, default=5000, help="Max RRT iterations per plan.")
parser.add_argument("--replan_every", type=int, default=60, help="Check for a moved target every N frames.")
parser.add_argument("--max_cspace_dist", type=float, default=0.01, help="Max joint-space step between waypoints (rad).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

from isaacsim.core.utils.extensions import enable_extension, get_extension_path_from_name

# The extension is not necessarily loaded by IsaacLab's kit file, so make sure it is.
enable_extension("isaacsim.robot_motion.motion_generation")

from isaacsim.core.api.objects.cuboid import VisualCuboid  # noqa: E402
from isaacsim.core.prims import SingleXFormPrim  # noqa: E402
from isaacsim.core.utils.distance_metrics import rotational_distance_angle  # noqa: E402
from isaacsim.core.utils.numpy.rotations import euler_angles_to_quats, quats_to_rot_matrices  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.robot_motion.motion_generation.lula import RRT  # noqa: E402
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


def interpolate_path(path: np.ndarray, max_cspace_dist: float) -> np.ndarray:
    """Linearly densify a joint-space path so no step is larger than ``max_cspace_dist`` (L2 norm)."""
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / max_cspace_dist)), 1)
        for i in range(1, n + 1):
            out.append(a + (b - a) * i / n)
    return np.asarray(out)


class FrankaRrtExample:
    """Same logic as the extension's scenario.py, but driven directly by the simulation loop."""

    def __init__(self, robot: Articulation, device: str):
        self.robot = robot
        self.device = device
        self.frame_counter = 0
        self.plan = np.empty((0, 0))
        self.plan_idx = 0
        self.target_translation = np.zeros(3)
        self.target_rotation = np.eye(3)

    # ------------------------------------------------------------------ setup
    def setup(self, target: SingleXFormPrim, obstacles: list):
        self.target = target

        # Lula config files for supported robots live inside the motion_generation extension.
        mg_path = get_extension_path_from_name("isaacsim.robot_motion.motion_generation")
        rmp_cfg_dir = os.path.join(mg_path, "motion_policy_configs")
        rrt_cfg_dir = os.path.join(mg_path, "path_planner_configs")

        self.rrt = RRT(
            robot_description_path=rmp_cfg_dir + "/franka/rmpflow/robot_descriptor.yaml",
            urdf_path=rmp_cfg_dir + "/franka/lula_franka_gen.urdf",
            rrt_config_path=rrt_cfg_dir + "/franka/rrt/franka_planner_config.yaml",
            end_effector_frame_name="right_gripper",
        )
        # Every wall must be registered with Lula, otherwise RRT plans straight through it.
        for obstacle in obstacles:
            self.rrt.add_obstacle(obstacle)
        self.rrt.set_max_iterations(args_cli.max_iterations)

        # Map Lula's joint names -> IsaacLab articulation joint indices (replaces PathPlannerVisualizer).
        self.active_names = list(self.rrt.get_active_joints())
        self.watched_names = list(self.rrt.get_watched_joints())
        self.active_ids, _ = self.robot.find_joints(self.active_names, preserve_order=True)
        if self.watched_names:
            self.watched_ids, _ = self.robot.find_joints(self.watched_names, preserve_order=True)
        else:
            self.watched_ids = []

        # Persistent joint-position target: the planner only overwrites the arm joints,
        # everything else (fingers) keeps its default.
        self.joint_target = self.robot.data.default_joint_pos.clone()

    def reset(self):
        self.frame_counter = 0
        self.plan = np.empty((0, 0))
        self.plan_idx = 0
        self.target_translation = np.zeros(3)
        self.target_rotation = np.eye(3)

    # ------------------------------------------------------------------ planning
    def _compute_plan(self, target_pos: np.ndarray, target_quat_wxyz: np.ndarray) -> np.ndarray:
        # Lula plans in the robot base frame, so tell it where the base currently is.
        base_pos = self.robot.data.root_pos_w[0].cpu().numpy()
        base_quat = self.robot.data.root_quat_w[0].cpu().numpy()
        self.rrt.set_robot_base_pose(base_pos, base_quat)

        self.rrt.set_end_effector_target(target_pos, target_quat_wxyz)
        self.rrt.update_world()

        q = self.robot.data.joint_pos[0].cpu().numpy()
        q_active = q[self.active_ids]
        q_watched = q[self.watched_ids] if self.watched_names else np.empty(0)

        path = self.rrt.compute_path(q_active, q_watched)
        if path is None or len(path) <= 1:
            print(
                "[RRT] No plan found. Possible causes: start config outside joint limits or in collision "
                "(Lula prints 'Invalid initial robot configuration'), target unreachable/in collision, "
                f"or max iterations hit. Start config was: {np.round(q_active, 3)}"
            )
            return np.empty((0, len(self.active_ids)))
        plan = interpolate_path(np.asarray(path), args_cli.max_cspace_dist)
        print(f"[RRT] Plan found: {len(path)} waypoints -> {len(plan)} steps.")
        return plan

    # ------------------------------------------------------------------ per-step update
    def update(self):
        pos, quat = _pose_np(self.target.get_world_pose())
        rot = quats_to_rot_matrices(quat)

        translation_dist = np.linalg.norm(self.target_translation - pos)
        rotation_dist = rotational_distance_angle(rot, self.target_rotation)
        target_moved = translation_dist > 0.01 or rotation_dist > 0.01

        if self.frame_counter % args_cli.replan_every == 0 and target_moved:
            self.plan = self._compute_plan(pos, quat)
            self.plan_idx = 0
            self.target_translation = pos
            self.target_rotation = rot

        if self.plan_idx < len(self.plan):
            q_cmd = torch.as_tensor(self.plan[self.plan_idx], dtype=torch.float32, device=self.device)
            self.joint_target[0, self.active_ids] = q_cmd
            self.plan_idx += 1

        self.robot.set_joint_position_target(self.joint_target)
        self.frame_counter += 1


def design_scene():
    """Ground, light, Franka, target frame and the wall obstacle."""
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

    # Thin walls the RRT has to plan around: one behind the robot (user's) and one in front of it.
    wall_positions = {
        "/World/Wall": [-0.25, 0.0, 0.2],
        "/World/WallFront": [0.35, 0.0, 0.2],
    }
    obstacles = [
        NumpyVisualCuboid(path, position=np.array(pos), size=1.7, scale=np.array([0.001, 1.0, 1.0]))
        for path, pos in wall_positions.items()
    ]
    return robot, target, obstacles


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60.0, device=args_cli.device))
    sim.set_camera_view([2.5, 2.0, 2.5], [0.0, 0.0, 0.0])

    robot, target, obstacles = design_scene()
    sim.reset()  # initialises physics + the articulation

    # After sim.reset() the articulation is still at the USD's zero joint state (joint 4 sits on its limit,
    # which Lula rejects as an invalid start config). Write the IsaacLab default pose into the sim explicitly.
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.write_data_to_sim()
    robot.reset()
    robot.update(sim.get_physics_dt())

    scenario = FrankaRrtExample(robot, sim.device)
    scenario.setup(target, obstacles)
    scenario.reset()
    print("[INFO] Setup complete. Drag /World/target in the viewport to trigger replanning.")

    sim_dt = sim.get_physics_dt()
    while simulation_app.is_running():
        scenario.update()
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)


if __name__ == "__main__":
    main()
    simulation_app.close()