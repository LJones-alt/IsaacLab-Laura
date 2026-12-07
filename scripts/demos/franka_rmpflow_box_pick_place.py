# SPDX-License-Identifier: BSD-3-Clause
"""Collision-free pick & place with Lula RMPflow, Franka Panda confined to a box.

Isaac Lab v2.3.x + Isaac Sim 5.x (Lula / ``isaacsim.robot_motion.motion_generation``).

How it works
------------
* Isaac Lab owns the simulation (scene, Franka articulation, cube, PD joint control).
* Lula's ``RmpFlow`` is used purely as a *planner/controller*: every physics step it receives the measured
  joint state + a task-space (end-effector) target and returns joint position & velocity targets that
  avoid the registered obstacles (the box walls/ceiling), joint limits and self-collisions.
* The box walls are ``FixedCuboid`` prims, so they both collide in PhysX and are registered with RMPflow.

Run (from the Isaac Lab root, inside the container):
    ./isaaclab.sh -p scripts/demos/franka_rmpflow_box_pick_place.py
    ./isaaclab.sh -p scripts/demos/franka_rmpflow_box_pick_place.py --headless
    ./isaaclab.sh -p scripts/demos/franka_rmpflow_box_pick_place.py --z_max 0.7   # squeeze the ceiling
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Franka pick & place with Lula RMPflow inside a 1 m^3 box.")
parser.add_argument("--x_min", type=float, default=-0.25, help="Box interior x min [m] (back wall).")
parser.add_argument("--x_max", type=float, default=0.40, help="Box interior x max [m] (front wall).")
parser.add_argument("--y_min", type=float, default=-0.73, help="Box interior y min [m].")
parser.add_argument("--y_max", type=float, default=0.73, help="Box interior y max [m].")
parser.add_argument("--z_max", type=float, default=0.9, help="Box interior z max [m] (ceiling). Floor is z=0.")
parser.add_argument(
    "--walls",
    choices=["physics", "visual", "none"],
    default="physics",
    help="physics: walls collide in PhysX AND are RMPflow obstacles; visual: RMPflow obstacles only (no PhysX collider); "
    "none: no walls at all (sanity check of the planner/TCP setup).",
)
parser.add_argument(
    "--rmp_param",
    action="append",
    default=[],
    metavar="GROUP/KEY=VALUE",
    help="Override an RMPflow parameter, e.g. --rmp_param collision_rmp/metric_modulation_radius=0.15 (repeatable).",
)
parser.add_argument("--show_all_walls", action="store_true", help="Render the ceiling and the two camera-facing walls.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below needs the app to be running."""

import numpy as np
import torch
from pxr import UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_matrix

from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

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
SIM_DT = 1.0 / 120.0

# Interior of the box in the world frame (the robot base is at the origin).
X_MIN, X_MAX = float(args_cli.x_min), float(args_cli.x_max)
Y_MIN, Y_MAX = float(args_cli.y_min), float(args_cli.y_max)
Z_MAX = float(args_cli.z_max)
WALL_T = 0.02

CUBE_SIZE = 0.05
_PX = float(np.clip(X_MAX - 0.22, 0.15, 0.45))  # keep pick/place points inside the box, away from the front wall
_PY = float(np.clip(min(Y_MAX, -Y_MIN) - 0.30, 0.10, 0.35))
PICK_XY = np.array([0.284, 0.394])
PLACE_XY = np.array([_PX, -_PY])
GRASP_Z = CUBE_SIZE / 2.0  # TCP at cube centre
PLACE_Z = CUBE_SIZE / 2.0 + 0.005
HOVER_Z = float(np.clip(Z_MAX - 0.40, 0.10, 0.35))

# Gripper-down orientation of the TCP, (w, x, y, z) in the world frame (robot base is un-rotated).
TARGET_QUAT = np.array([0.0, 1.0, 0.0, 0.0])
# Lula's Franka end-effector frame ("right_gripper") sits 0.1034 m along the hand z-axis from ``panda_hand``.
TCP_OFFSET_Z = 0.1034

POS_TOL = 0.01  # [m] phase is "reached" when TCP is within this distance of the target
PHASE_TIMEOUT = 10.0  # [s]


# ----------------------------------------------------------------------------------------------------------------------
# Scene
# ----------------------------------------------------------------------------------------------------------------------
@configclass
class BoxSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot: ArticulationCfg = FRANKA_PANDA_HIGH_PD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -0.6917,
                "panda_joint3": 0.0054,
                "panda_joint4": -2.4073,
                "panda_joint5": -0.0218,
                "panda_joint6": 1.7427,
                "panda_joint7": 0.7547,
                "panda_finger_joint.*": 0.04,
            },
        ),
    )
    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.284, 0.394, CUBE_SIZE / 2.0), rot=(1.0, 0.0, 0.0, 0.0)),
        #init_state=RigidObjectCfg.InitialStateCfg(pos=(PICK_XY[0], PICK_XY[1], CUBE_SIZE / 2.0), rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.1)),
        ),
    )


def _to_numpy(x):
    """Recursively convert torch tensors (possibly on GPU) to float64 numpy arrays."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    if isinstance(x, (tuple, list)):
        return type(x)(_to_numpy(i) for i in x)
    return x


class _NumpyPrimProxy:
    """Wraps an Isaac Sim prim object so every getter returns numpy instead of torch tensors.

    Isaac Lab runs Isaac Sim with the torch backend, so ``FixedCuboid.get_world_pose()`` etc. return CUDA tensors,
    while Lula's world-building code feeds them to scipy/numpy and crashes.
    """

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
    print(f"[DIAG] RMPflow config file: {rmp_cfg['rmpflow_config_path']}")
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


def build_box_walls() -> list:
    """Create the four side walls and the ceiling (the floor is the physics ground plane)."""
    if args_cli.walls == "none":
        return []
    cuboid_cls = FixedCuboid if args_cli.walls == "physics" else VisualCuboid  # VisualCuboid has no collider
    t, sz = WALL_T, Z_MAX
    sx, sy = X_MAX - X_MIN, Y_MAX - Y_MIN
    cx, cy = (X_MIN + X_MAX) / 2.0, (Y_MIN + Y_MAX) / 2.0
    zc = (sz + t) / 2.0
    # name -> (centre, size)
    specs = {
        "back": ((X_MIN - t / 2, cy, zc), (t, sy + 2 * t, sz + t)),
        "front": ((X_MAX + t / 2, cy, zc), (t, sy + 2 * t, sz + t)),
        "left": ((cx, Y_MIN - t / 2, zc), (sx, t, sz + t)),
        "right": ((cx, Y_MAX + t / 2, zc), (sx, t, sz + t)),
        "ceiling": ((cx, cy, sz + t / 2), (sx + 2 * t, sy + 2 * t, t)),
    }
    # Walls facing the default camera are still physical + known to RMPflow, just not rendered.
    hidden = set() if args_cli.show_all_walls else {"front", "right", "ceiling"}
    walls = []
    for name, (pos, size) in specs.items():
        wall = cuboid_cls(
            prim_path=f"/World/Box/{name}",
            name=f"box_{name}",
            position=np.array(pos),
            scale=np.array(size),
            size=1.0,
            color=np.array([0.6, 0.7, 0.9]),
        )
        if name in hidden:
            UsdGeom.Imageable(wall.prim).MakeInvisible()
        walls.append(_NumpyPrimProxy(wall))
    return walls


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=SIM_DT, device=args_cli.device))
    sim.set_camera_view(eye=[1.7, 2.3, 1.4], target=[0.1, 0.0, 0.35])

    scene = InteractiveScene(BoxSceneCfg(num_envs=1, env_spacing=4.0))
    walls = build_box_walls()  # must exist before sim.reset() so PhysX picks the colliders up
    sim.reset()

    robot: Articulation = scene["robot"]
    cube: RigidObject = scene["cube"]
    device = sim.device

    # Isaac Lab only *stores* init_state.joint_pos as ``default_joint_pos``; the sim itself starts from the USD's zero pose
    # (arm straight up) until the defaults are written explicitly (manager-based envs do this on reset).
    default_q = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(default_q, robot.data.default_joint_vel.clone())
    scene.reset()
    robot.set_joint_position_target(default_q)  # hold the pose for the settling step
    scene.write_data_to_sim()
    sim.step()
    scene.update(SIM_DT)  # refreshes body poses so the diagnostics below see the real start pose
    print(f"[DIAG] start joint positions [rad]: {np.round(robot.data.joint_pos[0].cpu().numpy(), 3)}")

    # ---- RMPflow setup ------------------------------------------------------------------------------------------
    rmp_cfg = apply_rmp_overrides(load_supported_motion_policy_config("Franka", "RMPflow"), args_cli.rmp_param)
    rmpflow = RmpFlow(**rmp_cfg)
    for wall in walls:
        rmpflow.add_cuboid(wall, static=True)
    rmpflow.update_world()
    rmpflow.set_robot_base_pose(
        robot.data.root_pos_w[0].cpu().numpy().astype(np.float64),
        robot.data.root_quat_w[0].cpu().numpy().astype(np.float64),
    )

    # Map Lula's active joints (the 7 arm joints) to Isaac Lab joint ids.
    arm_ids = robot.find_joints(list(rmpflow.get_active_joints()), preserve_order=True)[0]
    finger_ids = robot.find_joints("panda_finger_joint.*")[0]
    hand_id = robot.find_bodies("panda_hand")[0][0]
    print(f"[INFO] RMPflow active joints: {rmpflow.get_active_joints()}")

    # ---- Sanity check against Lula's own forward kinematics (validates TCP offset + orientation convention) --------
    target_quat = TARGET_QUAT.copy()
    try:
        kin = LulaKinematicsSolver(robot_description_path=rmp_cfg["robot_description_path"], urdf_path=rmp_cfg["urdf_path"])
        q0 = robot.data.joint_pos[0, arm_ids].cpu().numpy().astype(np.float64)
        fk_pos, fk_rot = kin.compute_forward_kinematics(rmp_cfg["end_effector_frame_name"], q0)
        fk_rot = np.asarray(fk_rot, dtype=np.float64)
        print(f"[DIAG] Lula FK TCP (base frame) at start : {np.round(np.asarray(fk_pos), 3)}")
        print(f"[DIAG] Lula FK TCP z-axis (approach dir)   : {np.round(fk_rot[:, 2], 3)}  (want ~[0 0 -1] = pointing down)")
        x = fk_rot[:, 0].copy()
        x[2] = 0.0
        if fk_rot[2, 2] < -0.8 and np.linalg.norm(x) > 1e-3:
            # snap to an exactly vertical, gripper-down orientation, keeping the yaw of the ready pose
            x /= np.linalg.norm(x)
            z = np.array([0.0, 0.0, -1.0])
            R = np.stack([x, np.cross(z, x), z], axis=1)
            target_quat = quat_from_matrix(torch.as_tensor(R, dtype=torch.float32)).numpy().astype(np.float64)
        else:
            print("[WARN] Lula's TCP z-axis does not point down at the ready pose; using the hard-coded TARGET_QUAT")
        print(f"[DIAG] target orientation (wxyz)           : {np.round(target_quat, 3)}")
    except Exception as e:  # diagnostics must never kill the demo
        print(f"[WARN] Lula FK diagnostic failed ({e!r}); using hard-coded TARGET_QUAT")

    tcp_offset = torch.tensor([[0.0, 0.0, TCP_OFFSET_Z]], device=device)

    def tcp_position() -> np.ndarray:
        hand_pos = robot.data.body_pos_w[:, hand_id]
        hand_quat = robot.data.body_quat_w[:, hand_id]
        return (hand_pos + quat_apply(hand_quat, tcp_offset))[0].cpu().numpy()

    print(f"[DIAG] Isaac Lab hand+offset TCP at start (world): {np.round(tcp_position(), 3)}  <- should match the FK line above")

    # box limits for the "did the arm stay inside?" sanity metric (link origins only)
    lo = torch.tensor([X_MIN, Y_MIN, 0.0], device=device)
    hi = torch.tensor([X_MAX, Y_MAX, Z_MAX], device=device)
    max_violation = 0.0

    # How close is the start pose to the walls? (link origins only - the real link geometry is thicker)
    bp = robot.data.body_pos_w[0]
    clearance = torch.minimum(bp - lo, hi - bp)
    clearance[:, 2] = hi[2] - bp[:, 2]  # ignore the floor
    per_body = clearance.min(dim=1).values
    tight = [(robot.body_names[i], round(per_body[i].item() * 1000)) for i in torch.argsort(per_body)[:4].tolist()]
    print(f"[DIAG] tightest link-origin clearance to the box at the start pose [mm]: {tight}")

    # ---- pick & place phases: (name, TCP target or None=hold, gripper_open, fixed wait [s] or None) -----------------
    phases = [
        ("pre-grasp hover", np.r_[PICK_XY, HOVER_Z], True, None),
        ("descend to cube", np.r_[PICK_XY, GRASP_Z], True, None),
        ("close gripper", None, False, 1.0),
        ("lift", np.r_[PICK_XY, HOVER_Z], False, None),
        ("transfer", np.r_[PLACE_XY, HOVER_Z], False, None),
        ("descend to place", np.r_[PLACE_XY, PLACE_Z], False, None),
        ("release", None, True, 1.0),
        ("retreat", np.r_[PLACE_XY, HOVER_Z], True, None),
    ]
    phase_idx, phase_t, finished = 0, 0.0, False
    step_count = 0
    target_pos = phases[0][1]
    print(f"[INFO] Phase 1/{len(phases)}: {phases[0][0]}")

    while simulation_app.is_running():
        name, pos, gripper_open, wait = phases[min(phase_idx, len(phases) - 1)]  # stays on last phase once finished
        if pos is not None:
            target_pos = pos

        # ---- RMPflow: task-space target -> joint position/velocity targets --------------------------------------
        q = robot.data.joint_pos[0, arm_ids].cpu().numpy().astype(np.float64)
        qd = robot.data.joint_vel[0, arm_ids].cpu().numpy().astype(np.float64)
        rmpflow.set_end_effector_target(target_pos, target_quat)
        q_target, qd_target = rmpflow.compute_joint_targets(q, qd, np.empty(0), np.empty(0), SIM_DT)

        robot.set_joint_position_target(torch.as_tensor(q_target, dtype=torch.float32, device=device)[None], joint_ids=arm_ids)
        robot.set_joint_velocity_target(torch.as_tensor(qd_target, dtype=torch.float32, device=device)[None], joint_ids=arm_ids)
        robot.set_joint_position_target(
            torch.full((1, len(finger_ids)), 0.04 if gripper_open else 0.0, device=device), joint_ids=finger_ids
        )

        # ---- step the simulation ---------------------------------------------------------------------------------
        scene.write_data_to_sim()
        sim.step()
        scene.update(SIM_DT)
        phase_t += SIM_DT

        # ---- bookkeeping -----------------------------------------------------------------------------------------
        body_pos = robot.data.body_pos_w[0]
        violation = (torch.clamp(lo - body_pos, min=0) + torch.clamp(body_pos - hi, min=0)).max().item()
        max_violation = max(max_violation, violation)

        if finished:
            if args_cli.headless:
                break
            continue

        err = float(np.linalg.norm(tcp_position() - target_pos))
        step_count += 1
        if step_count % int(1.0 / SIM_DT) == 0:
            print(f"    [t={phase_t:4.1f}s] {name}: TCP err {err * 1000:6.1f} mm | max|qd_cmd| {np.abs(qd_target).max():.3f} rad/s")
        reached = (phase_t >= wait) if wait is not None else (err < POS_TOL)
        timed_out = phase_t > PHASE_TIMEOUT
        if reached or timed_out:
            if timed_out and not reached:
                print(f"[WARN] '{name}' timed out (TCP error {err * 1000:.1f} mm) - moving on")
            phase_idx += 1
            phase_t = 0.0
            if phase_idx == len(phases):
                finished = True
                cube_pos = cube.data.root_pos_w[0].cpu().numpy()
                goal = np.r_[PLACE_XY, CUBE_SIZE / 2.0]
                print("\n================ RESULT ================")
                print(f"cube final position      : {np.round(cube_pos, 3)}")
                print(f"cube error to place goal : {np.linalg.norm(cube_pos - goal) * 1000:.1f} mm")
                print(f"max link-origin excursion outside box: {max_violation * 1000:.1f} mm")
                print("========================================\n")
            else:
                print(f"[INFO] Phase {phase_idx + 1}/{len(phases)}: {phases[phase_idx][0]}")


if __name__ == "__main__":
    main()
    simulation_app.close()