# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Script to record hybrid (Human + State Machine) demonstrations for Isaac Lab environments into a single HDF5 dataset.
"""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Record hybrid (Human + State Machine) demonstrations for Isaac Lab environments.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument("--teleop_device", type=str, default="spacemouse", help="Device for human teleoperation (keyboard, spacemouse, gamepad).")
parser.add_argument("--dataset_file", type=str, default="docs/datasets/hybrid_dataset.hdf5", help="File path to export recorded demos.")
parser.add_argument("--step_hz", type=int, default=50, help="Environment stepping rate in Hz.")
parser.add_argument("--num_human_demos", type=int, default=1, help="Number of human teleoperated demonstrations to record.")
parser.add_argument("--num_sm_demos", type=int, default=1, help="Number of State Machine controller demonstrations to record.")
parser.add_argument("--num_success_steps", type=int, default=10, help="Number of continuous steps with task success for concluding a demo.")
parser.add_argument("--gripper_orient", type=int, default=0, help="Gripper orientation mode for state machine controller.")
parser.add_argument("--enable_pinocchio", action="store_true", default=False, help="Enable Pinocchio for IK solvers.")
parser.add_argument("--append", action="store_true", default=True,
                    help="Append new demos to --dataset_file if it exists, instead of overwriting it.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.task is None:
    parser.error("--task is required")

app_launcher_args = vars(args_cli)

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401
if "handtracking" in args_cli.teleop_device.lower():
    app_launcher_args["xr"] = True

# launch the simulator
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

"""Rest everything follows."""

import contextlib
import os
import sys
import time
from collections.abc import Callable

import gymnasium as gym
import torch

import omni.log

from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.devices.openxr import remove_camera_configs
from isaaclab.devices.teleop_device_factory import create_teleop_device
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import DatasetExportMode
from isaaclab_tasks.manager_based.manipulation.cube_lift import mdp
from isaaclab_tasks.utils import parse_env_cfg
from isaacsim.util.debug_draw import _debug_draw
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from enum import Enum
from isaaclab.safety.safety_barrier import JP_APF
import sys
import os
import gc
import h5py
import isaaclab.utils.geoFIK2 as geoFIK2
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
import isaaclab.sim as sim_utils
from isaaclab.utils.forwards_kinematics import ForwardsDynamics
import numpy as np
# Corrected imports:
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from scripts.imitation_learning.robomimic.test_controller import TestController
from scripts.imitation_learning.robomimic.test_controller_top import TestController as TopTestController

class Status(Enum):
    OK = 0
    RISK = 1
    RECOVERY = 2
    FAIL = 3

class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz: int):
        self.hz = hz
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

def draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=(1.0, 1.0, 0.0, 1.0)):
    """Draws a wireframe box representing the APF boundaries."""
    corners = [
        [x_min, y_min, z_min], # 0
        [x_max, y_min, z_min], # 1
        [x_max, y_max, z_min], # 2
        [x_min, y_max, z_min], # 3 
        [x_min, y_min, z_max], # 4
        [x_max, y_min, z_max], # 5
        [x_max, y_max, z_max], # 6
        [x_min, y_max, z_max]  # 7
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

def setup_output_directories() -> tuple[str, str]:
    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]

    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"[INFO] Created output directory: {output_dir}")

    return output_dir, output_file_name

def merge_hdf5_sessions(target_path: str, session_path: str) -> int:
    """Append every demo in session_path to target_path (renumbered), then delete session_path."""
    if not os.path.exists(session_path):
        print(f"[WARN] No session file at {session_path}; nothing to merge.")
        return 0
    added = 0
    with h5py.File(session_path, "r") as src, h5py.File(target_path, "a") as dst:
        if "data" in src:
            dst_data = dst.require_group("data")
            used = [int(m.group(1)) for k in dst_data if (m := re.fullmatch(r"demo_(\d+)", k))]
            next_idx = max(used) + 1 if used else 0
            src_keys = sorted((k for k in src["data"] if re.fullmatch(r"demo_\d+", k)),
                              key=lambda k: int(k.split("_")[1]))
            for k in src_keys:
                src.copy(src["data"][k], dst_data, name=f"demo_{next_idx}")
                next_idx += 1
                added += 1
            for key, val in src["data"].attrs.items():
                if key == "total":
                    dst_data.attrs["total"] = int(dst_data.attrs.get("total", 0)) + int(val)
                elif key not in dst_data.attrs:
                    dst_data.attrs[key] = val
    os.remove(session_path)
    return added

def get_desired_vel(env, actions, robot, ik_controller):
    current_q = robot.data.joint_pos[:, 0:7]
    hand_body_idx = robot.find_bodies("panda_hand")[0]
    ee_frame = env.scene["ee_frame"]
    ee_pos = ee_frame.data.target_pos_w[:, 0, :] - env.scene.env_origins
    ee_quat = ee_frame.data.target_quat_w[:, 0, :]
    
    ee_body_idx = ee_frame.body_physx_index if hasattr(ee_frame, "body_physx_index") else 7
    jacobian = robot.root_physx_view.get_jacobians()[:, hand_body_idx, :, 0:7]
    delta_pose = actions[:, 0:6]  # Full sensitivity matching teleop_with_geofik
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
    QDOT_MAX = torch.tensor([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610], device=env.device)
    q_dot_des = torch.clamp(commanded_joint_vel, -QDOT_MAX, QDOT_MAX)
    
    return q_dot_des, q_target

def create_environment_config(output_dir: str, output_file_name: str) -> tuple[ManagerBasedRLEnvCfg | DirectRLEnvCfg, object | None]:
    try:
        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
        env_cfg.env_name = args_cli.task.split(":")[-1]
    except Exception as e:
        omni.log.error(f"Failed to parse environment configuration: {e}")
        exit(1)

    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    else:
        omni.log.warn("No success termination term found in environment.")

    if getattr(args_cli, "xr", False):
        env_cfg = remove_camera_configs(env_cfg)
        env_cfg.sim.render.antialiasing_mode = "DLSS"

    env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False

    # Configure recorder to save all successful episodes into the target HDF5 file
    env_cfg.recorders = ActionStateRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    return env_cfg, success_term

def setup_teleop_device(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, callbacks: dict[str, Callable]) -> object:
    teleop_interface = None
    try:
        if hasattr(env_cfg, "teleop_devices") and args_cli.teleop_device in env_cfg.teleop_devices.devices:
            teleop_interface = create_teleop_device(args_cli.teleop_device, env_cfg.teleop_devices.devices, callbacks)
        else:
            omni.log.warn(f"No teleop device '{args_cli.teleop_device}' found in env config. Creating fallback device.")
            dev_type = args_cli.teleop_device.lower()
            if dev_type == "keyboard":
                teleop_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05))
            elif dev_type == "spacemouse":
                # Match the smooth sensitivities from teleop_with_geofik.py
                teleop_interface = Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=0.05, rot_sensitivity=0.05))
            elif dev_type == "gamepad":
                teleop_interface = Se3Gamepad(Se3GamepadCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
            else:
                omni.log.error(f"Unsupported teleop device: {args_cli.teleop_device}")
                exit(1)

            for key, cb in callbacks.items():
                try:
                    teleop_interface.add_callback(key, cb)
                except Exception:
                    pass
    except Exception as e:
        omni.log.error(f"Failed to create teleop device: {e}")
        exit(1)

    return teleop_interface

def process_success_condition(env: gym.Env, success_term: object | None, success_step_count: int) -> tuple[int, bool]:
    if success_term is None:
        return success_step_count, False

    if bool(success_term.func(env, **success_term.params)[0]):
        success_step_count += 1
        if success_step_count >= args_cli.num_success_steps:
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes(
                [0], torch.tensor([[True]], dtype=torch.bool, device=env.device)
            )
            env.recorder_manager.export_episodes([0])
            print("[INFO] Goal reached! Demonstration exported.")
            return success_step_count, True
    else:
        success_step_count = 0

    return success_step_count, False

def run_hybrid_collection(
    env: gym.Env,
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg,
    success_term: object | None,
    rate_limiter: RateLimiter | None,
):
    current_human_count = 0
    current_sm_count = 0
    total_target = args_cli.num_human_demos + args_cli.num_sm_demos
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None
    active_phase = "HUMAN" if args_cli.num_human_demos > 0 else "SM"
    success_step_count = 0
    should_reset_recording_instance = False
    running_recording_instance = True

    # Initialize State Machine controller based on gripper orientation selection
    if args_cli.gripper_orient == 0:
        sm_controller = TopTestController(args_cli.device, env, 0)
    else:
        sm_controller = TestController(args_cli.device, env, 1)

    # Teleoperation callbacks
    def reset_recording_instance():
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True
        print("[INFO] Reset triggered by user.")

    def start_recording_instance():
        nonlocal running_recording_instance
        running_recording_instance = True
        print("[INFO] Recording active.")

    def stop_recording_instance():
        nonlocal running_recording_instance
        running_recording_instance = False
        print("[INFO] Recording paused.")

    callbacks = {
        "R": reset_recording_instance,
        "START": start_recording_instance,
        "STOP": stop_recording_instance,
        "RESET": reset_recording_instance,
    }

    # Set up fumehood boundary
    x_min, x_max = -0.2, 0.40
    y_min, y_max = -0.73, 0.73
    z_min, z_max = 0.0, 0.9
    draw_interface = _debug_draw.acquire_debug_draw_interface()
    robot_state = Status.OK

    # Set up APF
    test_obst = [0.0, 0.0, 0.0, 0.0]
    joint_apf = JP_APF(device=torch.device("cuda:0"), obst=test_obst)
    joint_apf.model.eval()  
    adjustment = 0.1  # Push offset matching teleop_with_geofik
    draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max)
    H_OK       = 0.01   
    H_REC      = 0.001    
    H_EXIT_REC = 0.01 

    forwards_kin = ForwardsDynamics()
    teleop_interface = setup_teleop_device(env_cfg, callbacks)

    env.sim.reset()
    env.reset()
    teleop_interface.reset()
    sm_controller.reset()

    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose", 
        use_relative_mode=True, 
        ik_method="dls"
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=1, device=env.device)
    robot = env.unwrapped.scene["robot"]

    print("\n" + "=" * 70)
    print("HYBRID DEMONSTRATION RECORDER INITIALIZED")
    print(f"Target Human Demos:         {args_cli.num_human_demos}")
    print(f"Target State Machine Demos: {args_cli.num_sm_demos}")
    print(f"Total Combined Demos:       {total_target}")
    print(f"Current Phase:              [{active_phase}]")
    print("=" * 70 + "\n")
    
    recovery_counter = 0
    with contextlib.suppress(KeyboardInterrupt):
        while simulation_app.is_running():
            if active_phase == "HUMAN":
                action = teleop_interface.advance()
                if recovery_counter > 0:
                    zero_action = torch.zeros_like(action)
                    zero_action[-1] = action[-1]
                    action = zero_action
                actions = action.repeat(env.num_envs, 1).to(env.device)
            else:
                action = sm_controller.get_action()
                actions = action.repeat(env.num_envs, 1).to(env.device)

            q_dot_des, qs_des = get_desired_vel(env, actions, robot, ik_controller)
            
            joint_pos = robot.data.joint_pos[0, 0:7].detach().clone().requires_grad_(True)
            
            with torch.enable_grad():
                safety_val_t0, joint_vals = joint_apf.get_joint_vals(joint_pos.unsqueeze(0), q_dot_des, 0.009)
                
            safety_val = safety_val_t0[0].cpu().squeeze().tolist()
            
            if recovery_counter > 0:
                robot_state = Status.RECOVERY
                recovery_counter -= 1
            else:
                if safety_val >= H_OK:
                    robot_state = Status.OK
                elif safety_val >= H_REC:
                    robot_state = Status.RISK
                elif safety_val >= 0:
                    robot_state = Status.RECOVERY
                    recovery_counter = 20
                else:
                    robot_state = Status.FAIL

            wall_color = {
                Status.OK: (0., 1., 0., 1.), 
                Status.RISK: (1., 1., 0., 1.), 
                Status.RECOVERY: (1., 0., 0., 1.),
                Status.FAIL: (0., 0., 0., 1.)
            }[robot_state]
            
            draw_interface.clear_lines()
            draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=wall_color)

            speed_scale = 1.0  
            locked_joint_idx = -1
            current_ee_pos = forwards_kin.get_fk_solution_6d(joint_pos)
            teleop_act = action[0:6].cpu().detach().numpy() if isinstance(action, torch.Tensor) else action[0:6]
            q_des = qs_des[0]

            if active_phase == "HUMAN":
                speed_scale = np.clip((safety_val - H_REC) / (H_OK - H_REC), 0.0, 1.0)
                if robot_state == Status.RECOVERY or robot_state==Status.FAIL:
                    # --- RECOVERY MODE: Direct gradient ascent escape ---
                    speed_scale = 0.0
                    teleop_act = np.zeros(6)

                    shoulder_elbow_vals = joint_vals[0][0][:4]
                    freeze_val, freeze_idx = torch.min(shoulder_elbow_vals, dim=0)
                    locked_joint_idx = freeze_idx.cpu().item()
                    gradient_val = freeze_val.item()

                    safe_direction = -1.0 if gradient_val < 0 else 1.0
                    q_new = joint_pos[0:7].cpu().detach().numpy().copy()
                    q_new[locked_joint_idx] += safe_direction * 0.015

                    q_des = torch.from_numpy(q_new).to(dtype=joint_pos.dtype, device=env.device)
                
                elif robot_state == Status.RISK:
                    # --- RISK MODE: Multi-joint negative safety thresholding & geoFIK2 delta pose application ---
                    shoulder_elbow_vals = joint_vals[0][0][:4]
                    negative_indices = torch.where(shoulder_elbow_vals < -0.1)[0]
                    
                    FIXED = {}
                    for idx in negative_indices:
                        idx_item = idx.item()
                        current_val = joint_pos[idx_item].item()
                        new_val = current_val - adjustment
                        clamped_val = np.clip(new_val, geoFIK2.Q_LOW[idx_item], geoFIK2.Q_UP[idx_item])
                        FIXED[idx_item] = clamped_val

                    q_cur = joint_pos.detach().double().cpu().numpy()
                    
                    # Use apply_delta_pose matching teleop_with_geofik.py
                    r, R = geoFIK2.apply_delta_pose(q_cur, teleop_act)
                    q_new, info = geoFIK2.franka_ik_fixed_joints(r, R, FIXED, q_init=q_cur)

                    step = q_new - q_cur
                    big = np.abs(step).max()
                    if big > 0.1:
                        step *= 0.1 / big
                    q_des = torch.from_numpy(q_cur + step).to(dtype=joint_pos.dtype, device=env.device)

            qs_des = q_des.repeat(env.num_envs, 1)
            new_ee_pos = forwards_kin.get_fk_solution_6d(q_des)

            joint_action = torch.zeros(8, device=env.device)
            joint_action[:7] = qs_des
            try:
                joint_action[-1] = action[-1]
            except:
                joint_action[-1] = action[0][-1]
            joint_action = joint_action.repeat(env.num_envs, 1).to(env.device)

            if running_recording_instance:
                obs = env.step(joint_action)
            else:
                env.sim.render()

            success_step_count, success_reset_needed = process_success_condition(
                env, success_term, success_step_count
            )
            if success_reset_needed:
                should_reset_recording_instance = True

            total_exported = env.recorder_manager.exported_successful_episode_count
            if total_exported > (current_human_count + current_sm_count):
                if active_phase == "HUMAN":
                    current_human_count += 1
                    print(f"[HUMAN DEMO] Recorded {current_human_count}/{args_cli.num_human_demos}")
                    if current_human_count >= args_cli.num_human_demos:
                        active_phase = "SM"
                        print("\n" + "#" * 70)
                        print(f"[PHASE TRANSITION] Completed {current_human_count} human demos.")
                        print("Switching control to State Machine Controller for remaining demos...")
                        print("#" * 70 + "\n")
                else:
                    current_sm_count += 1
                    print(f"[SM DEMO] Recorded {current_sm_count}/{args_cli.num_sm_demos}")

            if total_exported >= total_target and total_target > 0:
                print("\n" + "=" * 70)
                print(f"[COMPLETE] Recorded all {total_exported} demonstrations successfully!")
                print("=" * 70 + "\n")
                break

            if should_reset_recording_instance:
                env.sim.reset()
                env.recorder_manager.reset()
                env.reset()
                sm_controller.reset()
                teleop_interface.reset()
                success_step_count = 0
                should_reset_recording_instance = False

            if env.sim.is_stopped():
                break

            if rate_limiter:
                rate_limiter.sleep(env)

def main():
    rate_limiter = None if getattr(args_cli, "xr", False) else RateLimiter(args_cli.step_hz)

    output_dir, output_file_name = setup_output_directories()
    final_file = os.path.abspath(args_cli.dataset_file)
    append_mode = args_cli.append and os.path.exists(final_file)

    if os.path.exists(final_file) and not args_cli.append:
        print(f"[WARN] {final_file} exists and WILL BE OVERWRITTEN. Use --append to add to it.")

    # when appending, record this session to a temporary file and merge afterwards
    record_name = output_file_name
    if append_mode:
        record_name = f"{output_file_name}_session_{time.strftime('%Y%m%d_%H%M%S')}"
        print(f"[INFO] Appending to {final_file}; this session records to {record_name}.hdf5")

    env_cfg, success_term = create_environment_config(output_dir, record_name)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    try:
        run_hybrid_collection(env, env_cfg, success_term, rate_limiter)
    finally:
        env.close()                      # closes the session file
        if append_mode:
            gc.collect()
            session_path = os.path.join(output_dir, record_name + ".hdf5")
            try:
                n = merge_hdf5_sessions(final_file, session_path)
                print(f"[INFO] Appended {n} new demo(s) to {final_file}")
            except Exception as e:
                print(f"[ERROR] Merge failed ({e}). Your new demos are safe in {session_path}")
    print(f"[INFO] HDF5 Dataset: {final_file}")

if __name__ == "__main__":
    main()
    simulation_app.close()