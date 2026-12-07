# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run a keyboard teleoperation with Isaac Lab manipulation environments."""

"""Launch Isaac Sim Simulator first."""

#from source.isaaclab.isaaclab.utils import GeoFIK
from typing import Self
import argparse
from collections.abc import Callable

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Keyboard teleoperation for Isaac Lab environments.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument(
    "--teleop_device",
    type=str,
    default="keyboard",
    help="Device for interacting with environment. Examples: keyboard, spacemouse, gamepad, handtracking, manusvive",
)
parser.add_argument("--task", type=str, default="Dev-IK-Rel-Place-v0", help="Name of the task.")
parser.add_argument("--sensitivity", type=float, default=1.0, help="Sensitivity factor.")
parser.add_argument(
    "--enable_pinocchio",
    action="store_true",
    default=False,
    help="Enable Pinocchio.",
)#
parser.add_argument("--state_machine_control", type=bool, default=False)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

app_launcher_args = vars(args_cli)

if args_cli.enable_pinocchio:
    # Import pinocchio before AppLauncher to force the use of the version installed by IsaacLab and
    # not the one installed by Isaac Sim pinocchio is required by the Pink IK controllers and the
    # GR1T2 retargeter 
    import pinocchio  # noqa: F401
if "handtracking" in args_cli.teleop_device.lower():
    app_launcher_args["xr"] = True

# launch omniverse app
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import torch

import omni.log

from isaaclab.devices import Se3Gamepad, Se3GamepadCfg, Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.devices.openxr import remove_camera_configs
from isaaclab.devices.teleop_device_factory import create_teleop_device
from isaaclab.managers import TerminationTermCfg as DoneTerm

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.manipulation.cube_lift import mdp
from isaaclab_tasks.utils import parse_env_cfg
from isaacsim.util.debug_draw import _debug_draw
# --- UDP Bridge imports ---
import socket
import json
import time
import numpy as np
from isaaclab.safety.safety_barrier import JP_APF
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
import isaaclab.sim as sim_utils
from enum import Enum
import sys
import os
import isaaclab.utils.geoFIK2 as geoFIK2
from isaaclab.utils.forwards_kinematics import ForwardsDynamics

# for sm control
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from scripts.imitation_learning.robomimic.test_controller import TestController
from scripts.imitation_learning.robomimic.test_controller_top import TestController as TopTestController
class Status(Enum):
    OK = 0,
    RISK = 1,
    RECOVERY = 2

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
    QDOT_MAX = torch.tensor([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610], device=env.device)
    q_dot_des = torch.clamp(commanded_joint_vel, -QDOT_MAX, QDOT_MAX)
    
    return q_dot_des, q_target

def print_frozen_joint_dashboard(data, first_run=[True]):
    """Overwrites a clean multi-line block in the terminal using ANSI escape codes."""
    lines = [
        "==================== FROZEN JOINT TELEOP DASHBOARD ====================",
        f" [Teleop Action]       : {np.round(data['teleop_act'], 4)}",
        f" [Current Joint Pos]   : {np.round(data['joint_pos'].cpu().numpy(), 4)}",
        f" [Desired q (Solver)]  : {np.round(data['q_des'].cpu().numpy(), 4)} ",
        f" [Current EE Pos (6D)] : {np.round(data['current_ee'].cpu().numpy(), 4)}",
        f" [Predicted New EE]    : {np.round(data['new_ee'].cpu().numpy(), 4)}",
        f" [gradients]           : {data['joint_vals'].detach().cpu().numpy().round(3)}",
        f" [frozen joint]        : {data['frozen_joint']}",
        f" [Safety Val]          : {data['safety_val']:.3f} | [Joint Speed Scale] : {data['speed_scale']:.3f}",
        f" [SM Control state ]   : {data['sm_control_state']}",
        f" [SM Des pose]         : {data['sm_desired_pose'].cpu().numpy(), 4}",
        f" [Joint pos action]   : {np.round(data['joint_pos_action'].cpu().numpy(), 4)}",
        "======================================================================="
    ]
    output = "\n".join(lines)
    #print(output)
    num_lines = len(lines)
    
    if not first_run[0]:
        sys.stdout.write(f"\033[{num_lines}A\033[J")
    else:
        first_run[0] = False
        
    sys.stdout.write(output + "\n")
    sys.stdout.flush()

def main() -> None:
    """
    Run keyboard teleoperation with Isaac Lab manipulation environment.
    """
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    env_cfg.terminations.time_out = None

    # replace with joint position control
    env_cfg.actions.arm_action = mdp.JointPositionActionCfg(
        asset_name="robot", 
        joint_names=["panda_joint.*"], 
        scale=1.0, 
        use_default_offset=False
    )
    # gripper action has not changed
    # if "Lift" in args_cli.task:
    #     env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)
    #     env_cfg.terminations.object_reached_goal = DoneTerm(func=mdp.object_reached_goal)

    if args_cli.xr:
        env_cfg = remove_camera_configs(env_cfg)
        env_cfg.sim.render.antialiasing_mode = "DLSS"

    try:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        if "Reach" in args_cli.task:
            omni.log.warn(f"The environment '{args_cli.task}' does not support gripper control.")
    except Exception as e:
        omni.log.error(f"Failed to create environment: {e}")
        simulation_app.close()
        return

    x_min, x_max = -0.2, 0.40
    y_min, y_max = -0.73, 0.73
    z_min, z_max = 0.0, 0.9
    draw_interface = _debug_draw.acquire_debug_draw_interface()
    robot_state = Status.OK

    test_obst = [0.0, 0.0, 0.0, 0.0]
    joint_apf = JP_APF(device=torch.device("cuda:0"), obst=test_obst)
    joint_apf.model.eval()  
    adjustment = 0.1 # how much to push the joints away from bad state 
    draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max)

    should_reset_recording_instance = False
    teleoperation_active = True

    H_OK       = 0.01   
    H_REC      = 0.001    
    H_EXIT_REC = 0.01 

    #geoFIK = GeoFIK()
    forwards_kin = ForwardsDynamics()

    # for sm control
    sm_controller=TopTestController(args_cli.device, env, 0)

    def reset_recording_instance() -> None:
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True
        print("Reset triggered - Environment will reset on next step")

    def start_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = True
        print("Teleoperation activated")

    def stop_teleoperation() -> None:
        nonlocal teleoperation_active
        teleoperation_active = False
        print("Teleoperation deactivated")

    teleoperation_callbacks: dict[str, Callable[[], None]] = {
        "R": reset_recording_instance,
        "START": start_teleoperation,
        "STOP": stop_teleoperation,
        "RESET": reset_recording_instance,
    }

    if args_cli.xr:
        teleoperation_active = False
    else:
        teleoperation_active = True

    teleop_interface = None
    try:
        if hasattr(env_cfg, "teleop_devices") and args_cli.teleop_device in env_cfg.teleop_devices.devices:
            teleop_interface = create_teleop_device(
                args_cli.teleop_device, env_cfg.teleop_devices.devices, teleoperation_callbacks
            )
        else:
            omni.log.warn(f"No teleop device '{args_cli.teleop_device}' found in environment config. Creating default.")
            if args_cli.teleop_device.lower() == "keyboard":
                teleop_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05))
            elif args_cli.teleop_device.lower() == "spacemouse":
                teleop_interface = Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=0.05, rot_sensitivity=0.05))
            elif args_cli.teleop_device.lower() == "gamepad":
                teleop_interface = Se3Gamepad(Se3GamepadCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
            else:
                env.close()
                simulation_app.close()
                return

            for key, callback in teleoperation_callbacks.items():
                try:
                    teleop_interface.add_callback(key, callback)
                except (ValueError, TypeError):
                    pass
    except Exception as e:
        omni.log.error(f"Failed to create teleop device: {e}")
        env.close()
        simulation_app.close()
        return

    if teleop_interface is None:
        env.close()
        simulation_app.close()
        return

    print(f"Using teleop device: {teleop_interface}")

    env.reset()
    teleop_interface.reset()
    sm_controller.reset()
    controller_state = sm_controller.state
    

    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose", 
        use_relative_mode=True, 
        ik_method="dls"
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=env.num_envs, device=env.device)

    print("Teleoperation started. Press 'R' to reset the environment.")
    robot = env.unwrapped.scene["robot"]
    gripper_joint_ids, _ = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"])
    print(f"State machine control : {args_cli.state_machine_control}")
    recovery_counter = 0
    while simulation_app.is_running():
        try:
            with torch.enable_grad():
                action = teleop_interface.advance()
                #print(f"teleop action : {action}")
                if args_cli.state_machine_control:
                    action = sm_controller.get_action()[0]
                    controller_state = sm_controller.state
                    #print(f"sm action :  {action}")
                if recovery_counter > 0:
                    zero_action = torch.zeros_like(action)
                    zero_action[-1] = action[-1]
                    action= zero_action
                actions = action.repeat(env.num_envs, 1).to(env.device)
                q_dot_des, qs_des = get_desired_vel(env, actions, robot, ik_controller)
                joint_pos = robot.data.joint_pos[0, 0:7]

                safety_val_t0, joint_vals = joint_apf.get_joint_vals(joint_pos.unsqueeze(0), q_dot_des, 0.009)
                safety_val = safety_val_t0[0].cpu().squeeze().tolist()
                # print(f"[APF] State :{robot_state}, Safety val : {safety_val}")
                # print(f"[APF] Joint grads : {joint_vals}")
                if recovery_counter > 0:
                    robot_state = Status.RECOVERY
                    recovery_counter -= 1
                else:
                    if safety_val >= H_OK:
                        robot_state = Status.OK
                    elif safety_val >= H_REC:
                        robot_state = Status.RISK
                    else:
                        robot_state = Status.RECOVERY
                        recovery_counter = 100
                wall_color = {Status.OK: (0.,1.,0.,1.), Status.RISK: (1.,1.,0.,1.), Status.RECOVERY: (1.,0.,0.,1.)}[robot_state]
                draw_interface.clear_lines()
                draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=wall_color)

                speed_scale = 1.0  
                locked_joint_idx = -1
                current_ee_pos = forwards_kin.get_fk_solution_6d(joint_pos)
                teleop_act = action[0:6].cpu().detach().numpy()
                
                # Default q_des extracted safely as a 1D tensor for env 0
                q_des = qs_des[0]

                if teleoperation_active:
                    speed_scale = np.clip((safety_val - H_REC) / (H_OK - H_REC), 0.0, 1.0)
                    if robot_state == Status.RECOVERY:
                        # --- RECOVERY MODE: Direct gradient ascent escape (restricted to shoulder/elbow: joints 1-4) ---
                        speed_scale = 0.0
                        teleop_act = np.zeros(6)

                        hand_body_idx = robot.find_bodies("panda_hand")[0][0]
                        
                        # Slice to only consider indices 0, 1, 2, 3 (Joints 1 to 4 / up to elbow)
                        shoulder_elbow_vals = joint_vals[0][0][:4]
                        freeze_val, freeze_idx = torch.min(shoulder_elbow_vals, dim=0)
                        locked_joint_idx = freeze_idx.cpu().item()
                        gradient_val = freeze_val.item()

                        # Push the problem joint away from the violation
                        safe_direction = -1.0 if gradient_val < 0 else 1.0
                        
                        q_new = joint_pos[0:7].cpu().detach().numpy().copy()
                        q_new[locked_joint_idx] += safe_direction * 0.015  # Stronger push to break free

                        q_des = torch.from_numpy(q_new).to(dtype=joint_pos.dtype, device=env.device)
                    
                    elif robot_state == Status.RISK:

                        # --- RISK MODE: Proportional slowdown + safety joint adjustment (restricted to shoulder/elbow) ---
                        hand_body_idx = robot.find_bodies("panda_hand")[0][0]
                        J = robot.root_physx_view.get_jacobians()[0, hand_body_idx, :, 0:7].cpu().detach().numpy()
                        
                        # Slice to only consider indices 0, 1, 2, 3 (Joints 1 to 4 / up to elbow)
                        shoulder_elbow_vals = joint_vals[0][0][:4]
                        
                        negative_indices = torch.where(shoulder_elbow_vals < -0.1)[0]
                        print(f"[APF] Bad joints : {negative_indices}")
                        # 2. Build the FIXED dictionary dynamically for all matching joints
                        FIXED = {}
                        for idx in negative_indices:
                            idx_item = idx.item()
                            current_val = joint_pos[idx_item].item()
                            new_val = current_val - adjustment  # adjust offset as needed
                            FIXED[idx_item] = new_val
                        print(f"fixing joints : {FIXED}")
                        q_cur = joint_pos.double().cpu().numpy()
                        r, R = geoFIK2.apply_delta_pose(q_cur, teleop_act ) #* speed_scale)
                        q_new, info = geoFIK2.franka_ik_fixed_joints(r, R, FIXED, q_init=q_cur)

                        step = q_new - q_cur       # rate limit; also ramps the fixed joints in
                        big = np.abs(step).max()
                        if big > 0.1:
                            step *= 0.1 / big
                        q_des = torch.from_numpy(q_cur + step).to(dtype=joint_pos.dtype, device=env.device)

                   

                    # Re-batch q_des for the simulation environments
                    qs_des = q_des.repeat(env.num_envs, 1)
                    new_ee_pos = forwards_kin.get_fk_solution_6d(q_des)
                    # rebuild action in joint space
                    joint_action = torch.zeros(8, device=env.device)#
               #     print(f"pre-adding action : {joint_action}")
                   # print(f"q_des to add  : {q_des}")
                    joint_action[:7]=qs_des
                   # print(f"Action with q_des  {joint_action}")
                    joint_action[-1] = action[-1]
                   # print(f"final joint pos action  {joint_action}")
                    joint_action = joint_action.repeat(env.num_envs, 1).to(env.device)

                    dashboard_data = {
                        "teleop_act": teleop_act,
                        "joint_pos": joint_pos,
                        "current_ee": current_ee_pos,
                        "q_des": q_des,
                        "new_ee": new_ee_pos,
                        "frozen_joint": locked_joint_idx,
                        "joint_vals": joint_vals[0],
                        "speed_scale": speed_scale,
                        "safety_val": safety_val,
                        "sm_control_state" : controller_state,
                        "sm_desired_pose" : sm_controller.desired_pose[0],
                        "joint_pos_action" : joint_action
                    }
                    #print_frozen_joint_dashboard(dashboard_data)
                    
                    
                    # joint_ids, _ = robot.find_joints(["panda_joint.*"])
                    # robot.set_joint_position_target(qs_des, joint_ids=joint_ids)
                    # gripper_teleop_val = action[-1]
                    # gripper_target_pos = torch.where(
                    #     gripper_teleop_val > 0.0,
                    #     torch.tensor(0.04, device=env.device),
                    #     torch.tensor(0.0, device=env.device)
                    # ).repeat(env.num_envs, 1)
                    # gripper_targets = gripper_target_pos.repeat(1, 2)
                    # robot.set_joint_position_target(gripper_targets, joint_ids=gripper_joint_ids)
                    # robot.write_data_to_sim()
                    # env.sim.step(render=True)
                    # env.scene.update(dt=env.physics_dt)
                    obs, reward, terminated, truncated, info = env.step(joint_action)

                else:
                    env.sim.render()

                if should_reset_recording_instance:
                    env.reset()
                    sm_controller.reset()
                    should_reset_recording_instance = False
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