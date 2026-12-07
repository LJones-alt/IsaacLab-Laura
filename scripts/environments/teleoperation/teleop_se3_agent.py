# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run a keyboard teleoperation with Isaac Lab manipulation environments."""

"""Launch Isaac Sim Simulator first."""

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
)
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
from isaaclab_tasks.manager_based.manipulation.lift import mdp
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

class Status(Enum):
    OK = 0,
    RISK = 1,
    RECOVERY = 2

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
    QDOT_MAX = torch.tensor([1.175, 1.175, 1.175, 1.175, 1.610, 2.610, 2.610], device=env.device)
    q_dot_des = torch.clamp(commanded_joint_vel, -QDOT_MAX, QDOT_MAX)
    
    return q_dot_des, q_target

def print_live_dashboard(data, first_run=[True]):
    """Overwrites a fixed multi-line block in the terminal using ANSI escape codes."""
    lines = [
        "==================== ROBOT TELEOP & SAFETY DASHBOARD ====================",
        f" [Teleop Actions]   : {data['action'].detach().cpu().numpy().round(4)}",
        f" [Desired q]        : {data['q_des'].detach().cpu().numpy().round(4)}",
        f" [Current q]  : {data['joint_pos'].detach().cpu().numpy().round(4)}",
        f" [Safety Status]    : {data['status'].name} (Val: {data['safety_val']:.4f})",
        f" [Desired q_dot]    : {data['q_dot'].detach().cpu().numpy().round(4)}",
        f" [Joint safety vals] : {data['joint_vals'].detach().cpu().numpy().round(4)}",
        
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
    """
    Run keyboard teleoperation with Isaac Lab manipulation environment.

    Creates the environment, sets up teleoperation interfaces and callbacks,
    and runs the main simulation loop until the application is closed.

    Returns:
        None
    """
   

    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    # modify configuration
    env_cfg.terminations.time_out = None
    if "Lift" in args_cli.task:
        # set the resampling time range to large number to avoid resampling
        env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)
        # add termination condition for reaching the goal otherwise the environment won't reset
        env_cfg.terminations.object_reached_goal = DoneTerm(func=mdp.object_reached_goal)

    if args_cli.xr:
        # External cameras are not supported with XR teleop
        # Check for any camera configs and disable them
        env_cfg = remove_camera_configs(env_cfg)
        env_cfg.sim.render.antialiasing_mode = "DLSS"

    try:
        # create environment
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        # check environment name (for reach , we don't allow the gripper)
        if "Reach" in args_cli.task:
            omni.log.warn(
                f"The environment '{args_cli.task}' does not support gripper control. The device command will be"
                " ignored."
            )
    except Exception as e:
        omni.log.error(f"Failed to create environment: {e}")
        simulation_app.close()
        return
     # Define walls
    x_min=-0.2
    x_max=0.40
    y_min=-0.73
    y_max=0.73 
    z_min=0.0 
    z_max=0.9
    draw_interface = _debug_draw.acquire_debug_draw_interface()
    robot_state = Status.OK
    

    test_obst = [0.0, 0.0, 0.0, 0.0]
    joint_apf = JP_APF(device=torch.device("cuda:0"), obst=test_obst)
    joint_apf.model.eval()  
    draw_interface = _debug_draw.acquire_debug_draw_interface()
    draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max)

    # Flags for controlling teleoperation flow
    should_reset_recording_instance = False
    teleoperation_active = True

    H_OK       = 0.01   # safety_val above this -> OK
    H_REC      = 0.0001    # safety_val below this -> RECOVERY
    H_EXIT_REC = 0.01 

    # Callback handlers
    def reset_recording_instance() -> None:
        """
        Reset the environment to its initial state.

        Sets a flag to reset the environment on the next simulation step.

        Returns:
            None
        """
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True
        print("Reset triggered - Environment will reset on next step")

    def start_teleoperation() -> None:
        """
        Activate teleoperation control of the robot.

        Enables the application of teleoperation commands to the environment.

        Returns:
            None
        """
        nonlocal teleoperation_active
        teleoperation_active = True
        print("Teleoperation activated")

    def stop_teleoperation() -> None:
        """
        Deactivate teleoperation control of the robot.

        Disables the application of teleoperation commands to the environment.

        Returns:
            None
        """
        nonlocal teleoperation_active
        teleoperation_active = False
        print("Teleoperation deactivated")

    # Create device config if not already in env_cfg
    teleoperation_callbacks: dict[str, Callable[[], None]] = {
        "R": reset_recording_instance,
        "START": start_teleoperation,
        "STOP": stop_teleoperation,
        "RESET": reset_recording_instance,
    }

    # For hand tracking devices, add additional callbacks
    if args_cli.xr:
        # Default to inactive for hand tracking
        teleoperation_active = False
    else:
        # Always active for other devices
        teleoperation_active = True

    # Create teleop device from config if present, otherwise create manually
    teleop_interface = None
    try:
        if hasattr(env_cfg, "teleop_devices") and args_cli.teleop_device in env_cfg.teleop_devices.devices:
            teleop_interface = create_teleop_device(
                args_cli.teleop_device, env_cfg.teleop_devices.devices, teleoperation_callbacks
            )
        else:
            omni.log.warn(f"No teleop device '{args_cli.teleop_device}' found in environment config. Creating default.")
            # Create fallback teleop device
            sensitivity = args_cli.sensitivity
            if args_cli.teleop_device.lower() == "keyboard":
                teleop_interface = Se3Keyboard(
                    Se3KeyboardCfg(pos_sensitivity=0.05 * sensitivity, rot_sensitivity=0.05 * sensitivity)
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
                omni.log.error("Supported devices: keyboard, spacemouse, gamepad, handtracking")
                env.close()
                simulation_app.close()
                return

            # Add callbacks to fallback device
            for key, callback in teleoperation_callbacks.items():
                try:
                    teleop_interface.add_callback(key, callback)
                except (ValueError, TypeError) as e:
                    omni.log.warn(f"Failed to add callback for key {key}: {e}")
    except Exception as e:
        omni.log.error(f"Failed to create teleop device: {e}")
        env.close()
        simulation_app.close()
        return

    if teleop_interface is None:
        omni.log.error("Failed to create teleop interface")
        env.close()
        simulation_app.close()
        return

    print(f"Using teleop device: {teleop_interface}")

    # reset environment
    env.reset()
    teleop_interface.reset()
    prev_gripper_action = None

    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose", 
        use_relative_mode=True, 
        ik_method="dls"
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=env.num_envs, device=env.device)

    print("Teleoperation started. Press 'R' to reset the environment.")
    robot = env.unwrapped.scene["robot"]
    # simulate environment
    while simulation_app.is_running():
        try:
            # run everything in inference mode
            with torch.enable_grad():
                # get device command
                action = teleop_interface.advance()
                actions = action.repeat(env.num_envs, 1).to(env.device)
                q_dot_des, q_des = get_desired_vel(env, actions, robot, ik_controller)
                joint_pos = robot.data.joint_pos[0, 0:7].unsqueeze(0)
               # print(f"joint pos : {joint_pos}")
                #print(f"q_doit  {q_dot_des}")
                safety_val_t0, joint_vels_t0 = joint_apf.get_joint_vals(joint_pos, q_dot_des, 0.009)
                safety_val = safety_val_t0[0].cpu().squeeze().tolist()
                # ---------- state classification with hysteresis ----------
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
                # Only apply teleop commands when active
                
                # Assemble and print dashboard state block
                dashboard_data = {
                    "action": actions[0],
                    "q_des": q_des[0],
                    "q_dot": q_dot_des[0],
                    "joint_pos": joint_pos,
                    "status": robot_state,
                    "safety_val": safety_val,
                    "joint_vals": joint_vels_t0[0],
                    
                }
                print_live_dashboard(dashboard_data)
                if teleoperation_active:
                    # process actions
                    
                    #print(f"Action: {actions}")
                    # if torch.any(torch.abs(actions) > 0.001):
                    #     print(f"Non-zero action commanded: {actions}")
                    obs, reward, terminated, truncated, info = env.step(actions)
                    policy_obs = obs['policy']
                    # apply actions (relative as intended by the environment)
                    # print(f"gripper actions: {actions[:,-1]}")
                    #ee_pos = policy_obs['eef_pos']      # (N, 3)
                    #ee_quat = policy_obs['eef_quat']    # (N, 4)
                   # print(f"EE Pos: {ee_pos}, EE Quat: {ee_quat}")
                    #object_pos = policy_obs['object_position']

                    #print(f"EE Pos: {ee_pos}, EE Quat: {ee_quat}, \nOb Pos: {object_pos}")
                    
                    ##obj_pos_root = policy_obs["object_position"][0]  # Shape: (3,)
                    #eef_pos_raw = policy_obs["eef_pos"][0]          # Shape: (3,)

                    # Fetch robot base position relative to environment origin for comparison
                    #robot_base_pos_w = env.scene["robot"].data.root_pos_w[0] - env.scene.env_origins[0, 0:3]

                    # Compute EE position transformed into Robot Root frame
                    # Note: If robot base quaternion isn't rotated (identity), simple subtraction works:
                    #eef_pos_root = eef_pos_raw - robot_base_pos_w

                    # Compute relative vector (Distance between EE fingertip and Object)
                   # rel_delta = obj_pos_root - eef_pos_root

                    # print("\n" + "=" * 60)
                    # print(f"[DEBUG FRAME CHECK]")
                    # print(f"  Robot Base (Env Frame):   {robot_base_pos_w.cpu().numpy().round(4)}")
                    # print(f"  EE Pos (Raw Env Frame):   {eef_pos_raw.cpu().numpy().round(4)}")
                    # print(f"  EE Pos (Robot Root Frame):{eef_pos_root.cpu().numpy().round(4)}")
                    # print(f"  Obj Pos (Robot Root Frame):{obj_pos_root.cpu().numpy().round(4)}")
                    # print(f"  --------------------------------------------------------")
                    # print(f"  Delta (Obj - EEF in Root):{rel_delta.cpu().numpy().round(4)}")
                    # print(f"  Euclidean Distance:       {torch.norm(rel_delta).item():.4f} m")
                    # print("=" * 60 + "\n")
                    # gripper = actions[:, -1:]
                    # absolute_action = torch.cat([ee_pos, ee_quat, gripper], dim=-1)
                   # print(f"joint positions: {policy_obs['joint_pos']}, gripper pos {policy_obs['eef_pos']}, gripper quat {policy_obs['eef_quat']}")
                    #env.step(actions)
                else:
                    env.sim.render()

                if should_reset_recording_instance:
                    env.reset()
                    should_reset_recording_instance = False
                    print("Environment reset complete")
        except Exception as e:
            import traceback
            omni.log.error(f"Error during simulation step: {e}\n{traceback.format_exc()}")
            break

    # close the simulator
    env.close()
        
    env.close()
    print("Environment closed")

def process_action(action):
    ## handler that will spit out ROS2 commands 

    print(f"Teleop Actions : {action}")


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
