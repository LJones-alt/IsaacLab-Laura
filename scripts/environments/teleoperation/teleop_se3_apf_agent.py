# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run a keyboard teleoperation with Isaac Lab manipulation environments and APF safety."""

"""Launch Isaac Sim Simulator first."""


"""SlowDown METHOD for APF implementation"""

#from source.isaaclab_mimic.isaaclab_mimic.envs import franka_stack_ik_rel_blueprint_mimic_env_cfg

from numpy.lib import nanfunctions
from enum import Enum
from PIL import ImageSequence
from six.moves import urllib_robotparser
import argparse
from collections.abc import Callable
import os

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
#from source.isaaclab.isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.safety.safety_barrier import JP_APF#
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
import sys
from isaaclab.utils.math import matrix_from_quat, quat_inv

class Status(Enum):
    OK = 0,
    RISK = 1,
    RECOVERY = 2

H_OK       = 0.05   # safety_val above this -> OK
H_RISK      = 0.01    # safety_val below this -> RECOVERY
H_EXIT_REC = 0.01   # hysteresis: must climb above this to leave RECOVERY
H_STOP = 0.0
K_REC, V_REC_MIN, V_REC_MAX = 5.0, 0.1, 0.5

def jacobian_base_frame(robot, body_name="panda_hand"):
    """Jacobian of body_name for the 7 arm joints, expressed in the robot base frame, (N, 6, 7).
    Same convention as the env's DifferentialInverseKinematicsAction."""
    body_id = robot.find_bodies(body_name)[0][0]
    jac_idx = body_id - 1 if robot.is_fixed_base else body_id     # fixed base: PhysX omits the root link
    jac = robot.root_physx_view.get_jacobians()[:, jac_idx, :, 0:7].clone()
    R = matrix_from_quat(quat_inv(robot.data.root_quat_w))        # world -> base
    jac[:, :3] = torch.bmm(R, jac[:, :3])
    jac[:, 3:] = torch.bmm(R, jac[:, 3:])
    return jac

def equivalent_ik_action(robot, q_target_safe, gripper_cmd, scale=0.5, lambda_val=0.01):
    """Raw (N, 7) action the env's diff-IK term would need to produce q_target_safe.
    q_target_safe: (N, 7); gripper_cmd: (N,). Also returns the part of the joint delta
    that no end-effector command can reproduce."""
    q_curr = robot.data.joint_pos[:, 0:7]
    dq = (q_target_safe - q_curr).unsqueeze(-1)                   # (N, 7, 1)
    J = jacobian_base_frame(robot)                                # (N, 6, 7)
    Jdq = J @ dq                                                  # [dpos, rotvec] in base frame
    JJt = J @ J.transpose(1, 2)
    JJt_inv_Jdq = torch.linalg.solve(JJt, Jdq)
    e = Jdq + lambda_val**2 * JJt_inv_Jdq                         # undo the DLS damping
    residual = (dq - J.transpose(1, 2) @ JJt_inv_Jdq).squeeze(-1) # null-space component of dq
    action = torch.cat([e.squeeze(-1) / scale, gripper_cmd.unsqueeze(-1)], dim=-1)
    return action, residual

def draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=(1.0, 1.0, 0.0, 1.0)):
    """Draws a wireframe box representing the APF boundaries."""
    # Define the 8 corners of the box
    corners = [
        [x_min, y_min, z_min], [x_max, y_min, z_min],
        [x_max, y_max, z_min], [x_min, y_max, z_min],
        [x_min, y_min, z_max], [x_max, y_min, z_max],
        [x_max, y_max, z_max], [x_min, y_max, z_max]
    ]
    
    # Define the 12 edges (pairs of corner indices)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0), # Bottom square
        (4, 5), (5, 6), (6, 7), (7, 4), # Top square
        (0, 4), (1, 5), (2, 6), (3, 7)  # Vertical pillars
    ]
    
    point_list_1 = []
    point_list_2 = []
    for start, end in edges:
        point_list_1.append(corners[start])
        point_list_2.append(corners[end])
        
    # Draw lines (Color is RGBA: red)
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
    delta_pose = actions[:, 0:6] *0.5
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
   # print(f"[DEBUG] Commanded Joint Velocities: {commanded_joint_vel}")    

def print_live_dashboard(data, first_run=[True]):
    """Overwrites a fixed multi-line block in the terminal using ANSI escape codes."""
    lines = [
        "==================== ROBOT TELEOP & SAFETY DASHBOARD ====================",
        #f" [Teleop Actions]   : {data['action'].detach().cpu().numpy().round(2)}",
        f" [Safety Status]    : {data['status'].name} (Val: {data['safety_val']:.4f})",
        f" [Desired q]        : {data['q_des'].detach().cpu().numpy().round(3)}",
        f" [Current q]  : {data['q_curr'].detach().cpu().numpy().round(3)}",
        f" [Desired q_dot]    : {data['q_dot'].detach().cpu().numpy().round(3)}",
        f" [Mod q_dot] : {data['modified_q_dot'].detach().cpu().numpy().round(3)}",
        f" [velocity scale] : {data['scale']}",
        f" [gradients]    : {data['grads'].detach().cpu().numpy().round(3)}",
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
    Run keyboard teleoperation with Isaac Lab manipulation environment and APF safety.
    """
    # parse configuration
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.env_name = args_cli.task
    # modify configuration
    env_cfg.terminations.time_out = None
    if "Lift" in args_cli.task or "Cube" in args_cli.task:
        # set the resampling time range to large number to avoid resampling
        if hasattr(env_cfg.commands, "object_pose"):
            env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)
        # add termination condition for reaching the goal otherwise the environment won't reset
        # env_cfg.terminations.object_reached_goal = DoneTerm(func=mdp.object_reached_goal)

    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose", 
        use_relative_mode=True, 
        ik_method="dls"
    )
    ik_controller = DifferentialIKController(ik_cfg, num_envs=env.num_envs, device=env.device)
    print(f"[INFO] Made Controller ")
    # get obstacle positions from environment
    # no hazards
    hazards = [
        Hazard(x=0, y=0, z=0, r=0, name='obstacle1')
    ]

    # Define walls
    x_min=-0.2
    x_max=0.40
    y_min=-0.73
    y_max=0.73 
    z_min=0.0 
    z_max=0.9

    QDOT_MAX = torch.tensor([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610], device=env.device) * 0.5
    retrain = args_cli.retrain
    # Initialize APF
    test_obst = [0.0, 0.0, 0.0, 0.0]
    joint_apf=JP_APF(device=torch.device("cuda:0"),obst=test_obst)
    joint_apf.model.eval()    
    
    field_influence = 0.1 # how much the field repels the robot
    robot_state = Status.OK

   
    # Initialize debug draw interface and draw walls
    draw_interface = _debug_draw.acquire_debug_draw_interface()
    draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max )

    # Flags for controlling teleoperation flow
    should_reset_recording_instance = False
    teleoperation_active = True

    # Callback handlers
    def reset_recording_instance() -> None:
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True
        print("Reset triggered")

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

    # Create teleop device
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

    # Add callbacks
    for key, callback in teleoperation_callbacks.items():
        try:
            teleop_interface.add_callback(key, callback)
        except Exception as e:
            omni.log.warn(f"Failed to add callback for key {key}: {e}")

    print(f"Using teleop device: {teleop_interface}")

    # reset environment
    env.reset()
    teleop_interface.reset()

    print("Teleoperation started. Press 'R' to reset the environment.")
    if args_cli.real_robot:
        bridge = BridgeClient()
    prev_gripper_action = None
    safety_val = 0.1 # init safety in safe state
    
    held_q_target = None # hold the last known safe q
    robot = env.unwrapped.scene["robot"]

    joint_ids, _ = robot.find_joints(["panda_joint.*"])
    gripper_joint_ids, _ = robot.find_joints(["panda_finger_joint1", "panda_finger_joint2"])
    lim = robot.data.joint_pos_limits[0, :7]       # hard limits, (7, 2)
    EPS = 0.05                                     # rad of margin from the hard limit
    lo, hi = lim[:, 0] + EPS, lim[:, 1] - EPS
    
    # simulate environment
    while simulation_app.is_running():
        try:
            with torch.enable_grad():
                # get device command
                
                action = teleop_interface.advance()
                actions = action.repeat(env.num_envs, 1).to(env.device)
                
                teleop_active_input = torch.any(torch.abs(actions[:, 0:6]) > 1e-4)
                # use teleop action if active, otherwise 0 action
                if teleop_active_input:# process actions
                    q_dot_des, q_des = get_desired_vel(env, actions, robot, ik_controller)
                    held_q_target = q_des
                else:# dont process actions
                    
                    q_dot_des = torch.zeros((env.num_envs, 7), device=env.device)
                    if held_q_target is None:
                        held_q_target = robot.data.joint_pos[:, 0:7].clone() 
                    q_des = held_q_target

                # get current joint position and velocity
                q_curr = robot.data.joint_pos[0, 0:7]
                q_dot_curr = robot.data.joint_vel[0,0:7]
                
                safety_val_des , joint_vels_des=joint_apf.get_joint_vals(q_des, q_dot_des, 0.009)
                
                safety_val_des =safety_val_des[0].cpu().squeeze().tolist()
                
                safety_val_curr, joint_vels_curr = joint_apf.get_joint_vals(q_curr.unsqueeze(0), q_dot_curr.unsqueeze(0), 0.009)
                safety_val_curr =safety_val_curr[0].cpu().squeeze().tolist()
                
                
                if robot_state == Status.RECOVERY and safety_val_curr < H_EXIT_REC:
                    pass     
                elif safety_val_curr >=H_OK:
                    robot_state = Status.OK
                elif safety_val_curr >= H_RISK:
                    robot_state = Status.RISK
                else:
                    robot_state = Status.RECOVERY
                 #draw box colours
                wall_color = {Status.OK: (0.,1.,0.,1.), Status.RISK: (1.,1.,0.,1.), Status.RECOVERY: (1.,0.,0.,1.)}[robot_state]
                draw_interface.clear_lines()
                draw_walls(draw_interface, x_min, x_max, y_min, y_max, z_min, z_max, colour=wall_color)
                
                # for ros2 bridge : 
                obs_dict = env.observation_manager.compute_group("policy")
                eef_pos = obs_dict['eef_pos']      # (N, 3)
                eef_quat = obs_dict['eef_quat'] 
                abs_pos = eef_pos + actions[:, 0:3]
                abs_quat_ros = torch.cat([eef_quat[:, 1:], eef_quat[:, 0:1]], dim=-1)
                abs_pose_bridge = torch.cat([abs_pos, abs_quat_ros], dim=-1)
                if args_cli.real_robot:
                    if bridge is not None:
                    # only send new pose every 5
                        bridge.publish_joints(obs_dict['abs_joint_pos'][0])
               
                    # print(f"Grippper pos  : {curr_gripper}, left {curr_gripper[0,0]}")
                    # print(f"Gripper action: {actions[0,-1]}")
                    if actions[0,-1] >0:
                        # if action is open
                        gripper_action = 1
                        if gripper_action != prev_gripper_action:
                            #print(f"DEBUG: Triggering Open Gripper ")
                            bridge.open_gripper()
                    else:
                        gripper_action =-1
                        if gripper_action!=prev_gripper_action:
                            #print(f"DEBUG: Triggering Close Gripper ")
                            bridge.close_gripper()   
                    prev_gripper_action = gripper_action
                scale = 1.0 
                grad = joint_vels_des[0].flatten() #get the joint contributions
                grad_norm = grad.norm()
                grad_dir = grad / grad_norm if grad_norm > 1e-6 else torch.zeros_like(grad)
                #apply actions
                match robot_state:
                    case Status.OK:
                        modified_q_dot_des = q_dot_des
                    case Status.RISK:
                        if safety_val_des > safety_val_curr:
                            modified_q_dot_des = q_dot_des
                        # linear scale to slow down towards error
                        else : 
                            scale = min(max((safety_val_des - H_RISK) / (H_OK - H_RISK), 0.0), 1.0)
                            modified_q_dot_des = q_dot_des * scale

                    case Status.RECOVERY:
                        depth = max(H_RISK - safety_val_des, 0.0)
                        v_rec = min(max(K_REC * depth, V_REC_MIN), V_REC_MAX)
                        tang = q_dot_des[0] - torch.dot(q_dot_des[0], grad_dir) * grad_dir
                        qd = tang + grad_dir * v_rec
                        # cap the norm, keeping direction
                        n = qd.norm()
                        if n > V_REC_MAX:
                            qd = qd * (V_REC_MAX / n)
                        modified_q_dot_des = qd.unsqueeze(0)
                
                dt = env.physics_dt
                

                modified_q_dot_des = torch.clamp(modified_q_dot_des, -QDOT_MAX, QDOT_MAX)
                
                q_target_safe = q_curr.unsqueeze(0) + modified_q_dot_des * dt
                q_target_safe = torch.clamp(q_target_safe, lo, hi)
                 
                # Step environment
                joint_ids, _ = robot.find_joints(["panda_joint.*"])
                robot.set_joint_position_target(q_target_safe, joint_ids=joint_ids)
                robot.set_joint_velocity_target(modified_q_dot_des, joint_ids=joint_ids)
                gripper_teleop_val = actions[:, -1]
                gripper_target_pos = torch.where(
                    gripper_teleop_val > 0.0,
                    torch.tensor(0.04, device=env.device),
                    torch.tensor(0.0, device=env.device)
                ).repeat(env.num_envs, 1)
                gripper_targets = gripper_target_pos.repeat(1, 2)
                robot.set_joint_position_target(gripper_targets, joint_ids=gripper_joint_ids)
                robot.write_data_to_sim()
                ik_action, null_res = equivalent_ik_action(robot, q_target_safe, actions[:, -1])
                
                debug_data = {
                    "action": actions[0],
                    "safety_val" : safety_val_des,
                    "q_des": q_target_safe,
                    "q_curr": q_curr,
                    "q_dot": q_dot_des[0],
                    "modified_q_dot" : modified_q_dot_des[0],
                    "scale" : scale,
                    "grads": joint_vels_des[0],
                    "status": robot_state,
                    "ik_action" : ik_action[0],
                    "null_res" : null_res[0],
                }        
                #print_live_dashboard(debug_data)
                print(
                "==================== ROBOT TELEOP & SAFETY DASHBOARD ==================== \n",
                #f" [Teleop Actions]   : {data['action'].detach().cpu().numpy().round(2)}",
                f" [Safety Status]    : {debug_data['status'].name} (Val: {debug_data['safety_val']:.4f})\n",
                f" [Desired q]        : {debug_data['q_des'].detach().cpu().numpy().round(3)}\n",
                f" [Current q]  : {debug_data['q_curr'].detach().cpu().numpy().round(3)}\n",
                f" [Desired q_dot]    : {debug_data['q_dot'].detach().cpu().numpy().round(3)}\n",
                f" [Mod q_dot] : {debug_data['modified_q_dot'].detach().cpu().numpy().round(3)}\n",
                f" [velocity scale] : {debug_data['scale']}\n",
                f" [gradients]    : {debug_data['grads'].detach().cpu().numpy().round(3)}\n",
                f" [Equiv. IK action] : {debug_data['ik_action'].detach().cpu().numpy().round(3)}\n",
                f" [Null residual]    : {debug_data['null_res'].norm():.4f}\n",
                "=========================================================================\n")


                env.sim.step(render=True)
                env.scene.update(dt=env.physics_dt)
                
                if args_cli.real_robot:
                    # only sleep if we are really sending on ROS2
                    time.sleep(0.02)
              
                # time.sleep(0.2)
                # else:
                #     env.sim.render()

                if should_reset_recording_instance:
                    env.reset()
                    should_reset_recording_instance = False
        except Exception as e:
            omni.log.error(f"Error during simulation step: {e}")
            break

    # close the simulator
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
