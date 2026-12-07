"""Move the Franka through a list of absolute joint positions, with a velocity limit."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-Reach-Franka-v0")
parser.add_argument("--tol", type=float, default=0.01, help="Joint error tolerance [rad] to count a waypoint as reached.")
parser.add_argument("--hold_steps", type=int, default=30, help="Steps to hold at each waypoint.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# --- everything else must be imported after the app is launched ---
import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the tasks)
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG

# Absolute joint positions (rad), visited in order
WAYPOINTS = [
    [-0.13743377816351218, -0.5749181416624936, 0.0819944231651873, -1.49696418198368, -0.008074455948339568, 0.8040668631659613, 0.7686585235761272],
    [-1.743650449039492, -0.7486180810175443, 0.22241080045281791, -1.5211490588941072, 0.005688086230194893, 0.7976024832725525, 0.6795741435431754] ,  
    [-1.7285189013062858, -1.2744280272868642, 0.18960489550808016, -2.6532256667884626, 0.1529083159873238, 1.3535750827259487, 0.6962508853450418],
    [-1.9410520033418084, -1.3629693503796398, 0.10535519492312481, -2.676664989002964, 0.1223482074176301, 1.3162604484028286, 2.0521033040848042],
    # add more waypoints here...
    [-0.13743377816351218, -0.5749181416624936, 0.0819944231651873, -1.49696418198368, -0.008074455948339568, 0.8040668631659613, 0.7686585235761272],
    [-1.743650449039492, -0.7486180810175443, 0.22241080045281791, -1.5211490588941072, 0.005688086230194893, 0.7976024832725525, 0.6795741435431754] ,  
    [-1.7285189013062858, -1.2744280272868642, 0.18960489550808016, -2.6532256667884626, 0.1529083159873238, 1.3535750827259487, 0.6962508853450418],
    [-1.9410520033418084, -1.3629693503796398, 0.10535519492312481, -2.676664989002964, 0.1223482074176301, 1.3162604484028286, 2.0521033040848042],
]

ACTION_SCALE = 0.5  # must match JointPositionActionCfg(scale=...) in your env cfg


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    
    env_cfg.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.terminations.time_out = None
    env_cfg.terminations.time_out = None  # don't reset after the episode length
   # env_cfg.scene.robot.spawn.rigid_props.disable_gravity = True
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()
    
    base = env.unwrapped
    robot = base.scene["robot"]
    joint_ids, _ = robot.find_joints("panda_joint.*")
    default_q = robot.data.default_joint_pos[:, joint_ids]  # (1, 7)

    QDOT_MAX = torch.tensor([2.175, 2.175, 2.175, 2.175, 2.610, 2.610, 2.610], device=base.device) * 0.25
    max_step = QDOT_MAX * base.step_dt  # max change in setpoint per env step [rad]

    waypoints = torch.tensor(WAYPOINTS, dtype=torch.float32, device=base.device)

    # Start the setpoint from where the robot currently is
    setpoint = robot.data.joint_pos[:, joint_ids].clone()

    for i, target in enumerate(waypoints):
        target = target.unsqueeze(0)  # (1, 7)
        print(f"[INFO] Moving to waypoint {i}")
        hold = 0
        while simulation_app.is_running():
            # rate-limit the setpoint toward the target
            delta = torch.clamp(target - setpoint, -max_step, max_step)
            setpoint = setpoint + delta

            # absolute position -> env action
            GRIPPER_CMD = 1.0  # dummy gripper command, held constant for the whole motion

            # inside the loop
            action = (setpoint - default_q) / ACTION_SCALE                     # (1, 7)
            #gripper_action = torch.full((1, 1), GRIPPER_CMD, device=base.device)   # (1, 1)
            #action = torch.cat([arm_action, gripper_action], dim=-1)               # (1, 8)
            env.step(action)

            err = (robot.data.joint_pos[:, joint_ids] - target).abs().max()
            print(f"[DEBUG] Current q : {robot.data.joint_pos[:, joint_ids]}]")
            print(f"[DEBUG] Target q : {target}")
            print(f"[DEBUG] Position error : {err}")
            if err < args.tol:
                hold += 1
                if hold >= args.hold_steps:
                    break
            else:
                hold = 0

    print("[INFO] Done.")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()