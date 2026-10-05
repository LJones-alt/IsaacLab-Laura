# Adapted from your robomimic diffusion-policy eval script.
# Runs closed-loop rollouts against a GR00T PolicyServer (gr00t/eval/run_gr00t_server.py)
# started separately on the GPU machine.

"""Launch Isaac Sim Simulator first."""
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate GR00T policy in Isaac Lab environment.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--host", type=str, default="127.0.0.1", help="GR00T PolicyServer host.")
parser.add_argument("--port", type=int, default=5555, help="GR00T PolicyServer port.")
parser.add_argument("--horizon", type=int, default=1000, help="Step horizon of each rollout.")
parser.add_argument("--num_rollouts", type=int, default=10, help="Number of rollouts.")
parser.add_argument("--seed", type=int, default=101, help="Random seed.")
parser.add_argument("--execution_horizon", type=int, default=16,
                     help="Predicted-chunk steps to execute before re-querying the server. Must match how the model was trained/evaluated (16 in your franka_config.py).")
parser.add_argument("--task_description", type=str,
                     default="Pick up the cube and place it on the scale")
parser.add_argument("--log_file", type=str, default="docs/gr00t_rollout_analysis.txt")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""
import numpy as np
import random
import torch
from scipy.spatial.transform import Rotation

from isaaclab_tasks.utils import parse_env_cfg
import gymnasium as gym

from gr00t_client.server_client import PolicyClient


def build_gr00t_obs(obs_dict, task_description):
    """Build the observation dict GR00T's PolicyClient expects, matching
    EXACTLY how hdf5_to_lerobot.py built observation.state during training:
    state = [eef_pos(3), eef_rotvec(3), gripper_pos(2)]  (8-dim)
    where eef_rotvec comes from eef_quat AFTER swapping wxyz -> xyzw.
    This swap is not optional -- skipping it reintroduces the exact
    proprioception bug the training data had before the fix.
    """
    policy_obs = obs_dict["policy"]

    eef_pos = policy_obs["eef_pos"].detach().cpu().numpy().reshape(-1)  # (3,)
    eef_quat = policy_obs["eef_quat"].detach().cpu().numpy().reshape(-1)  # (4,) -- wxyz, per IsaacLab convention confirmed during training data verification
    gripper_pos = policy_obs["gripper_pos"].detach().cpu().numpy().reshape(-1)  # (2,)

    eef_quat_xyzw = eef_quat[[1, 2, 3, 0]]
    eef_rotvec = Rotation.from_quat(eef_quat_xyzw).as_rotvec()  # (3,)

    single_arm_state = np.concatenate([eef_pos, eef_rotvec]).astype(np.float32)  # (6,)
    gripper_state = gripper_pos.astype(np.float32)  # (2,)

    def to_video(img_tensor):
        arr = img_tensor.detach().cpu().numpy()
        if arr.ndim == 4:  # (1, H, W, C) -> (H, W, C)
            arr = arr[0]
        if arr.shape[-1] == 4:  # drop alpha if RGBA
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        return arr[None, ...]  # add T=1 dimension

    # Per-modality arrays with T=1 (delta_indices=[0] in franka_config.py):
    #   video: (T, H, W, C) uint8    state: (T, D) float32
    obs = {
        "video.table_cam": to_video(policy_obs["table_cam"]),
        "video.wrist_cam": to_video(policy_obs["wrist_cam"]),
        "state.single_arm": single_arm_state[None, :],  # (1, 6)
        "state.gripper": gripper_state[None, :],        # (1, 2)
    }
    # Server's check_observation wants a nested dict grouped by modality type
    # (matching the top-level groups printed in `Current modality config:` --
    # video / state / language), not flattened "video.table_cam" keys. Each
    # leaf array gets a batch dim prepended: (B=1, T, ...).
    obs = {
        "video": {
            "table_cam": to_video(policy_obs["table_cam"])[None, ...],
            "wrist_cam": to_video(policy_obs["wrist_cam"])[None, ...],
        },
        "state": {
            "single_arm": single_arm_state[None, None, :],  # (1, 1, 6)
            "gripper": gripper_state[None, None, :],        # (1, 1, 2)
        },
        "language": {
            "annotation.human.task_description": [[task_description]],
        },
    }

    print(f"[DEBUG] state obs : {obs['state']}")
    return obs


def rollout(policy, env, success_term, horizon, execution_horizon, task_description, device):
    obs_dict, _ = env.reset()
    action_queue = []
    printed_once = False

    for i in range(horizon):
        if len(action_queue) == 0:
            obs = build_gr00t_obs(obs_dict, task_description)
            action_chunk, _ = policy.get_action(obs)
            if not printed_once:
                print({k: getattr(v, "shape", type(v)) for k, v in action_chunk.items()})
                printed_once = True
            # Per open_loop_eval.py's parse_action_gr00t: the server returns keys
            # WITHOUT an "action." prefix, each shaped (B=1, T=16, D). Take [0] to
            # unbatch, then concat arm (6) + gripper (1) into the 7-dim env action.
            arm = np.atleast_2d(action_chunk["single_arm"][0])   # (16, 6)
            grip = np.atleast_2d(action_chunk["gripper"][0])     # (16, 1)
            n = min(execution_horizon, arm.shape[0])
            for t in range(n):
                action_queue.append(np.concatenate([arm[t], grip[t]]))

        action = action_queue.pop(0)
        print(f"[DEBUG] action :{action}")
        action_t = torch.tensor(action, dtype=torch.float32, device=device).view(1, -1)

        obs_dict, _, terminated, truncated, info = env.step(action_t)

        is_success = bool(success_term.func(env, **success_term.params)[0])
        is_terminated = bool(terminated.item() if hasattr(terminated, "item") else terminated)
        is_truncated = bool(truncated.item() if hasattr(truncated, "item") else truncated)

        if is_success:
            return True, "finished"
        elif is_terminated:
            return False, "terminated"
        elif is_truncated or (i == horizon - 1):
            return False, "timeout"

    return False, "idk"


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1,
                             use_fabric=not args_cli.disable_fabric)
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None
    success_term = env_cfg.terminations.success
    env_cfg.terminations.success = None

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    random.seed(args_cli.seed)
    env.seed(args_cli.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    policy = PolicyClient(host=args_cli.host, port=args_cli.port)
    print(f"[INFO] Connected to GR00T PolicyServer at {args_cli.host}:{args_cli.port}")
    print("[INFO] Server's actual modality config:")
    print(policy.get_modality_config())

    with open(args_cli.log_file, "w") as f:
        f.write("Trial\tSuccess\tReason\n")

    results = []
    for trial in range(args_cli.num_rollouts):
        print(f"[INFO] Starting trial {trial}")
        success, reason = rollout(
            policy, env, success_term, args_cli.horizon, args_cli.execution_horizon,
            args_cli.task_description, device,
        )
        results.append(success)
        with open(args_cli.log_file, "a") as f:
            f.write(f"{trial}\t{success}\t{reason}\n")
        print(f"[INFO] Trial {trial}: {'Success' if success else 'Failed'}: {reason}")

    print(f"\nSuccessful trials: {results.count(True)}, out of {len(results)}")
    print(f"Success rate: {results.count(True) / len(results):.2%}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()