# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Replay demonstrations in Isaac Lab with the GR00T policy in SHADOW MODE, plus optional HANDOFF.

Modes
-----
* --handoff_step -1 (default): pure shadow mode. The recorded dataset actions drive the robot.
  Every --chunk steps the live sim observations are sent to the GR00T PolicyServer and the predicted
  chunk is compared with the dataset actions. The policy output is never executed.
* --handoff_step K (K >= 0): the dataset actions drive the robot until step K (rounded down to a
  multiple of --chunk), then the POLICY drives it (chunks of --chunk actions, closed loop) for the rest
  of the episode plus --extra_steps. K = 0 means: full closed-loop policy rollout, but starting from the
  demo's exact initial state (same object pose) instead of a randomized env.reset().

In both modes it logs the drift between the robot joints and the demo joints (if the HDF5 has recorded
states) and whether the task success term fires.
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Replay demonstrations with GR00T shadow-mode / handoff.")
parser.add_argument("--task", type=str, default=None, help="Force to use the specified task.")
parser.add_argument(
    "--select_episodes",
    type=int,
    nargs="+",
    default=[],
    help="A list of episode indices to be replayed. Keep empty to replay all in the dataset file.",
)
parser.add_argument("--dataset_file", type=str, default="datasets/dataset.hdf5", help="Dataset file to be replayed.")
# --- shadow-mode / handoff arguments ---
parser.add_argument("--host", type=str, default="127.0.0.1", help="GR00T PolicyServer host.")
parser.add_argument("--port", type=int, default=5555, help="GR00T PolicyServer port.")
parser.add_argument(
    "--task_description",
    type=str,
    default="Pick up the cube and place it on the scale",
    help="Language prompt. Must match the string in the dataset's meta/tasks.jsonl.",
)
parser.add_argument("--chunk", type=int, default=16, help="Query the policy every N steps.")
parser.add_argument(
    "--handoff_step",
    type=int,
    default=-1,
    help="-1: shadow only. K>=0: policy drives from step K on (0 = whole episode from the demo's initial state).",
)
parser.add_argument(
    "--extra_steps", type=int, default=150, help="Steps to keep running past the demo length when the policy drives."
)
parser.add_argument(
    "--save_image_steps",
    type=int,
    nargs="*",
    default=[0, 100],
    help="Steps at which sim camera images are saved (side by side with dataset images if they were recorded).",
)
parser.add_argument("--out_dir", type=str, default="shadow_out", help="Where images / results are written.")
#parser.add_argument("--verbose", action="store_true", default=False, help="Print joint pos + action every step.")

# append AppLauncher cli args (use --enable_cameras)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch the simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import os
import torch

from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.utils.datasets import HDF5DatasetFileHandler

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg#
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", )))
from scripts.imitation_learning.robomimic.gr00t_client.server_client import PolicyClient

is_paused = False


def play_cb():
    global is_paused
    is_paused = False


def pause_cb():
    global is_paused
    is_paused = True


# ----------------------------------------------------------------------------------------------
# Observation building (same layout as the closed-loop eval script)
# ----------------------------------------------------------------------------------------------
def to_video_hwc(img_tensor):
    """Camera tensor -> (H, W, 3) uint8, using the same logic as the eval script."""
    arr = img_tensor.detach().cpu().numpy()
    if arr.ndim == 4:  # (1, H, W, C) -> (H, W, C)
        arr = arr[0]
    if arr.shape[-1] == 4:  # drop alpha
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def build_gr00t_obs(obs_dict, task_description):
    """arm state = joint_pos_rel[:7], gripper state = joint_pos_rel[7:9] (matches training state)."""
    policy_obs = obs_dict["policy"]
    jp = policy_obs["joint_pos"].detach().cpu().numpy().reshape(-1).astype(np.float32)  # (9,)
    single_arm_state = jp[:7]
    gripper_state = jp[7:9]

    table = to_video_hwc(policy_obs["table_cam"])
    wrist = to_video_hwc(policy_obs["wrist_cam"])

    obs = {
        "video": {
            "table_cam": table[None, None, ...],  # (B=1, T=1, H, W, C)
            "wrist_cam": wrist[None, None, ...],
        },
        "state": {
            "single_arm": single_arm_state[None, None, :],  # (1, 1, 7)
            "gripper": gripper_state[None, None, :],  # (1, 1, 2)
        },
        "language": {
            "annotation.human.task_description": [[task_description]],
        },
    }
    return obs, table, wrist


def query_policy(policy, obs):
    chunk, _ = policy.get_action(obs)
    arm = np.atleast_2d(chunk["single_arm"][0])  # (T, 7)
    grip = np.atleast_2d(chunk["gripper"][0])  # (T, 1)
    return arm, grip


# ----------------------------------------------------------------------------------------------
# Dataset helpers (only work if the recorder stored the corresponding data in the HDF5 file)
# ----------------------------------------------------------------------------------------------
def dataset_image(episode_data, key, t):
    try:
        return to_video_hwc(episode_data.data["obs"][key][t])
    except Exception:
        return None


def demo_joint_positions(episode_data):
    """(T, 7) absolute demo arm joint positions from the recorded states, or None."""
    try:
        q = episode_data.data["states"]["articulation"]["robot"]["joint_position"]
        return q.detach().cpu().numpy()[:, :7]
    except Exception:
        return None


def save_comparison(path, rows):
    """rows: list of (sim_img, dataset_img_or_None). Saves a grid, sim on the left, dataset on the right."""
    try:
        from PIL import Image
    except ImportError:
        print("[WARN] PIL not available, skipping image save")
        return
    lines = []
    for sim_img, ds_img in rows:
        if ds_img is None:
            ds_img = np.zeros_like(sim_img)
        if ds_img.shape != sim_img.shape:
            ds_img = np.array(Image.fromarray(ds_img).resize((sim_img.shape[1], sim_img.shape[0])))
        lines.append(np.concatenate([sim_img, ds_img], axis=1))
    Image.fromarray(np.concatenate(lines, axis=0)).save(path)


def img_stats(name, img):
    return f"{name}: mean RGB={img.reshape(-1, 3).mean(0).round(1).tolist()} min={img.min()} max={img.max()}"


# ----------------------------------------------------------------------------------------------
def main():
    """Replay episodes loaded from a file, querying GR00T in shadow mode (and optionally handing over control)."""
    global is_paused

    if not os.path.exists(args_cli.dataset_file):
        raise FileNotFoundError(f"The dataset file {args_cli.dataset_file} does not exist.")
    dataset_file_handler = HDF5DatasetFileHandler()
    dataset_file_handler.open(args_cli.dataset_file)
    env_name = dataset_file_handler.get_env_name()
    episode_count = dataset_file_handler.get_num_episodes()
    if episode_count == 0:
        print("No episodes found in the dataset.")
        exit()

    episode_indices = args_cli.select_episodes or list(range(episode_count))
    episode_indices = [i for i in episode_indices if i < episode_count]

    if args_cli.task is not None:
        env_name = args_cli.task.split(":")[-1]
    if env_name is None:
        raise ValueError("Task/env name was not specified nor found in the dataset.")

    env_cfg = parse_env_cfg(env_name, device=args_cli.device, num_envs=1)
    env_cfg.observations.policy.concatenate_terms = False  # keep per-term dict (images + joint_pos)
    env_cfg.recorders = {}
    # keep the success term (if any) so we can report it, but disable all terminations / resets
    success_term = getattr(env_cfg.terminations, "success", None)
    env_cfg.terminations = {}

    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    teleop_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.1, rot_sensitivity=0.1))
    teleop_interface.add_callback("N", play_cb)
    teleop_interface.add_callback("B", pause_cb)
    print('Press "B" to pause and "N" to resume the replayed actions.')

    policy = PolicyClient(host=args_cli.host, port=args_cli.port)
    print(f"[INFO] Connected to GR00T PolicyServer at {args_cli.host}:{args_cli.port}")

    os.makedirs(args_cli.out_dir, exist_ok=True)

    env.reset()
    teleop_interface.reset()

    chunk_len = args_cli.chunk
    handoff = args_cli.handoff_step
    if handoff >= 0:
        handoff = (handoff // chunk_len) * chunk_len
        print(f"[INFO] HANDOFF: dataset actions until step {handoff}, then the policy drives.")
    else:
        print("[INFO] SHADOW only: dataset actions drive the robot, policy output is not executed.")

    episode_names = list(dataset_file_handler.get_episode_names())
    all_errs = []  # (episode, t, per-joint MAE (7,), first-half, second-half, grip agreement)
    episode_results = []  # (episode, first_success_step or None, final drift)

    with torch.inference_mode():
        for ep_idx in episode_indices:
            if not (simulation_app.is_running() and not simulation_app.is_exiting()):
                break
            print(f"\n=== Loading #{ep_idx} episode ===")
            episode_data = dataset_file_handler.load_episode(episode_names[ep_idx], env.device)
            env.reset_to(
                episode_data.get_initial_state(), torch.tensor([0], device=env.device), is_relative=True
            )
            gt_actions = episode_data.data["actions"].detach().cpu().numpy()  # (T, 8)
            num_steps = gt_actions.shape[0]
            demo_q = demo_joint_positions(episode_data)
            if demo_q is None:
                print("[INFO] no recorded joint states in the HDF5 -> drift logging disabled")
            total_steps = num_steps + (args_cli.extra_steps if handoff >= 0 else 0)

            # observations right after reset (camera frame may be one step stale at t=0)
            obs_dict = env.observation_manager.compute()
            action_queue = []
            first_success = None
            last_drift = None
            table_img = wrist_img = None

            for t in range(total_steps):
                while is_paused:
                    env.sim.render()

                policy_ctrl = handoff >= 0 and t >= handoff
                do_query = (t % chunk_len == 0 and (t < num_steps or policy_ctrl)) or (
                    policy_ctrl and not action_queue
                )

                # ---------------- policy query (shadow compare and/or control) ----------------
                if do_query:
                    obs, table_img, wrist_img = build_gr00t_obs(obs_dict, args_cli.task_description)
                    pred_arm, pred_grip = query_policy(policy, obs)

                    if t % chunk_len == 0 and t < num_steps:
                        n = min(pred_arm.shape[0], num_steps - t, chunk_len)
                        gt_arm = gt_actions[t : t + n, :7]
                        gt_grip = gt_actions[t : t + n, 7:8]
                        err = np.abs(pred_arm[:n] - gt_arm)  # (n, 7)
                        per_joint = err.mean(axis=0)
                        h = max(n // 2, 1)
                        first_half = err[:h].mean()
                        second_half = err[h:].mean() if n > h else float("nan")
                        grip_agree = float(np.mean(np.sign(pred_grip[:n]) == np.sign(gt_grip)))
                        all_errs.append((ep_idx, t, per_joint, first_half, second_half, grip_agree))
                        tag = "policy-in-control, vs demo" if policy_ctrl else "shadow"
                        print(
                            f"[{tag}] ep {ep_idx} t={t:4d} | arm MAE/joint {np.round(per_joint, 3).tolist()} |"
                            f" mean {err.mean():.4f} (1st half {first_half:.4f}, 2nd half {second_half:.4f}) |"
                            f" grip sign agree {grip_agree:.2f}"
                        )

                    if policy_ctrl:
                        m = min(chunk_len, pred_arm.shape[0])
                        action_queue = [np.concatenate([pred_arm[i], pred_grip[i]]) for i in range(m)]

                # ---------------- image dump ----------------
                if t in args_cli.save_image_steps:
                    if table_img is None or not do_query:
                        _, table_img, wrist_img = build_gr00t_obs(obs_dict, args_cli.task_description)
                    ds_table = dataset_image(episode_data, "table_cam", t) if t < num_steps else None
                    ds_wrist = dataset_image(episode_data, "wrist_cam", t) if t < num_steps else None
                    path = os.path.join(args_cli.out_dir, f"ep{ep_idx}_t{t}.png")
                    save_comparison(path, [(table_img, ds_table), (wrist_img, ds_wrist)])
                    print(
                        f"[images] saved {path} (left = sim, right = dataset"
                        f"{'' if ds_table is not None else ' - NOT in hdf5, black'})"
                    )
                    print("   " + img_stats("sim table", table_img))
                    print("   " + img_stats("sim wrist", wrist_img))
                    if ds_table is not None:
                        print("   " + img_stats("ds  table", ds_table))
                    if ds_wrist is not None:
                        print("   " + img_stats("ds  wrist", ds_wrist))

                # ---------------- choose the action that is actually executed ----------------
                if policy_ctrl:
                    action_np = action_queue.pop(0)
                else:
                    action_np = gt_actions[t]
                action = torch.as_tensor(action_np, dtype=torch.float32, device=env.device).view(1, -1)
                if args_cli.verbose:
                    print(f"joint pos state : {env.scene['robot'].data.joint_pos[:]}")
                    print(f"Actions {action}")
                obs_dict, _, _, _, _ = env.step(action)

                # ---------------- drift + success logging ----------------
                if demo_q is not None and t < num_steps:
                    q = env.scene["robot"].data.joint_pos[0, :7].detach().cpu().numpy()
                    last_drift = np.abs(q - demo_q[min(t + 1, num_steps - 1)])
                    if t % chunk_len == 0:
                        who = "policy" if policy_ctrl else "demo  "
                        print(
                            f"[drift] t={t:4d} ({who} driving) max|q-q_demo|={last_drift.max():.3f} rad"
                            f" per joint {np.round(last_drift, 3).tolist()}"
                        )
                if success_term is not None and first_success is None:
                    try:
                        if bool(success_term.func(env, **success_term.params)[0]):
                            first_success = t
                            print(f"[success] success term fired at t={t} ({'policy' if policy_ctrl else 'demo'} driving)")
                    except Exception as e:  # noqa: BLE001
                        print(f"[WARN] success term failed to evaluate: {e}")
                        success_term = None

            episode_results.append((ep_idx, first_success, None if last_drift is None else float(last_drift.max())))

    # ---------------- summary ----------------
    if all_errs:
        pj = np.stack([e[2] for e in all_errs])  # (Q, 7)
        print("\n=== Prediction-vs-demo summary ===")
        print(f"queries: {len(all_errs)}")
        print(f"mean arm MAE per joint : {np.round(pj.mean(0), 4).tolist()}")
        print(f"mean arm MAE overall   : {pj.mean():.4f}")
        print(f"mean grip sign agree   : {np.mean([e[5] for e in all_errs]):.3f}")
        print("MAE over time (mean over joints) per query:")
        print("  " + " ".join(f"{e[1]}:{e[2].mean():.3f}" for e in all_errs))
        np.savez(
            os.path.join(args_cli.out_dir, "shadow_results.npz"),
            episode=np.array([e[0] for e in all_errs]),
            t=np.array([e[1] for e in all_errs]),
            per_joint_mae=pj,
            grip_agree=np.array([e[5] for e in all_errs]),
        )
    if episode_results:
        print("\n=== Per-episode result (episode, first success step, last max drift [rad]) ===")
        for r in episode_results:
            print(f"  {r}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()