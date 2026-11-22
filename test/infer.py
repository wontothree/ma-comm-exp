"""Load a saved checkpoint and run deterministic episodes with the live viewer."""
import os

import torch

from config import make_env
from models import HierarchicalCommMSP
from utils import obs_to_tensors
from viewer import DroneViewer
import matplotlib.pyplot as plt


def run_inference(checkpoint_path="checkpoints/best_drone_policy.pt", num_episodes=5, frame_pause=0.03,
                  map_type=None):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    # Rebuild the environment the model was trained on (older checkpoints fall back to config.py defaults)
    env_kwargs = dict(ckpt.get("env_kwargs", {}))
    env_kwargs["grid_size"] = cfg["grid_size"]
    if map_type is not None:
        env_kwargs["map_type"] = map_type
    env = make_env(n_agents=cfg["n_agent"], **env_kwargs)

    policy = HierarchicalCommMSP(
        cfg["map_channels"], cfg["aux_dim"], cfg["n_agent"],
        grid_size=cfg["grid_size"], sparsity=cfg["sparsity"],
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    print(f"Loaded '{checkpoint_path}' (Trained Ep {ckpt['episode']}, Saved Avg Cov {float(ckpt['coverage']):.1f}%)")

    viewer = DroneViewer(env, "Drone Swarm Deterministic Inference", with_curve=False, frame_pause=frame_pause)

    for ep in range(1, num_episodes + 1):
        if not viewer.is_open():
            break

        (sp_obs, aux_obs, reg_mask), phys_adj = env.reset()
        viewer.start_episode(env)

        while True:
            sp_t, aux_t, adj_t, msk_t = obs_to_tensors(sp_obs, aux_obs, phys_adj, reg_mask, device)
            regions, points, active_rel = policy.act_deterministic(sp_t, aux_t, adj_t, msk_t)

            (sp_obs, aux_obs, reg_mask), phys_adj, _, done, info = env.step_high_level(
                regions.squeeze(0).cpu().numpy(),
                points.squeeze(0).cpu().numpy(),
                active_rel.squeeze(0).cpu().numpy(),
                use_connectivity_filter=True,
            )

            status = "Connected" if info["lambda_2"] > 1e-5 else "DISCONNECTED"
            viewer.update(
                env, info, phys_adj,
                f"[Inference] Ep {ep}/{num_episodes} | Map {info['map_type']} | "
                f"Time {env.step_count * env.dt:4.1f}s (Step {env.step_count:03d}) | "
                f"Coverage {info['coverage'] * 100:5.1f}% | {status}",
            )

            if done:
                print(f"Inference Ep {ep}: Coverage = {info['coverage'] * 100:.1f}%, "
                      f"Steps = {env.step_count}, Lambda_2 = {info['lambda_2']:.3f}")
                break

    plt.ioff()
    plt.show()
