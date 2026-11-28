
"""Load a saved checkpoint, run deterministic episodes, and save the best episode as a GIF."""

import os

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from config import make_env
from models import HierarchicalCommMSP
from utils import obs_to_tensors
from viewer import DroneViewer


def capture_frame():
    """Capture the current Matplotlib figure as an RGB frame."""
    fig = plt.gcf()
    fig.canvas.draw()

    frame = np.asarray(fig.canvas.buffer_rgba())
    return frame[:, :, :3].copy()


def save_gif(frames, gif_path, duration=100):
    """Save captured frames as an animated GIF."""
    if not frames:
        print("Warning: No frames captured. GIF was not saved.")
        return

    os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)

    images = [
        Image.fromarray(frame.astype(np.uint8))
        for frame in frames
    ]

    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
        optimize=False,
    )

    print(f"GIF saved: {gif_path}")


def run_inference(
    checkpoint_path="checkpoints/best_drone_policy.pt",
    num_episodes=5,
    frame_pause=0.03,
    map_type=None,
    save_gif=True,
    gif_path="checkpoints/best_gifs/best.gif",
):

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # ==========================================
    # 1. LOAD CHECKPOINT
    # ==========================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    cfg = ckpt["config"]

    env_kwargs = dict(ckpt.get("env_kwargs", {}))
    env_kwargs["grid_size"] = cfg["grid_size"]

    if map_type is not None:
        env_kwargs["map_type"] = map_type

    env = make_env(
        n_agents=cfg["n_agent"],
        **env_kwargs,
    )

    # ==========================================
    # 2. LOAD TRAINED POLICY
    # ==========================================

    policy = HierarchicalCommMSP(
        cfg["map_channels"],
        cfg["aux_dim"],
        cfg["n_agent"],
        grid_size=cfg["grid_size"],
        sparsity=cfg["sparsity"],
    ).to(device)

    policy.load_state_dict(
        ckpt["model_state_dict"]
    )

    policy.eval()

    print(
        f"Loaded '{checkpoint_path}' "
        f"(Trained Ep {ckpt['episode']}, "
        f"Saved Avg Cov {float(ckpt['coverage']):.1f}%)"
    )

    # ==========================================
    # 3. INITIALIZE VIEWER
    # ==========================================

    viewer = DroneViewer(
        env,
        "Drone Swarm Deterministic Inference",
        with_curve=False,
        frame_pause=frame_pause,
    )

    best_coverage = -1.0
    best_frames = []

    # ==========================================
    # 4. RUN DETERMINISTIC INFERENCE
    # ==========================================

    for ep in range(1, num_episodes + 1):

        if not viewer.is_open():
            break

        (sp_obs, aux_obs, reg_mask), phys_adj = env.reset()

        viewer.start_episode(env)

        episode_frames = []

        while True:

            sp_t, aux_t, adj_t, msk_t = obs_to_tensors(
                sp_obs,
                aux_obs,
                phys_adj,
                reg_mask,
                device,
            )

            with torch.no_grad():

                regions, points, active_rel = (
                    policy.act_deterministic(
                        sp_t,
                        aux_t,
                        adj_t,
                        msk_t,
                    )
                )

            (
                (sp_obs, aux_obs, reg_mask),
                phys_adj,
                _,
                done,
                info,
            ) = env.step_high_level(
                regions.squeeze(0).cpu().numpy(),
                points.squeeze(0).cpu().numpy(),
                active_rel.squeeze(0).cpu().numpy(),
                use_connectivity_filter=True,
            )

            status = (
                "Connected"
                if info["lambda_2"] > 1e-5
                else "DISCONNECTED"
            )

            viewer.update(
                env,
                info,
                phys_adj,
                f"[Inference] Ep {ep}/{num_episodes} | "
                f"Map {info['map_type']} | "
                f"Time {env.step_count * env.dt:4.1f}s "
                f"(Step {env.step_count:03d}) | "
                f"Coverage {info['coverage'] * 100:5.1f}% | "
                f"{status}",
            )

            # Capture the rendered viewer after every update.
            if save_gif:
                episode_frames.append(capture_frame())

            # ==================================
            # EPISODE COMPLETED
            # ==================================

            if done:

                final_coverage = float(info["coverage"])

                print(
                    f"Inference Ep {ep}: "
                    f"Coverage = {final_coverage * 100:.1f}%, "
                    f"Steps = {env.step_count}, "
                    f"Lambda_2 = {info['lambda_2']:.3f}"
                )

                # Keep only the best-performing episode.
                if final_coverage > best_coverage:

                    best_coverage = final_coverage
                    best_frames = episode_frames.copy()

                    print(
                        f"New best episode: {ep} | "
                        f"Coverage: {best_coverage * 100:.2f}%"
                    )

                break

    # ==========================================
    # 5. SAVE BEST EPISODE GIF
    # ==========================================

    if save_gif and best_frames:

        save_gif_fn = save_gif
        save_gif_fn = globals()["save_gif"]

        save_gif_fn(
            best_frames,
            gif_path,
            duration=100,
        )

        print(
            f"Best inference coverage: "
            f"{best_coverage * 100:.2f}%"
        )

    plt.ioff()
    plt.show()

    return best_coverage