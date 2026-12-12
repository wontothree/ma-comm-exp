"""Load a saved checkpoint, run deterministic episodes, and save the best episode as a GIF."""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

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


def write_gif(frames, gif_path, duration=100):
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


def _sync_to_wall_clock(viewer, wall_start, sim_now, time_scale, is_done):
    """Wait until wall clock matches scaled simulation time while keeping UI responsive."""
    if is_done:
        return
    target_wall = wall_start + (sim_now / max(time_scale, 1e-6))
    while viewer and viewer.is_open():
        remain = target_wall - time.perf_counter()
        if remain <= 0.0:
            break
        time.sleep(min(remain, 0.005))
        viewer.fig.canvas.flush_events()


def run_inference(
    checkpoint_path="checkpoints/best_drone_policy.pt",
    num_episodes=5,
    real_time=True,
    time_scale=1.0,
    continuous_low_level=True,
    render_every=1,
    capture_every=2,
    frame_pause=0.03,
    map_type=None,
    save_gif=True,
    gif_path="checkpoints/best_gifs/best.gif",
    use_connectivity_filter=False,
    target_coverage=0.99,
    stop_on_timeout=True,
    max_high_level_steps=None,
    show_agent_maps=True,
    use_merged=True,
    stall_patience=6,
):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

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

    if target_coverage is not None:
        env_kwargs["target_coverage"] = target_coverage

    env = make_env(
        n_agents=cfg["n_agent"],
        **env_kwargs,
    )

    if hasattr(env, "stop_on_timeout"):
        env.stop_on_timeout = stop_on_timeout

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

    viewer = DroneViewer(
        env,
        "Drone Swarm Deterministic Inference (Continuous 1s = 1s)",
        with_curve=False,
        frame_pause=0.0 if real_time else frame_pause,
        show_agent_maps=show_agent_maps,
        use_merged=use_merged,
    )

    step_stride = max(1, int(render_every))
    gif_stride = max(1, int(capture_every))

    best_coverage = -1.0
    best_frames = []

    for ep in range(1, num_episodes + 1):

        if not viewer.is_open():
            break

        (sp_obs, aux_obs, reg_mask), phys_adj = env.reset()

        viewer.start_episode(env)

        episode_frames = []
        hl_step = 0
        prev_pos = env.positions.copy()
        last_cov = info_cov = float(np.sum(env.global_explored_map == 0.0) / env.true_free_total)
        stall_count = 0
        wall_start = time.perf_counter()

        def render_and_sync(sim_env, step_info, is_done):
            if not viewer.is_open():
                return
            sim_now = sim_env.step_count * sim_env.dt
            should_draw = is_done or (sim_env.step_count % step_stride == 0)
            if should_draw:
                wall_now = time.perf_counter() - wall_start
                conn_status = (
                    "Connected"
                    if step_info.get("lambda_2", 0.0) > 1e-5
                    else "DISCONNECTED"
                )
                viewer.update(
                    sim_env,
                    step_info,
                    sim_env.phys_adj,
                    f"[Inference] Ep {ep}/{num_episodes} | "
                    f"Map {step_info['map_type']} | "
                    f"Sim {sim_now:5.1f}s / Wall {wall_now:5.1f}s "
                    f"(Step {sim_env.step_count:03d}) | "
                    f"Coverage {step_info['coverage'] * 100:5.1f}% | "
                    f"{conn_status}",
                )
                if save_gif and viewer.is_open() and (is_done or sim_env.step_count % gif_stride == 0):
                    episode_frames.append(capture_frame())

            if real_time:
                _sync_to_wall_clock(viewer, wall_start, sim_now, time_scale, is_done)

        while True:

            if not viewer.is_open():
                break

            hl_step += 1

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
                use_connectivity_filter=use_connectivity_filter,
                step_callback=render_and_sync if continuous_low_level else None,
            )

            if not stop_on_timeout and env.step_count >= env.max_steps:
                done = info.get("success", False)

            if max_high_level_steps is not None and hl_step >= max_high_level_steps:
                done = True

            info_cov = float(info["coverage"])
            moved_sum = float(np.sum(np.linalg.norm(env.positions - prev_pos, axis=1)))
            prev_pos = env.positions.copy()

            if abs(info_cov - last_cov) < 1e-4:
                stall_count += 1
                if stall_count == stall_patience:
                    rem_unknown = int(np.sum(env.global_explored_map == -1.0))
                    print(
                        f"  [Stall Warning] step={env.step_count} cov={info_cov * 100:.1f}% "
                        f"unknown_cells={rem_unknown} moved_sum={moved_sum:.2f}m"
                    )
            else:
                stall_count = 0
                last_cov = info_cov

            if not continuous_low_level and viewer.is_open():
                render_and_sync(env, info, done)

            if done:

                final_coverage = float(info["coverage"])
                sim_total = env.step_count * env.dt
                wall_total = time.perf_counter() - wall_start
                reason = (
                    "SUCCESS (99%+)"
                    if info.get("success", False)
                    else "MAX_HL_STEPS"
                    if max_high_level_steps is not None and hl_step >= max_high_level_steps
                    else "TIMEOUT"
                    if info.get("timeout", False)
                    else "DONE"
                )

                print(
                    f"Inference Ep {ep} [{reason}]: "
                    f"Coverage = {final_coverage * 100:.1f}%, "
                    f"SimTime = {sim_total:.1f}s, "
                    f"WallTime = {wall_total:.1f}s, "
                    f"Steps = {env.step_count}, "
                    f"Lambda_2 = {info['lambda_2']:.3f}"
                )

                if final_coverage > best_coverage:

                    best_coverage = final_coverage
                    best_frames = episode_frames.copy()

                    print(
                        f"New best episode: {ep} | "
                        f"Coverage: {best_coverage * 100:.2f}%"
                    )

                break

        if not viewer.is_open():
            break

    if save_gif and best_frames:

        write_gif(
            best_frames,
            gif_path,
            duration=100,
        )

        print(
            f"Best inference coverage: "
            f"{best_coverage * 100:.2f}%"
        )

    plt.ioff()
    if plt.get_fignums():
        plt.show()

    return best_coverage


if __name__ == "__main__":
    run_inference()