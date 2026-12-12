"""Baselines for RealisticMultiDroneEnv, including stop-on-disconnect."""
import os
import time

import numpy as np
from PIL import Image

from config import make_env
from env import BASE_MAP_TYPES
from viewer import DroneViewer


def capture_frame(fig):
    """Capture the given Matplotlib figure as an RGB frame."""
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())
    return frame[:, :, :3].copy()


def write_gif(frames, gif_path, duration=150):
    """Save captured frames as an animated GIF."""
    if not frames:
        print(f"Warning: No frames captured for '{gif_path}'. GIF was not saved.")
        return

    os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)
    images = [Image.fromarray(frame.astype(np.uint8)) for frame in frames]
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=0,
        optimize=False,
    )
    print(f"GIF saved: {gif_path}")


def _goal_xy_to_action(env, agent_idx, goal_xy):
    """Convert world [r, c] goal into (region_idx, [px, py] in [0, 1]^2)."""
    G = env.grid_size
    cell_m = env.world_size / G
    gr = int(np.clip(goal_xy[0] / cell_m, 0, G - 1))
    gc = int(np.clip(goal_xy[1] / cell_m, 0, G - 1))
    px = float(np.clip(goal_xy[0] / cell_m - gr, 0.05, 0.95))
    py = float(np.clip(goal_xy[1] / cell_m - gc, 0.05, 0.95))
    return gr * G + gc, [px, py]


def act_stop_when_disconnected(env, phys_adj, rng, use_active_only=False, active_adj=None):
    """Nearest frontier when connected; hold current position when disconnected."""
    n = env.n_agents
    regions = np.zeros(n, dtype=np.int64)
    points = np.zeros((n, 2), dtype=np.float32)

    link_mat = active_adj if (use_active_only and active_adj is not None) else phys_adj

    for i in range(n):
        is_connected = bool(np.sum(link_mat[i] > 0) > 0)
        curr_xy = env.est_positions[i].copy()

        if not is_connected:
            goal_xy = curr_xy
        else:
            m = env.merged_maps[i]
            frontier = env._compute_frontier_map(m) > 0
            cand_rc = np.argwhere(frontier)
            if len(cand_rc) == 0:
                cand_rc = np.argwhere(m == -1.0)

            if len(cand_rc) > 0:
                curr_rc = np.array(env._world_to_grid(curr_xy), dtype=np.float32)
                dists = np.linalg.norm(cand_rc.astype(np.float32) - curr_rc, axis=1)
                target_rc = cand_rc[int(np.argmin(dists))]
                goal_xy = np.array(
                    [(target_rc[0] + 0.5) * env.res, (target_rc[1] + 0.5) * env.res],
                    dtype=np.float32,
                )
            else:
                goal_xy = curr_xy

        r_idx, pt = _goal_xy_to_action(env, i, goal_xy)
        regions[i] = r_idx
        points[i] = pt

    active_rel = (phys_adj > 0).astype(np.float32)
    return regions, points, active_rel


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


def run_baseline(
    num_episodes=1,
    maps=BASE_MAP_TYPES,
    real_time=True,
    time_scale=1.0,
    continuous_low_level=True,
    render_every=1,
    capture_every=2,
    save_gif=True,
    gif_dir="checkpoints/baseline_gifs",
    gif_duration=150,
    stop_on_disconnect_episode=True,
    frame_pause=0.02,
    use_viewer=True,
    use_connectivity_filter=False,
    seed=42,
):
    """Run stop-on-disconnect baseline across all maps, stop episode on disconnect, and save per-map GIFs."""
    rng = np.random.default_rng(seed)
    map_list = tuple(maps) if maps is not None else BASE_MAP_TYPES
    env = make_env(map_type=map_list[0], stop_on_timeout=True)
    viewer = (
        DroneViewer(
            env,
            "Stop When Disconnected Baseline (All Maps, 1s = 1s)",
            with_curve=False,
            frame_pause=0.0 if real_time else frame_pause,
            show_agent_maps=True,
            use_merged=True,
        )
        if use_viewer
        else None
    )

    step_stride = max(1, int(render_every))
    gif_stride = max(1, int(capture_every))

    for m_type in map_list:
        if viewer and not viewer.is_open():
            break

        print("-" * 60)
        print(f"MAP: {m_type}")
        print("-" * 60)

        best_coverage = -1.0
        best_frames = []

        for ep in range(1, num_episodes + 1):
            if viewer and not viewer.is_open():
                break

            _, phys_adj = env.reset(seed=int(rng.integers(0, 1_000_000)), map_type=m_type)
            if viewer:
                viewer.start_episode(env)

            episode_frames = []
            wall_start = time.perf_counter()
            ep_done = False
            stop_reason = "DONE"
            last_info = {}

            def on_substep(sim_env, sub_info, sub_done):
                nonlocal ep_done, stop_reason, last_info
                if viewer and not viewer.is_open():
                    return

                last_info = sub_info
                is_disc = bool(
                    sub_info.get("disconnected", False)
                    or sub_info.get("lambda_2", 0.0) <= 1e-5
                )
                stop_now = bool(sub_done or (stop_on_disconnect_episode and is_disc))
                if stop_now and not ep_done:
                    ep_done = True
                    if is_disc and stop_on_disconnect_episode:
                        stop_reason = "DISCONNECTED"
                    elif sub_info.get("success", False):
                        stop_reason = "SUCCESS (99%+)"
                    elif sub_info.get("timeout", False):
                        stop_reason = "TIMEOUT"
                    else:
                        stop_reason = "DONE"

                sim_now = sim_env.step_count * sim_env.dt
                should_draw = stop_now or (sim_env.step_count % step_stride == 0)
                if viewer and should_draw:
                    wall_now = time.perf_counter() - wall_start
                    conn_cnt = int(np.sum(np.sum(sim_env.phys_adj > 0, axis=1) > 0))
                    viewer.update(
                        sim_env,
                        sub_info,
                        sim_env.phys_adj,
                        f"[Stop-on-Disc] Map {sub_info['map_type']} | Ep {ep}/{num_episodes} | "
                        f"Sim {sim_now:5.1f}s / Wall {wall_now:5.1f}s (Step {sim_env.step_count:03d}) | "
                        f"Cov {sub_info['coverage'] * 100:5.1f}% | Conn {conn_cnt}/{sim_env.n_agents}",
                    )
                    if save_gif and viewer.is_open() and (
                        stop_now or sim_env.step_count % gif_stride == 0
                    ):
                        episode_frames.append(capture_frame(viewer.fig))

                if real_time:
                    _sync_to_wall_clock(viewer, wall_start, sim_now, time_scale, stop_now)

            while not ep_done:
                if viewer and not viewer.is_open():
                    break

                regions, points, active_rel = act_stop_when_disconnected(env, phys_adj, rng)
                _, phys_adj, _, step_done, info = env.step_high_level(
                    regions,
                    points,
                    active_rel,
                    use_connectivity_filter=use_connectivity_filter,
                    step_callback=on_substep if continuous_low_level else None,
                )
                last_info = info

                if not continuous_low_level:
                    is_disc = bool(
                        info.get("disconnected", False)
                        or info.get("lambda_2", 0.0) <= 1e-5
                    )
                    ep_done = bool(step_done or (stop_on_disconnect_episode and is_disc))
                    if is_disc and stop_on_disconnect_episode:
                        stop_reason = "DISCONNECTED"
                    elif info.get("success", False):
                        stop_reason = "SUCCESS (99%+)"
                    elif info.get("timeout", False):
                        stop_reason = "TIMEOUT"
                    else:
                        stop_reason = "DONE"

                    sim_elapsed = env.step_count * env.dt
                    if viewer:
                        wall_elapsed = time.perf_counter() - wall_start
                        conn_cnt = int(np.sum(np.sum(phys_adj > 0, axis=1) > 0))
                        viewer.update(
                            env,
                            info,
                            phys_adj,
                            f"[Stop-on-Disc] Map {info['map_type']} | Ep {ep}/{num_episodes} | "
                            f"Sim {sim_elapsed:5.1f}s / Wall {wall_elapsed:5.1f}s (Step {env.step_count:03d}) | "
                            f"Cov {info['coverage'] * 100:5.1f}% | Conn {conn_cnt}/{env.n_agents}",
                        )
                        if save_gif and viewer.is_open() and (
                            ep_done or env.step_count % gif_stride == 0
                        ):
                            episode_frames.append(capture_frame(viewer.fig))
                    if real_time:
                        _sync_to_wall_clock(viewer, wall_start, sim_elapsed, time_scale, ep_done)

            if ep_done:
                final_info = last_info if last_info else info
                final_coverage = float(final_info["coverage"])
                sim_total = env.step_count * env.dt
                wall_total = time.perf_counter() - wall_start
                print(
                    f"Baseline Ep {ep} [{stop_reason}]: "
                    f"Coverage = {final_coverage * 100:.1f}%, "
                    f"SimTime = {sim_total:.1f}s, WallTime = {wall_total:.1f}s, "
                    f"Steps = {env.step_count}, Lambda_2 = {final_info['lambda_2']:.3f}"
                )
                if final_coverage > best_coverage:
                    best_coverage = final_coverage
                    best_frames = episode_frames.copy()

        if save_gif and best_frames:
            map_gif_path = os.path.join(gif_dir, f"{m_type}.gif")
            write_gif(best_frames, map_gif_path, duration=gif_duration)

    if viewer:
        viewer.close()


if __name__ == "__main__":
    run_baseline()