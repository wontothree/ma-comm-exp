"""Compare trained HierarchicalCommMSP policy vs. stop-on-disconnect baseline per map."""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from baseline import act_stop_when_disconnected
from config import make_env
from env import BASE_MAP_TYPES
from models import HierarchicalCommMSP
from utils import obs_to_tensors
from viewer import DroneViewer

RL_COLOR = "#FF4900"
BASE_COLOR = "#3B6998"


def _build_rl_policy(checkpoint_path, device):
    """Load checkpoint config, env_kwargs, and HierarchicalCommMSP weights."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    env_kwargs = dict(ckpt.get("env_kwargs", {}))
    env_kwargs["grid_size"] = cfg["grid_size"]

    policy = HierarchicalCommMSP(
        cfg["map_channels"],
        cfg["aux_dim"],
        cfg["n_agent"],
        grid_size=cfg["grid_size"],
        sparsity=cfg["sparsity"],
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()
    return policy, cfg, env_kwargs


def _run_rl_episode(
    env,
    policy,
    device,
    seed,
    map_type,
    use_connectivity_filter=False,
    stop_on_disconnect=False,
    viewer=None,
    real_time=False,
    time_scale=1.0,
):
    """Run one deterministic episode with the RL policy and return summary metrics."""
    (sp_obs, aux_obs, reg_mask), phys_adj = env.reset(seed=seed, map_type=map_type)
    if viewer:
        viewer.start_episode(env)

    wall_start = time.perf_counter()
    ep_done = False
    info = {}

    def on_substep(sim_env, sub_info, sub_done):
        nonlocal ep_done, info
        info = sub_info
        is_disc = bool(
            sub_info.get("disconnected", False)
            or sub_info.get("lambda_2", 0.0) <= 1e-5
        )
        if sub_done or (stop_on_disconnect and is_disc):
            ep_done = True

        if viewer and viewer.is_open():
            sim_now = sim_env.step_count * sim_env.dt
            wall_now = time.perf_counter() - wall_start
            viewer.update(
                sim_env,
                sub_info,
                sim_env.phys_adj,
                f"[RL Eval] Map {sub_info['map_type']} | Seed {seed} | "
                f"Sim {sim_now:5.1f}s / Wall {wall_now:5.1f}s | "
                f"Cov {sub_info['coverage'] * 100:5.1f}%",
            )
            if real_time and not ep_done:
                target_wall = wall_start + (sim_now / max(time_scale, 1e-6))
                while viewer.is_open():
                    remain = target_wall - time.perf_counter()
                    if remain <= 0.0:
                        break
                    time.sleep(min(remain, 0.005))
                    viewer.fig.canvas.flush_events()

    while not ep_done:
        if viewer and not viewer.is_open():
            break

        sp_t, aux_t, adj_t, msk_t = obs_to_tensors(
            sp_obs, aux_obs, phys_adj, reg_mask, device
        )
        with torch.no_grad():
            regions, points, active_rel = policy.act_deterministic(
                sp_t, aux_t, adj_t, msk_t
            )

        (sp_obs, aux_obs, reg_mask), phys_adj, _, step_done, step_info = (
            env.step_high_level(
                regions.squeeze(0).cpu().numpy(),
                points.squeeze(0).cpu().numpy(),
                active_rel.squeeze(0).cpu().numpy(),
                use_connectivity_filter=use_connectivity_filter,
                step_callback=on_substep if viewer is not None else None,
            )
        )
        info = step_info
        is_disc = bool(
            info.get("disconnected", False) or info.get("lambda_2", 0.0) <= 1e-5
        )
        if step_done or (stop_on_disconnect and is_disc):
            ep_done = True

    return {
        "coverage": float(info.get("coverage", 0.0)) * 100.0,
        "lambda_2": float(info.get("lambda_2", 0.0)),
    }


def _run_baseline_episode(
    env,
    seed,
    map_type,
    use_connectivity_filter=False,
    stop_on_disconnect=False,
    viewer=None,
    real_time=False,
    time_scale=1.0,
):
    """Run one episode with the stop-on-disconnect baseline and return summary metrics."""
    rng = np.random.default_rng(seed)
    _, phys_adj = env.reset(seed=seed, map_type=map_type)
    if viewer:
        viewer.start_episode(env)

    wall_start = time.perf_counter()
    ep_done = False
    info = {}

    def on_substep(sim_env, sub_info, sub_done):
        nonlocal ep_done, info
        info = sub_info
        is_disc = bool(
            sub_info.get("disconnected", False)
            or sub_info.get("lambda_2", 0.0) <= 1e-5
        )
        if sub_done or (stop_on_disconnect and is_disc):
            ep_done = True

        if viewer and viewer.is_open():
            sim_now = sim_env.step_count * sim_env.dt
            wall_now = time.perf_counter() - wall_start
            viewer.update(
                sim_env,
                sub_info,
                sim_env.phys_adj,
                f"[Baseline] Map {sub_info['map_type']} | Seed {seed} | "
                f"Sim {sim_now:5.1f}s / Wall {wall_now:5.1f}s | "
                f"Cov {sub_info['coverage'] * 100:5.1f}%",
            )
            if real_time and not ep_done:
                target_wall = wall_start + (sim_now / max(time_scale, 1e-6))
                while viewer.is_open():
                    remain = target_wall - time.perf_counter()
                    if remain <= 0.0:
                        break
                    time.sleep(min(remain, 0.005))
                    viewer.fig.canvas.flush_events()

    while not ep_done:
        if viewer and not viewer.is_open():
            break

        regions, points, active_rel = act_stop_when_disconnected(env, phys_adj, rng)
        _, phys_adj, _, step_done, step_info = env.step_high_level(
            regions,
            points,
            active_rel,
            use_connectivity_filter=use_connectivity_filter,
            step_callback=on_substep if viewer is not None else None,
        )
        info = step_info
        is_disc = bool(
            info.get("disconnected", False) or info.get("lambda_2", 0.0) <= 1e-5
        )
        if step_done or (stop_on_disconnect and is_disc):
            ep_done = True

    return {
        "coverage": float(info.get("coverage", 0.0)) * 100.0,
        "lambda_2": float(info.get("lambda_2", 0.0)),
    }


def _plot_per_map(map_type, rl_runs, base_runs, out_dir):
    """Save a 1x2 comparison chart (coverage & connectivity) for a single map."""
    episodes = np.arange(1, len(rl_runs) + 1)
    width = 0.36

    metrics = [
        ("coverage", "Coverage (%)", "Exploration Coverage (%)"),
        ("lambda_2", "Algebraic Connectivity (lambda_2)", "Connectivity (lambda_2)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(f"Policy vs. Baseline — Map: {map_type}", fontsize=13, fontweight="bold")

    for ax, (key, ylabel, title) in zip(axes, metrics):
        rl_vals = [r[key] for r in rl_runs]
        base_vals = [b[key] for b in base_runs]

        ax.bar(episodes - width / 2, rl_vals, width=width, label="RL Policy", color=RL_COLOR)
        ax.bar(episodes + width / 2, base_vals, width=width, label="Baseline", color=BASE_COLOR)

        ax.axhline(np.mean(rl_vals), color=RL_COLOR, linestyle="--", linewidth=1.2, alpha=0.85)
        ax.axhline(np.mean(base_vals), color=BASE_COLOR, linestyle=":", linewidth=1.4, alpha=0.85)

        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.set_xticks(episodes)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(out_dir, f"compare_{map_type}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved map chart: {out_path}")


def _plot_summary(map_list, results_by_map, out_dir):
    """Save an across-map summary chart for coverage and connectivity (mean +/- SD)."""
    x = np.arange(len(map_list))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("RL Policy vs. Baseline Across Maps (Mean ± SD)", fontsize=13, fontweight="bold")

    specs = [
        ("coverage", "Coverage (%)", "Mean Coverage (%)"),
        ("lambda_2", "Algebraic Connectivity (lambda_2)", "Mean Connectivity (lambda_2)"),
    ]

    for ax, (key, ylabel, title) in zip(axes, specs):
        rl_means = [np.mean([r[key] for r in results_by_map[m]["rl"]]) for m in map_list]
        rl_stds = [np.std([r[key] for r in results_by_map[m]["rl"]]) for m in map_list]
        base_means = [np.mean([b[key] for b in results_by_map[m]["base"]]) for m in map_list]
        base_stds = [np.std([b[key] for b in results_by_map[m]["base"]]) for m in map_list]

        ax.bar(
            x - width / 2,
            rl_means,
            yerr=rl_stds,
            width=width,
            capsize=4,
            label="RL Policy",
            color=RL_COLOR,
        )
        ax.bar(
            x + width / 2,
            base_means,
            yerr=base_stds,
            width=width,
            capsize=4,
            label="Baseline",
            color=BASE_COLOR,
        )

        ax.set_title(title)
        ax.set_xlabel("Map Type")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(map_list)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = os.path.join(out_dir, "compare_summary.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved summary chart: {out_path}")


def compare_all_maps(
    checkpoint_path="checkpoints/best_drone_policy.pt",
    num_episodes=5,
    maps=BASE_MAP_TYPES,
    out_dir="checkpoints/comparison",
    use_connectivity_filter=False,
    stop_on_disconnect=False,
    target_coverage=0.99,
    stop_on_timeout=True,
    use_viewer=False,
    real_time=False,
    time_scale=1.0,
    seed=42,
):
    """Evaluate RL policy and baseline per map on coverage and connectivity."""
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, cfg, env_kwargs = _build_rl_policy(checkpoint_path, device)

    if target_coverage is not None:
        env_kwargs["target_coverage"] = target_coverage

    env = make_env(n_agents=cfg["n_agent"], **env_kwargs)
    if hasattr(env, "stop_on_timeout"):
        env.stop_on_timeout = stop_on_timeout

    viewer = (
        DroneViewer(
            env,
            "RL Policy vs. Baseline Comparison",
            with_curve=False,
            frame_pause=0.0,
            show_agent_maps=True,
            use_merged=True,
        )
        if use_viewer
        else None
    )

    map_list = tuple(maps) if maps is not None else BASE_MAP_TYPES
    results_by_map = {}

    for m_idx, m_type in enumerate(map_list):
        if viewer and not viewer.is_open():
            break

        rl_runs = []
        base_runs = []

        for ep in range(1, num_episodes + 1):
            if viewer and not viewer.is_open():
                break
            ep_seed = int(seed + m_idx * 1000 + ep)

            rl_res = _run_rl_episode(
                env,
                policy,
                device,
                seed=ep_seed,
                map_type=m_type,
                use_connectivity_filter=use_connectivity_filter,
                stop_on_disconnect=stop_on_disconnect,
                viewer=viewer,
                real_time=real_time,
                time_scale=time_scale,
            )
            base_res = _run_baseline_episode(
                env,
                seed=ep_seed,
                map_type=m_type,
                use_connectivity_filter=use_connectivity_filter,
                stop_on_disconnect=stop_on_disconnect,
                viewer=viewer,
                real_time=real_time,
                time_scale=time_scale,
            )
            rl_runs.append(rl_res)
            base_runs.append(base_res)

        results_by_map[m_type] = {"rl": rl_runs, "base": base_runs}
        _plot_per_map(m_type, rl_runs, base_runs, out_dir)

        rl_cov = np.mean([r["coverage"] for r in rl_runs])
        base_cov = np.mean([b["coverage"] for b in base_runs])
        rl_l2 = np.mean([r["lambda_2"] for r in rl_runs])
        base_l2 = np.mean([b["lambda_2"] for b in base_runs])
        print(
            f"[{m_type:14s}] RL Cov: {rl_cov:5.1f}% (lambda_2: {rl_l2:.3f}) | "
            f"Base Cov: {base_cov:5.1f}% (lambda_2: {base_l2:.3f})"
        )

    if viewer:
        viewer.close()

    if len(results_by_map) == len(map_list):
        _plot_summary(map_list, results_by_map, out_dir)

    return results_by_map


if __name__ == "__main__":
    compare_all_maps()