"""Training loop (multi-episode PPO with bi-level graph update) + checkpointing."""
import os

import numpy as np
import torch

from config import (
    ENV_KWARGS, N_AGENTS, SPARSITY, ROLLOUT_TARGET_STEPS, RENDER_EVERY_N_EPISODES,
    POLICY_LR, GRAPH_LR, make_env,
)
from models import HierarchicalCommMSP
from ppo import RolloutBuffer, bilevel_ppo_update, compute_gae
from utils import obs_to_tensors, save_checkpoint


def live_train_and_visualize(total_episodes=600, save_dir="checkpoints", render=True, map_type="random", seed=None):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(n_agents=N_AGENTS, map_type=map_type, seed=seed)
    policy = HierarchicalCommMSP(
        env.map_channels, env.aux_dim, env.n_agents, grid_size=env.grid_size, sparsity=SPARSITY
    ).to(device)

    graph_params = list(policy.graph_gen.parameters())
    graph_param_ids = {id(p) for p in graph_params}
    policy_params = [p for p in policy.parameters() if id(p) not in graph_param_ids]
    policy_opt = torch.optim.Adam(policy_params, lr=POLICY_LR)
    graph_opt = torch.optim.Adam(graph_params, lr=GRAPH_LR)

    viewer = None
    if render:
        from viewer import DroneViewer  # imported lazily so --no_render needs no display
        viewer = DroneViewer(env, "Drone Swarm Multi-Episode PPO Training", with_curve=True)

    model_config = {
        "map_channels": int(env.map_channels),
        "aux_dim": int(env.aux_dim),
        "n_agent": int(env.n_agents),
        "grid_size": int(env.grid_size),
        "sparsity": float(SPARSITY),
    }
    env_kwargs = dict(ENV_KWARGS, map_type=map_type)

    buffer = RolloutBuffer()
    cov_history, ma_history = [], []
    best_ma_coverage = -1.0
    n_updates = 0

    for ep in range(1, total_episodes + 1):
        if viewer is not None and not viewer.is_open():
            break

        (sp_obs, aux_obs, reg_mask), phys_adj = env.reset()
        show_this_ep = viewer is not None and ep % RENDER_EVERY_N_EPISODES == 0
        if show_this_ep:
            viewer.start_episode(env)

        ep_sp, ep_aux, ep_adj, ep_msk, ep_reg, ep_rpt, ep_logp, ep_val, ep_rew, ep_done = (
            [], [], [], [], [], [], [], [], [], []
        )

        while True:
            sp_t, aux_t, adj_t, msk_t = obs_to_tensors(sp_obs, aux_obs, phys_adj, reg_mask, device)
            regions, raw_pts, points, log_probs, values, active_rel = policy.act(sp_t, aux_t, adj_t, msk_t)

            reg_np = regions.squeeze(0).cpu().numpy()
            rpt_np = raw_pts.squeeze(0).cpu().numpy()
            pts_np = points.squeeze(0).cpu().numpy()
            rel_np = active_rel.squeeze(0).cpu().numpy()

            (next_sp, next_aux, next_mask), next_adj, reward, done, info = env.step_high_level(
                reg_np, pts_np, rel_np, use_connectivity_filter=True
            )

            ep_sp.append(sp_obs)
            ep_aux.append(aux_obs)
            ep_adj.append(phys_adj)
            ep_msk.append(reg_mask)
            ep_reg.append(reg_np)
            ep_rpt.append(rpt_np)
            ep_logp.append(log_probs.squeeze(0).cpu().numpy())
            ep_val.append(values.squeeze(0).cpu().numpy())
            ep_rew.append(reward)
            ep_done.append(float(done))

            if show_this_ep:
                viewer.update(
                    env, info, next_adj,
                    f"Ep {ep}/{total_episodes} | Time {env.step_count * env.dt:4.1f}s | "
                    f"Coverage {info['coverage'] * 100:5.1f}% | Updates {n_updates}",
                )

            sp_obs, aux_obs, reg_mask, phys_adj = next_sp, next_aux, next_mask, next_adj
            if done:
                break

        # GAE per episode, then accumulate into the shared rollout buffer
        ep_ret, ep_adv = compute_gae(ep_rew, ep_val, ep_done, last_value=0.0)
        buffer.add_episode(ep_sp, ep_aux, ep_adj, ep_msk, ep_reg, ep_rpt, ep_logp, ep_ret, ep_adv)

        if len(buffer) >= ROLLOUT_TARGET_STEPS:
            ent_coef = max(0.005, 0.03 * (1.0 - ep / total_episodes))
            bilevel_ppo_update(policy, policy_params, graph_params, policy_opt, graph_opt, buffer, device,
                               ent_coef=ent_coef)
            n_updates += 1
            buffer.clear()

        current_cov = float(info["coverage"] * 100.0)
        cov_history.append(current_cov)
        ma_cov = float(np.mean(cov_history[-10:]))
        ma_history.append(ma_cov)

        # best model = best 10-episode moving average (not a single lucky episode)
        if ep >= 10 and ma_cov > best_ma_coverage:
            best_ma_coverage = ma_cov
            save_checkpoint(os.path.join(save_dir, "best_drone_policy.pt"), policy, ep, best_ma_coverage,
                            model_config, env_kwargs)

        if ep % 20 == 0:
            print(f"Ep {ep:03d}/{total_episodes} | Cov: {current_cov:5.1f}% | 10-Ep Avg: {ma_cov:5.1f}% | "
                  f"Best Avg: {best_ma_coverage:5.1f}% | Updates: {n_updates}")

        if viewer is not None:
            viewer.update_curve(cov_history, ma_history)
            if not show_this_ep:
                viewer.set_title(
                    f"[Training] Ep {ep}/{total_episodes} | Cov {current_cov:5.1f}% | "
                    f"10-Ep Avg {ma_cov:5.1f}% (Best {best_ma_coverage:5.1f}%) | Updates {n_updates}"
                )
                viewer.refresh()

    save_checkpoint(os.path.join(save_dir, "final_drone_policy.pt"), policy, len(cov_history),
                    ma_history[-1] if ma_history else 0.0, model_config, env_kwargs)
    print(f"Training complete. Best 10-Ep Avg Coverage: {best_ma_coverage:.1f}% -> '{save_dir}/best_drone_policy.pt'")

    if viewer is not None:
        viewer.close()
