import os
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from scipy.sparse.csgraph import minimum_spanning_tree
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.patches import Wedge

from env import RealisticMultiDroneEnv


# ==========================================
# 3. 모델 & Bi-level 업데이트
# ==========================================
def gumbel_softmax_topk(logits, topk=1, tau=1.0, hard=True, dim=-1):
    gumbels = -torch.empty_like(logits).exponential_().log()
    y_soft = ((logits + gumbels) / tau).softmax(dim)
    if hard:
        index = y_soft.topk(k=topk, dim=dim)[1]
        y_hard = torch.zeros_like(logits).scatter_(dim, index, 1.0)
        return y_hard - y_soft.detach() + y_soft
    return y_soft


def preserve_mst_edges(relations, phys_adj_mask):
    bs, n, _ = phys_adj_mask.shape
    mst_mask = torch.zeros_like(phys_adj_mask)
    phys_np = phys_adj_mask.detach().cpu().numpy()
    for b in range(bs):
        mst = minimum_spanning_tree(phys_np[b]).toarray()
        mst_sym = ((mst + mst.T) > 0).astype(np.float32)
        mst_mask[b] = torch.from_numpy(mst_sym).to(phys_adj_mask.device)
    preserved = torch.clamp(relations + mst_mask, max=1.0)
    return preserved - relations.detach() + relations


class RelationTeamAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.relation_in_proj = nn.Linear(embed_dim, 2 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, relation, attn_mask):
        bg, n, dim = x.shape
        q = self.q_proj(x).view(bg, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bg, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bg, n, self.num_heads, self.head_dim).transpose(1, 2)

        ra, rb = self.relation_in_proj(relation).chunk(2, dim=-1)
        ra = ra.view(bg, n, n, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        rb = rb.view(bg, n, n, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)

        q_rel = (q.unsqueeze(3) + ra) * self.scaling
        k_rel = k.unsqueeze(2) + rb
        scores = torch.einsum("bhijd,bhijd->bhij", q_rel, k_rel) * self.scaling

        eye = torch.eye(n, device=x.device).unsqueeze(0)
        eff_mask = torch.clamp(attn_mask + eye, max=1.0).unsqueeze(1)
        scores = scores.masked_fill(eff_mask == 0, -1e9)
        weights = F.softmax(scores, dim=-1) * eff_mask

        out = torch.einsum("bhij,bhjd->bhid", weights, v)
        return self.out_proj(out.transpose(1, 2).contiguous().view(bg, n, dim))


class SpatialTeamFormerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.spatial_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.team_attn = RelationTeamAttention(embed_dim, num_heads)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * 2), nn.GELU(), nn.Linear(embed_dim * 2, embed_dim))
        self.ln3 = nn.LayerNorm(embed_dim)

    def forward(self, x, rel_embed, comm_mask):
        b, n, g2, d = x.shape
        x_sp = x.reshape(b * n, g2, d)
        sp_out, _ = self.spatial_attn(x_sp, x_sp, x_sp)
        x = self.ln1(x + sp_out.reshape(b, n, g2, d))

        x_tm = x.permute(0, 2, 1, 3).reshape(b * g2, n, d)
        rel_tm = rel_embed.unsqueeze(1).expand(b, g2, n, n, d).reshape(b * g2, n, n, d)
        mask_tm = comm_mask.unsqueeze(1).expand(b, g2, n, n).reshape(b * g2, n, n)

        tm_out = self.team_attn(x_tm, rel_tm, mask_tm)
        x = self.ln2(x + tm_out.reshape(b, g2, n, d).permute(0, 2, 1, 3))
        return self.ln3(x + self.mlp(x))


class CommGraphGenerator(nn.Module):
    def __init__(self, n_agent, embed_dim, sparsity=0.35):
        super().__init__()
        self.topk = max(int(n_agent * sparsity), 1)
        self.node_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU())
        self.edge_scorer = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.GELU(), nn.Linear(embed_dim, 1))

    def forward(self, node_summary, phys_adj_mask, exact=False):
        bs, n, _ = node_summary.shape
        h = self.node_proj(node_summary)
        h_i = h.unsqueeze(2).expand(bs, n, n, -1)
        h_j = h.unsqueeze(1).expand(bs, n, n, -1)
        logits = self.edge_scorer(torch.cat([h_i, h_j], dim=-1)).squeeze(-1)
        logits = 0.5 * (logits + logits.transpose(1, 2))

        eye = torch.eye(n, device=node_summary.device).unsqueeze(0)
        valid_mask = (phys_adj_mask > 0) | (eye > 0)
        logits = logits.masked_fill(~valid_mask, -1e9)

        if not exact:
            relations = gumbel_softmax_topk(logits, topk=self.topk, hard=True, dim=-1)
        else:
            y_soft = logits.softmax(dim=-1)
            index = logits.topk(k=self.topk, dim=-1)[1]
            relations = torch.zeros_like(logits).scatter_(-1, index, 1.0)
            relations = relations - y_soft.detach() + y_soft

        relations = relations * valid_mask.float()
        relations = torch.clamp(relations + relations.transpose(1, 2), max=1.0)
        return preserve_mst_edges(relations, phys_adj_mask)


class HierarchicalCommMSP(nn.Module):
    def __init__(self, map_channels, aux_dim, n_agent, grid_size=6, n_block=2, n_embd=64, n_head=4, sparsity=0.35):
        super().__init__()
        self.grid_size = grid_size
        self.g2 = grid_size * grid_size
        self.n_embd = n_embd

        self.cnn = nn.Sequential(
            nn.Conv2d(map_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((grid_size, grid_size)),
            nn.Conv2d(64, n_embd, kernel_size=1)
        )
        self.aux_proj = nn.Linear(aux_dim, n_embd)
        self.grid_pos_emb = nn.Parameter(torch.randn(1, 1, self.g2, n_embd) * 0.02)

        self.graph_gen = CommGraphGenerator(n_agent, n_embd, sparsity=sparsity)
        self.edges_embed = nn.Embedding(2, n_embd)
        self.blocks = nn.ModuleList([SpatialTeamFormerBlock(n_embd, n_head) for _ in range(n_block)])

        self.region_head = nn.Linear(n_embd, 1)
        # 각 그리드 셀별 세부 좌표를 예측하도록 per-cell point head로 개선
        self.point_mean = nn.Sequential(nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, 2))
        self.point_logstd = nn.Parameter(torch.zeros(1, 1, 2) - 0.6)
        self.value_head = nn.Sequential(nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, 1))

    def _encode_spatial_grid(self, spatial_obs, aux_obs):
        b, n, c, h, w = spatial_obs.shape
        feat_map = self.cnn(spatial_obs.reshape(b * n, c, h, w))
        grid_tokens = feat_map.flatten(2).transpose(1, 2).reshape(b, n, self.g2, self.n_embd)
        aux_emb = self.aux_proj(aux_obs).unsqueeze(2)
        return grid_tokens + aux_emb + self.grid_pos_emb

    def forward(self, spatial_obs, aux_obs, phys_adj_mask, region_mask=None, exact_graph=False):
        grid_tokens = self._encode_spatial_grid(spatial_obs, aux_obs)
        node_summary = grid_tokens.mean(dim=2)
        relations = self.graph_gen(node_summary, phys_adj_mask, exact=exact_graph)
        rel_embed = self.edges_embed(relations.long())

        x = grid_tokens
        for blk in self.blocks:
            x = blk(x, rel_embed, relations)

        region_logits = self.region_head(x).squeeze(-1)  # (B, N, G^2)
        if region_mask is not None:
            region_logits = region_logits.masked_fill(region_mask <= 0.0, -1e9)

        all_pt_mu = self.point_mean(x)  # (B, N, G^2, 2)
        pooled = x.mean(dim=2)
        values = self.value_head(pooled).squeeze(-1)
        return region_logits, all_pt_mu, values, relations

    def _gather_cell_pt_dist(self, all_pt_mu, regions):
        idx = regions.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 2)
        pt_mu = torch.gather(all_pt_mu, dim=2, index=idx).squeeze(2)
        pt_std = torch.exp(self.point_logstd).expand_as(pt_mu)
        return Normal(pt_mu, pt_std), pt_mu

    @torch.no_grad()
    def act(self, spatial_obs, aux_obs, phys_adj_mask, region_mask):
        region_logits, all_pt_mu, values, relations = self.forward(
            spatial_obs, aux_obs, phys_adj_mask, region_mask=region_mask, exact_graph=True
        )
        reg_dist = Categorical(logits=region_logits)
        regions = reg_dist.sample()
        pt_dist, _ = self._gather_cell_pt_dist(all_pt_mu, regions)
        raw_pts = pt_dist.sample()
        points = torch.sigmoid(raw_pts)
        log_prob = reg_dist.log_prob(regions) + pt_dist.log_prob(raw_pts).sum(dim=-1)
        return regions, raw_pts, points, log_prob, values, relations

    @torch.no_grad()
    def act_deterministic(self, spatial_obs, aux_obs, phys_adj_mask, region_mask):
        region_logits, all_pt_mu, _, relations = self.forward(
            spatial_obs, aux_obs, phys_adj_mask, region_mask=region_mask, exact_graph=True
        )
        regions = torch.argmax(region_logits, dim=-1)
        _, pt_mu = self._gather_cell_pt_dist(all_pt_mu, regions)
        points = torch.sigmoid(pt_mu)
        return regions, points, relations

    def evaluate_actions(self, spatial_obs, aux_obs, phys_adj_mask, region_mask, regions, raw_pts):
        region_logits, all_pt_mu, values, _ = self.forward(
            spatial_obs, aux_obs, phys_adj_mask, region_mask=region_mask, exact_graph=False
        )
        reg_dist = Categorical(logits=region_logits)
        pt_dist, _ = self._gather_cell_pt_dist(all_pt_mu, regions)
        log_prob = reg_dist.log_prob(regions) + pt_dist.log_prob(raw_pts).sum(dim=-1)
        entropy = (reg_dist.entropy() + pt_dist.entropy().sum(dim=-1)).mean()
        return values, log_prob, entropy


def compute_ppo_loss(policy, tensors, indices, ent_coef=0.02):
    sp_t, aux_t, adj_t, msk_t, reg_t, rpt_t, old_logp, ret_t, adv_t = [t[indices] for t in tensors]
    v_pred, logp, entropy = policy.evaluate_actions(sp_t, aux_t, adj_t, msk_t, reg_t, rpt_t)
    ratio = torch.exp(logp - old_logp)
    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = 0.5 * F.mse_loss(v_pred, ret_t)
    return policy_loss + value_loss - ent_coef * entropy


def bilevel_ppo_update(policy, policy_params, graph_params, policy_opt, graph_opt, buf, device, ent_coef=0.02):
    sp_b, aux_b, adj_b, msk_b, reg_b, rpt_b, logp_b, ret_b, adv_b = buf
    T = len(ret_b)
    if T < 8:
        return

    adv_arr = np.array(adv_b, dtype=np.float32)
    adv_arr = (adv_arr - adv_arr.mean()) / (adv_arr.std() + 1e-8)

    tensors = [
        torch.tensor(np.array(sp_b), dtype=torch.float32, device=device),
        torch.tensor(np.array(aux_b), dtype=torch.float32, device=device),
        torch.tensor(np.array(adj_b), dtype=torch.float32, device=device),
        torch.tensor(np.array(msk_b), dtype=torch.float32, device=device),
        torch.tensor(np.array(reg_b), dtype=torch.long, device=device),
        torch.tensor(np.array(rpt_b), dtype=torch.float32, device=device),
        torch.tensor(np.array(logp_b), dtype=torch.float32, device=device),
        torch.tensor(np.array(ret_b), dtype=torch.float32, device=device),
        torch.tensor(adv_arr, dtype=torch.float32, device=device),
    ]

    split = max(4, (T * 3) // 4)
    train_idx = np.arange(0, split)
    val_idx = np.arange(split, T) if T - split >= 4 else train_idx
    mb_size = min(64, len(train_idx))

    # 1) Lower-level: Policy & Value 업데이트 (Graph Generator는 고정)
    for p in graph_params:
        p.requires_grad_(False)
    for _ in range(4):
        perm = np.random.permutation(train_idx)
        for start in range(0, len(perm), mb_size):
            mb = perm[start:start + mb_size]
            loss_train = compute_ppo_loss(policy, tensors, mb, ent_coef=ent_coef)
            policy_opt.zero_grad()
            loss_train.backward()
            nn.utils.clip_grad_norm_(policy_params, 0.5)
            policy_opt.step()
    for p in graph_params:
        p.requires_grad_(True)

    # 2) Upper-level: Validation 데이터로 Communication Graph Generator 업데이트 (Policy 고정)
    for p in policy_params:
        p.requires_grad_(False)
    for _ in range(2):
        loss_val = compute_ppo_loss(policy, tensors, val_idx, ent_coef=0.0)
        graph_opt.zero_grad()
        loss_val.backward()
        nn.utils.clip_grad_norm_(graph_params, 0.5)
        graph_opt.step()
    for p in policy_params:
        p.requires_grad_(True)


def compute_gae(rews, vals, dones, last_value, gamma=0.99, lam=0.95):
    T = len(rews)
    vals_arr = np.array(vals, dtype=np.float32)
    rews_arr = np.array(rews, dtype=np.float32)[:, None]
    dones_arr = np.array(dones, dtype=np.float32)[:, None]

    advantages = np.zeros_like(vals_arr)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else vals_arr[t + 1]
        nonterminal = 1.0 - dones_arr[t]
        delta = rews_arr[t] + gamma * next_val * nonterminal - vals_arr[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + vals_arr
    return returns, advantages


# ==========================================
# 4. 실시간 학습 & 체크포인트 저장 루프
# ==========================================
def live_train_and_visualize(total_episodes=600, save_dir="checkpoints", render=True):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sparsity = 0.35
    env = RealisticMultiDroneEnv(
        world_size=18.0, resolution=0.3, n_agents=6,
        comm_range=7.5, wall_attenuation=2.5, sensor_range=4.5, fov_deg=115.0,
        dt=0.25, max_steps=280, goal_interval=8, grid_size=6
    )
    policy = HierarchicalCommMSP(
        env.map_channels, env.aux_dim, env.n_agents,
        grid_size=env.grid_size, sparsity=sparsity
    ).to(device)

    graph_params = list(policy.graph_gen.parameters())
    graph_param_ids = {id(p) for p in graph_params}
    policy_params = [p for p in policy.parameters() if id(p) not in graph_param_ids]

    policy_opt = torch.optim.Adam(policy_params, lr=3e-4)
    graph_opt = torch.optim.Adam(graph_params, lr=2e-4)

    rollout_target_steps = 256
    render_every_n_episodes = 10
    frame_pause = 0.002

    if render:
        plt.ion()
        fig, (ax_true, ax_exp, ax_curve) = plt.subplots(1, 3, figsize=(17.5, 5.5))
        fig.canvas.manager.set_window_title("Drone Swarm Multi-Episode PPO Training")

        true_cmap = ListedColormap(["#F8F9FA", "#212529"])
        exp_cmap = ListedColormap(["#ADB5BD", "#FFFFFF", "#FF4900"])
        extent = [0, env.world_size, env.world_size, 0]

        im_true = ax_true.imshow(env.true_map, cmap=true_cmap, vmin=0, vmax=1, extent=extent)
        im_exp = ax_exp.imshow(env.global_explored_map + 1, cmap=exp_cmap, vmin=0, vmax=2, extent=extent)

        ax_true.set_title("Floorplan, FOV Cones & RF Links", fontweight="bold")
        ax_exp.set_title("Reconstructed Map & Global Goals (★)", fontweight="bold")
        ax_curve.set_title("Exploration Performance (10-Ep Moving Avg)", fontweight="bold")
        ax_curve.set_xlabel("Episode")
        ax_curve.set_ylabel("Coverage (%)")
        ax_curve.grid(True, linestyle="--", alpha=0.5)

        agent_colors = [to_hex(plt.cm.tab10(i)) for i in range(env.n_agents)]
        num_pairs = env.n_agents * (env.n_agents - 1) // 2

        phys_lines = [ax_true.plot([], [], color="#ADB5BD", linestyle=":", linewidth=1.0, zorder=2)[0] for _ in range(num_pairs)]
        active_lines = [ax_true.plot([], [], color="#00C853", linestyle="-", linewidth=2.2, zorder=3)[0] for _ in range(num_pairs)]
        trail_lines = [ax_exp.plot([], [], color=agent_colors[i], linewidth=1.3, alpha=0.8, zorder=3)[0] for i in range(env.n_agents)]

        fov_wedges = []
        for i in range(env.n_agents):
            w = Wedge((0, 0), env.sensor_range, 0, 10, color=agent_colors[i], alpha=0.14, zorder=2)
            ax_true.add_patch(w)
            fov_wedges.append(w)

        scat_true = ax_true.scatter(env.positions[:, 1], env.positions[:, 0], c=agent_colors, s=75, edgecolors="k", zorder=4)
        scat_exp = ax_exp.scatter(env.est_positions[:, 1], env.est_positions[:, 0], c=agent_colors, s=75, edgecolors="k", zorder=4)
        scat_goals = ax_exp.scatter(env.last_goals[:, 1], env.last_goals[:, 0], c=agent_colors, marker="*", s=140, edgecolors="k", zorder=5)

        labels = [
            ax_true.text(env.positions[i, 1], env.positions[i, 0], f"{i}", color="white", fontsize=6,
                         fontweight="bold", ha="center", va="center", zorder=5)
            for i in range(env.n_agents)
        ]

        for ax in (ax_true, ax_exp):
            ax.set_xlim(0, env.world_size)
            ax.set_ylim(env.world_size, 0)
            ax.set_xlabel("Y (meters)")
            ax.set_ylabel("X (meters)")

        line_cov, = ax_curve.plot([], [], color="#FF4900", alpha=0.35, linewidth=1.2, label="Episode Coverage")
        line_ma, = ax_curve.plot([], [], color="#D50000", linewidth=2.2, label="10-Ep Moving Avg")
        ax_curve.legend(loc="upper left")

        suptitle = fig.suptitle("Initializing...", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        fov_half_deg = np.rad2deg(env.fov_rad) * 0.5

    cov_history = []
    ma_history = []
    best_ma_coverage = -1.0
    n_updates = 0

    model_config = {
        "map_channels": int(env.map_channels),
        "aux_dim": int(env.aux_dim),
        "n_agent": int(env.n_agents),
        "grid_size": int(env.grid_size),
        "sparsity": float(sparsity),
    }

    # 다중 에피소드 누적 버퍼: [sp, aux, adj, msk, reg, rpt, logp, ret, adv]
    rollout_buf = [[] for _ in range(9)]

    for ep in range(1, total_episodes + 1):
        if render and not plt.fignum_exists(fig.number):
            break

        (sp_obs, aux_obs, reg_mask), phys_adj = env.reset()
        show_this_ep = render and (ep % render_every_n_episodes == 0)

        if show_this_ep:
            im_true.set_data(env.true_map)
        trails = [[(env.positions[i, 1], env.positions[i, 0])] for i in range(env.n_agents)]

        ep_sp, ep_aux, ep_adj, ep_msk, ep_reg, ep_rpt, ep_logp, ep_val, ep_rew, ep_done = (
            [], [], [], [], [], [], [], [], [], []
        )

        while True:
            sp_t = torch.tensor(sp_obs, dtype=torch.float32, device=device).unsqueeze(0)
            aux_t = torch.tensor(aux_obs, dtype=torch.float32, device=device).unsqueeze(0)
            adj_t = torch.tensor(phys_adj, dtype=torch.float32, device=device).unsqueeze(0)
            msk_t = torch.tensor(reg_mask, dtype=torch.float32, device=device).unsqueeze(0)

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
                im_exp.set_data(env.global_explored_map + 1)
                scat_true.set_offsets(np.column_stack((env.positions[:, 1], env.positions[:, 0])))
                scat_exp.set_offsets(np.column_stack((env.est_positions[:, 1], env.est_positions[:, 0])))
                scat_goals.set_offsets(np.column_stack((info["goals"][:, 1], info["goals"][:, 0])))

                for i in range(env.n_agents):
                    labels[i].set_position((env.positions[i, 1], env.positions[i, 0]))
                    scr_deg = np.rad2deg(np.arctan2(np.cos(env.headings[i]), np.sin(env.headings[i])))
                    fov_wedges[i].set_center((env.positions[i, 1], env.positions[i, 0]))
                    fov_wedges[i].set_theta1(scr_deg - fov_half_deg)
                    fov_wedges[i].set_theta2(scr_deg + fov_half_deg)

                    trails[i].append((env.positions[i, 1], env.positions[i, 0]))
                    tx, ty = zip(*trails[i])
                    trail_lines[i].set_data(tx, ty)

                idx = 0
                active_comm = info["active_comm"]
                for i in range(env.n_agents):
                    for j in range(i + 1, env.n_agents):
                        xs = [env.positions[i, 1], env.positions[j, 1]]
                        ys = [env.positions[i, 0], env.positions[j, 0]]
                        phys_lines[idx].set_data(xs if next_adj[i, j] > 0 else [], ys if next_adj[i, j] > 0 else [])
                        active_lines[idx].set_data(xs if active_comm[i, j] > 0 else [], ys if active_comm[i, j] > 0 else [])
                        idx += 1

                sim_sec = env.step_count * env.dt
                suptitle.set_text(
                    f"Ep {ep}/{total_episodes} | Time {sim_sec:4.1f}s | "
                    f"Coverage {info['coverage']*100:5.1f}% | Updates {n_updates}"
                )
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(frame_pause)

            sp_obs, aux_obs, reg_mask, phys_adj = next_sp, next_aux, next_mask, next_adj
            if done:
                break

        # 에피소드 단위 GAE 계산 후 누적 롤아웃 버퍼에 추가
        ep_ret, ep_adv = compute_gae(ep_rew, ep_val, ep_done, last_value=0.0)
        for t in range(len(ep_rew)):
            items = [ep_sp[t], ep_aux[t], ep_adj[t], ep_msk[t], ep_reg[t], ep_rpt[t], ep_logp[t], ep_ret[t], ep_adv[t]]
            for rb, it in zip(rollout_buf, items):
                rb.append(it)

        # 충분한 샘플(256 step ≈ 8 에피소드)이 모이면 PPO 업데이트 실행
        if len(rollout_buf[7]) >= rollout_target_steps:
            ent_coef = max(0.005, 0.03 * (1.0 - ep / total_episodes))
            bilevel_ppo_update(policy, policy_params, graph_params, policy_opt, graph_opt, rollout_buf, device, ent_coef=ent_coef)
            n_updates += 1
            rollout_buf = [[] for _ in range(9)]

        current_cov = float(info["coverage"] * 100.0)
        cov_history.append(current_cov)
        ma_cov = float(np.mean(cov_history[-10:]))
        ma_history.append(ma_cov)

        # 단일 운 좋은 에피소드가 아닌 10-에피소드 이동평균 최고치 기준으로 베스트 모델 저장
        if ep >= 10 and ma_cov > best_ma_coverage:
            best_ma_coverage = ma_cov
            torch.save(
                {
                    "episode": int(ep),
                    "coverage": float(best_ma_coverage),
                    "model_state_dict": policy.state_dict(),
                    "config": model_config,
                },
                os.path.join(save_dir, "best_drone_policy.pt"),
            )

        if ep % 20 == 0 or not render:
            if ep % 20 == 0:
                print(f"Ep {ep:03d}/{total_episodes} | Cov: {current_cov:5.1f}% | 10-Ep Avg: {ma_cov:5.1f}% | Best Avg: {best_ma_coverage:5.1f}% | Updates: {n_updates}")

        if render:
            xs = np.arange(1, len(cov_history) + 1)
            line_cov.set_data(xs, cov_history)
            line_ma.set_data(xs, ma_history)
            ax_curve.relim()
            ax_curve.autoscale_view()
            if not show_this_ep:
                suptitle.set_text(
                    f"[Training] Ep {ep}/{total_episodes} | Cov {current_cov:5.1f}% | "
                    f"10-Ep Avg {ma_cov:5.1f}% (Best {best_ma_coverage:5.1f}%) | Updates {n_updates}"
                )
                fig.canvas.draw_idle()
                fig.canvas.flush_events()

    final_path = os.path.join(save_dir, "final_drone_policy.pt")
    torch.save(
        {
            "episode": int(len(cov_history)),
            "coverage": float(ma_history[-1]) if ma_history else 0.0,
            "model_state_dict": policy.state_dict(),
            "config": model_config,
        },
        final_path,
    )
    print(f"Training complete. Best 10-Ep Avg Coverage: {best_ma_coverage:.1f}% -> '{save_dir}/best_drone_policy.pt'")

    if render:
        plt.ioff()
        plt.close(fig)


# ==========================================
# 5. 저장된 모델 불러오기 및 결정론적 추론 루프
# ==========================================
def run_inference(checkpoint_path="checkpoints/best_drone_policy.pt", num_episodes=5, frame_pause=0.03):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    env = RealisticMultiDroneEnv(
        world_size=18.0, resolution=0.3, n_agents=cfg["n_agent"],
        comm_range=7.5, wall_attenuation=2.5, sensor_range=4.5, fov_deg=115.0,
        dt=0.25, max_steps=280, goal_interval=8, grid_size=cfg["grid_size"]
    )

    policy = HierarchicalCommMSP(
        cfg["map_channels"], cfg["aux_dim"], cfg["n_agent"],
        grid_size=cfg["grid_size"], sparsity=cfg["sparsity"]
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    print(f"Loaded '{checkpoint_path}' (Trained Ep {ckpt['episode']}, Saved Avg Cov {float(ckpt['coverage']):.1f}%)")

    plt.ion()
    fig, (ax_true, ax_exp) = plt.subplots(1, 2, figsize=(12.5, 5.8))
    fig.canvas.manager.set_window_title("Drone Swarm Deterministic Inference")

    true_cmap = ListedColormap(["#F8F9FA", "#212529"])
    exp_cmap = ListedColormap(["#ADB5BD", "#FFFFFF", "#FF4900"])
    extent = [0, env.world_size, env.world_size, 0]

    im_true = ax_true.imshow(env.true_map, cmap=true_cmap, vmin=0, vmax=1, extent=extent)
    im_exp = ax_exp.imshow(env.global_explored_map + 1, cmap=exp_cmap, vmin=0, vmax=2, extent=extent)

    ax_true.set_title("Floorplan, FOV Cones & RF Links", fontweight="bold")
    ax_exp.set_title("Reconstructed Map & Global Goals (★)", fontweight="bold")

    agent_colors = [to_hex(plt.cm.tab10(i)) for i in range(env.n_agents)]
    num_pairs = env.n_agents * (env.n_agents - 1) // 2

    phys_lines = [ax_true.plot([], [], color="#ADB5BD", linestyle=":", linewidth=1.0, zorder=2)[0] for _ in range(num_pairs)]
    active_lines = [ax_true.plot([], [], color="#00C853", linestyle="-", linewidth=2.2, zorder=3)[0] for _ in range(num_pairs)]
    trail_lines = [ax_exp.plot([], [], color=agent_colors[i], linewidth=1.3, alpha=0.8, zorder=3)[0] for i in range(env.n_agents)]

    fov_wedges = []
    for i in range(env.n_agents):
        w = Wedge((0, 0), env.sensor_range, 0, 10, color=agent_colors[i], alpha=0.14, zorder=2)
        ax_true.add_patch(w)
        fov_wedges.append(w)

    scat_true = ax_true.scatter(env.positions[:, 1], env.positions[:, 0], c=agent_colors, s=75, edgecolors="k", zorder=4)
    scat_exp = ax_exp.scatter(env.est_positions[:, 1], env.est_positions[:, 0], c=agent_colors, s=75, edgecolors="k", zorder=4)
    scat_goals = ax_exp.scatter(env.last_goals[:, 1], env.last_goals[:, 0], c=agent_colors, marker="*", s=140, edgecolors="k", zorder=5)

    labels = [
        ax_true.text(env.positions[i, 1], env.positions[i, 0], f"{i}", color="white", fontsize=6,
                     fontweight="bold", ha="center", va="center", zorder=5)
        for i in range(env.n_agents)
    ]

    for ax in (ax_true, ax_exp):
        ax.set_xlim(0, env.world_size)
        ax.set_ylim(env.world_size, 0)
        ax.set_xlabel("Y (meters)")
        ax.set_ylabel("X (meters)")

    suptitle = fig.suptitle("Inference Starting...", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fov_half_deg = np.rad2deg(env.fov_rad) * 0.5

    for ep in range(1, num_episodes + 1):
        if not plt.fignum_exists(fig.number):
            break

        (sp_obs, aux_obs, reg_mask), phys_adj = env.reset()
        im_true.set_data(env.true_map)
        trails = [[(env.positions[i, 1], env.positions[i, 0])] for i in range(env.n_agents)]

        while True:
            sp_t = torch.tensor(sp_obs, dtype=torch.float32, device=device).unsqueeze(0)
            aux_t = torch.tensor(aux_obs, dtype=torch.float32, device=device).unsqueeze(0)
            adj_t = torch.tensor(phys_adj, dtype=torch.float32, device=device).unsqueeze(0)
            msk_t = torch.tensor(reg_mask, dtype=torch.float32, device=device).unsqueeze(0)

            regions, points, active_rel = policy.act_deterministic(sp_t, aux_t, adj_t, msk_t)

            (sp_obs, aux_obs, reg_mask), phys_adj, _, done, info = env.step_high_level(
                regions.squeeze(0).cpu().numpy(),
                points.squeeze(0).cpu().numpy(),
                active_rel.squeeze(0).cpu().numpy(),
                use_connectivity_filter=True
            )

            im_exp.set_data(env.global_explored_map + 1)
            scat_true.set_offsets(np.column_stack((env.positions[:, 1], env.positions[:, 0])))
            scat_exp.set_offsets(np.column_stack((env.est_positions[:, 1], env.est_positions[:, 0])))
            scat_goals.set_offsets(np.column_stack((info["goals"][:, 1], info["goals"][:, 0])))

            for i in range(env.n_agents):
                labels[i].set_position((env.positions[i, 1], env.positions[i, 0]))
                scr_deg = np.rad2deg(np.arctan2(np.cos(env.headings[i]), np.sin(env.headings[i])))
                fov_wedges[i].set_center((env.positions[i, 1], env.positions[i, 0]))
                fov_wedges[i].set_theta1(scr_deg - fov_half_deg)
                fov_wedges[i].set_theta2(scr_deg + fov_half_deg)

                trails[i].append((env.positions[i, 1], env.positions[i, 0]))
                tx, ty = zip(*trails[i])
                trail_lines[i].set_data(tx, ty)

            idx = 0
            active_comm = info["active_comm"]
            for i in range(env.n_agents):
                for j in range(i + 1, env.n_agents):
                    xs = [env.positions[i, 1], env.positions[j, 1]]
                    ys = [env.positions[i, 0], env.positions[j, 0]]
                    phys_lines[idx].set_data(xs if phys_adj[i, j] > 0 else [], ys if phys_adj[i, j] > 0 else [])
                    active_lines[idx].set_data(xs if active_comm[i, j] > 0 else [], ys if active_comm[i, j] > 0 else [])
                    idx += 1

            sim_sec = env.step_count * env.dt
            status = "Connected" if info["lambda_2"] > 1e-5 else "DISCONNECTED"
            suptitle.set_text(
                f"[Inference] Ep {ep}/{num_episodes} | Time {sim_sec:4.1f}s (Step {env.step_count:03d}) | "
                f"Coverage {info['coverage']*100:5.1f}% | {status}"
            )
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(frame_pause)

            if done:
                print(
                    f"Inference Ep {ep}: Coverage = {info['coverage']*100:.1f}%, "
                    f"Steps = {env.step_count}, Lambda_2 = {info['lambda_2']:.3f}"
                )
                break

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Drone Exploration Training & Inference")
    parser.add_argument("--mode", type=str, default="both", choices=["train", "infer", "both"],
                        help="Run mode: 'train', 'infer', or 'both'")
    parser.add_argument("--episodes", type=int, default=600, help="Number of training episodes")
    parser.add_argument("--infer_episodes", type=int, default=5, help="Number of inference episodes")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best_drone_policy.pt",
                        help="Checkpoint path for inference")
    parser.add_argument("--no_render", action="store_true", help="Disable GUI during training for maximum speed")
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        live_train_and_visualize(
            total_episodes=args.episodes,
            save_dir="checkpoints",
            render=not args.no_render
        )

    if args.mode in ("infer", "both"):
        run_inference(checkpoint_path=args.ckpt, num_episodes=args.infer_episodes)