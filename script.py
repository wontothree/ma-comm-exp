import os
import argparse
from collections import deque
import heapq

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from scipy.sparse.csgraph import minimum_spanning_tree
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.patches import Wedge


def count_walls_on_segment(grid, p0, p1, res):
    r0, c0 = int(p0[0] / res), int(p0[1] / res)
    r1, c1 = int(p1[0] / res), int(p1[1] / res)
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc

    walls = 0
    while True:
        if 0 <= r0 < grid.shape[0] and 0 <= c0 < grid.shape[1]:
            if grid[r0, c0] == 1:
                walls += 1
        if r0 == r1 and c0 == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r0 += sr
        if e2 < dr:
            err += dr
            c0 += sc
    return walls


def compute_algebraic_connectivity(adj):
    deg = np.diag(np.sum(adj, axis=1))
    laplacian = deg - adj
    eigvals = np.linalg.eigvalsh(laplacian)
    return float(eigvals[1]) if len(eigvals) > 1 else 0.0


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class RealisticMultiDroneEnv:
    def __init__(
        self,
        world_size=18.0,
        resolution=0.3,
        n_agents=6,
        comm_range=7.5,
        wall_attenuation=2.5,
        sensor_range=4.5,
        fov_deg=115.0,
        dt=0.25,
        max_v=1.4,
        max_w=2.2,
        drone_radius=0.25,
        odom_noise_std=0.012,
        max_steps=260,
        goal_interval=8,
        grid_size=6,
        target_coverage=0.95,
    ):
        self.world_size = world_size
        self.res = resolution
        self.map_dim = int(round(world_size / resolution))
        self.n_agents = n_agents
        self.comm_range = comm_range
        self.wall_attenuation = wall_attenuation
        self.sensor_range = sensor_range
        self.fov_rad = np.deg2rad(fov_deg)
        self.dt = dt
        self.max_v = max_v
        self.max_w = max_w
        self.drone_radius = drone_radius
        self.odom_noise_std = odom_noise_std
        self.max_steps = max_steps
        self.goal_interval = goal_interval
        self.grid_size = grid_size
        self.target_coverage = target_coverage

        # 벡터화 레이캐스팅용 사전 계산 테이블
        self.num_rays = 36
        self.rel_angles = np.linspace(-0.5 * self.fov_rad, 0.5 * self.fov_rad, self.num_rays, dtype=np.float32)
        self.ray_dists = np.arange(self.res * 0.5, self.sensor_range + 1e-5, self.res * 0.5, dtype=np.float32)

        self.map_channels = 6
        self.aux_dim = 7
        self.reset()

    def _generate_realistic_floorplan(self):
        H = W = self.map_dim
        grid = np.zeros((H, W), dtype=np.int32)
        grid[0:2, :] = grid[-2:, :] = grid[:, 0:2] = grid[:, -2:] = 1

        corridor_top = H // 2 - 4
        corridor_bot = H // 2 + 4
        grid[corridor_top, 2:-2] = 1
        grid[corridor_bot, 2:-2] = 1

        split_cols = [W // 3, (2 * W) // 3]
        for sc in split_cols:
            grid[2:corridor_top, sc] = 1
            grid[corridor_bot + 1:-2, sc] = 1

        rng = np.random
        room_x_ranges = [(3, split_cols[0] - 3), (split_cols[0] + 2, split_cols[1] - 3), (split_cols[1] + 2, W - 5)]
        for c_start, c_end in room_x_ranges:
            door_top = rng.randint(c_start, max(c_start + 1, c_end))
            door_bot = rng.randint(c_start, max(c_start + 1, c_end))
            grid[corridor_top, door_top:door_top + 3] = 0
            grid[corridor_bot, door_bot:door_bot + 3] = 0

        for _ in range(10):
            rr = rng.randint(5, H - 6)
            cc = rng.randint(5, W - 6)
            if abs(rr - corridor_top) > 3 and abs(rr - corridor_bot) > 3:
                grid[rr:rr + 2, cc:cc + 2] = 1

        return grid

    def _is_collision(self, pos):
        margin = self.drone_radius + 0.05
        if pos[0] < margin or pos[0] > self.world_size - margin or pos[1] < margin or pos[1] > self.world_size - margin:
            return True
        r_min = max(0, int((pos[0] - self.drone_radius) / self.res))
        r_max = min(self.map_dim - 1, int((pos[0] + self.drone_radius) / self.res))
        c_min = max(0, int((pos[1] - self.drone_radius) / self.res))
        c_max = min(self.map_dim - 1, int((pos[1] + self.drone_radius) / self.res))
        return np.any(self.true_map[r_min:r_max + 1, c_min:c_max + 1] == 1)

    def _get_phys_adj(self, positions):
        adj = np.zeros((self.n_agents, self.n_agents), dtype=np.float32)
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                dist = np.linalg.norm(positions[i] - positions[j])
                if dist > self.comm_range:
                    continue
                n_walls = count_walls_on_segment(self.true_map, positions[i], positions[j], self.res)
                if dist + n_walls * self.wall_attenuation <= self.comm_range:
                    adj[i, j] = adj[j, i] = 1.0
        return adj

    def reset(self):
        self.step_count = 0
        self.true_map = self._generate_realistic_floorplan()
        self.true_free_total = max(int(np.sum(self.true_map == 0)), 1)

        self.agent_maps = np.full((self.n_agents, self.map_dim, self.map_dim), -1.0, dtype=np.float32)
        self.merged_maps = np.full((self.n_agents, self.map_dim, self.map_dim), -1.0, dtype=np.float32)
        self.global_explored_map = np.full((self.map_dim, self.map_dim), -1.0, dtype=np.float32)

        self.trace_maps = np.zeros((self.n_agents, self.map_dim, self.map_dim), dtype=np.float32)
        self.goal_hist_maps = np.zeros((self.n_agents, self.map_dim, self.map_dim), dtype=np.float32)

        corridor_x = self.world_size * 0.5
        positions = []
        for k in range(self.n_agents):
            px = corridor_x + np.random.uniform(-0.6, 0.6)
            py = 2.5 + k * 1.1
            cand = np.array([px, py], dtype=np.float32)
            while self._is_collision(cand):
                cand[0] += np.random.uniform(-0.3, 0.3)
                cand[1] += 0.2
            positions.append(cand)

        self.positions = np.array(positions, dtype=np.float32)
        self.est_positions = self.positions.copy()
        self.headings = np.random.uniform(-np.pi, np.pi, size=self.n_agents).astype(np.float32)
        self.velocities = np.zeros((self.n_agents, 2), dtype=np.float32)
        self.last_goals = self.positions.copy()
        self.cached_paths = [[] for _ in range(self.n_agents)]

        for i in range(self.n_agents):
            r, c = self._world_to_grid(self.est_positions[i])
            self.trace_maps[i, r, c] = 1.0

        self.phys_adj = self._get_phys_adj(self.positions)
        self._sense_fov_rays_vectorized()
        self.merge_maps_by_comm(self.phys_adj)
        return self._get_obs(), self.phys_adj.copy()

    def _world_to_grid(self, pos):
        r = int(np.clip(pos[0] / self.res, 0, self.map_dim - 1))
        c = int(np.clip(pos[1] / self.res, 0, self.map_dim - 1))
        return r, c

    def _sense_fov_rays_vectorized(self):
        """NumPy 행렬 연산으로 모든 드론의 전방 FOV 레이캐스팅을 한 번에 계산"""
        prev_global = self.global_explored_map.copy()
        prev_agent_maps = self.agent_maps.copy()

        angles = self.headings[:, None] + self.rel_angles[None, :]
        cos_a = np.cos(angles)[:, :, None]
        sin_a = np.sin(angles)[:, :, None]
        dists = self.ray_dists[None, None, :]

        wx = self.positions[:, 0:1, None] + dists * cos_a
        wy = self.positions[:, 1:2, None] + dists * sin_a
        tr = np.floor(wx / self.res).astype(np.int32)
        tc = np.floor(wy / self.res).astype(np.int32)

        ex = self.est_positions[:, 0:1, None] + dists * cos_a
        ey = self.est_positions[:, 1:2, None] + dists * sin_a
        er = np.floor(ex / self.res).astype(np.int32)
        ec = np.floor(ey / self.res).astype(np.int32)

        in_bounds = (tr >= 0) & (tr < self.map_dim) & (tc >= 0) & (tc < self.map_dim)
        tr_c = np.clip(tr, 0, self.map_dim - 1)
        tc_c = np.clip(tc, 0, self.map_dim - 1)

        blocked = (~in_bounds) | (self.true_map[tr_c, tc_c] == 1)
        prev_blocked = np.zeros_like(blocked)
        prev_blocked[:, :, 1:] = np.cumsum(blocked[:, :, :-1], axis=2) > 0
        valid = in_bounds & (~prev_blocked)

        is_wall = (self.true_map[tr_c, tc_c] == 1)
        for i in range(self.n_agents):
            v_i = valid[i]
            w_i = is_wall[i]
            self.global_explored_map[tr_c[i][v_i & (~w_i)], tc_c[i][v_i & (~w_i)]] = 0.0
            self.global_explored_map[tr_c[i][v_i & w_i], tc_c[i][v_i & w_i]] = 1.0

            er_i, ec_i = er[i], ec[i]
            e_in = v_i & (er_i >= 0) & (er_i < self.map_dim) & (ec_i >= 0) & (ec_i < self.map_dim)
            self.agent_maps[i, er_i[e_in & (~w_i)], ec_i[e_in & (~w_i)]] = 0.0
            self.agent_maps[i, er_i[e_in & w_i], ec_i[e_in & w_i]] = 1.0

        new_free = int(np.sum((prev_global == -1.0) & (self.global_explored_map == 0.0)))
        new_wall = int(np.sum((prev_global == -1.0) & (self.global_explored_map == 1.0)))

        already_seen_team = (prev_global != -1.0)[None, :, :]
        newly_seen_agents = (prev_agent_maps == -1.0) & (self.agent_maps != -1.0)
        overlap_inc = int(np.sum(newly_seen_agents & already_seen_team))

        return new_free, new_wall, overlap_inc

    def merge_maps_by_comm(self, comm_adj):
        for i in range(self.n_agents):
            merged = self.agent_maps[i].copy()
            neighbors = np.where(comm_adj[i] > 0)[0]
            for j in neighbors:
                known_j = self.agent_maps[j] != -1.0
                merged[known_j] = np.maximum(merged[known_j], self.agent_maps[j][known_j])
            self.merged_maps[i] = merged

    def _plan_astar_path(self, agent_idx, goal_xy):
        """목표가 바뀔 때 1회만 호출되는 A* 경로 계획"""
        start_rc = self._world_to_grid(self.est_positions[agent_idx])
        goal_rc = self._world_to_grid(goal_xy)
        m = self.merged_maps[agent_idx]
        H, W = self.map_dim, self.map_dim

        wall_bin = (m > 0.6).astype(np.float32)
        padded = np.pad(wall_bin, 1)
        near_wall = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2] + padded[1:-1, 2:] +
            padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) > 0

        open_heap = [(np.hypot(start_rc[0] - goal_rc[0], start_rc[1] - goal_rc[1]), 0.0, start_rc)]
        came_from = {}
        g_score = {start_rc: 0.0}
        best_node = start_rc
        best_h = np.hypot(start_rc[0] - goal_rc[0], start_rc[1] - goal_rc[1])

        neighbors_8 = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)
        )

        iters = 0
        while open_heap and iters < 450:
            iters += 1
            _, g, curr = heapq.heappop(open_heap)
            if curr == goal_rc:
                best_node = goal_rc
                break
            h = np.hypot(curr[0] - goal_rc[0], curr[1] - goal_rc[1])
            if h < best_h:
                best_h = h
                best_node = curr

            cr, cc = curr
            for dr, dc, cost in neighbors_8:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < H and 0 <= nc < W and wall_bin[nr, nc] == 0:
                    ng = g + cost + (0.6 if near_wall[nr, nc] else 0.0)
                    if ng < g_score.get((nr, nc), 1e9):
                        g_score[(nr, nc)] = ng
                        came_from[(nr, nc)] = curr
                        heapq.heappush(open_heap, (ng + np.hypot(nr - goal_rc[0], nc - goal_rc[1]), ng, (nr, nc)))

        path = []
        curr = best_node
        while curr in came_from:
            path.append(np.array([(curr[0] + 0.5) * self.res, (curr[1] + 0.5) * self.res], dtype=np.float32))
            curr = came_from[curr]
        path.reverse()
        self.cached_paths[agent_idx] = path

    def _pure_pursuit_from_cache(self, agent_idx, goal_xy):
        """캐싱된 경로 리스트를 따라가는 고속 Pure Pursuit 제어기"""
        curr_p = self.est_positions[agent_idx]
        if np.linalg.norm(goal_xy - curr_p) < 0.35:
            return 0.0, 0.0

        path = self.cached_paths[agent_idx]
        while len(path) > 1 and np.linalg.norm(path[0] - curr_p) < 0.45:
            path.pop(0)

        wp_xy = path[min(2, len(path) - 1)] if len(path) > 0 else goal_xy
        vec = wp_xy - curr_p
        target_angle = np.arctan2(vec[1], vec[0])
        alpha = wrap_angle(target_angle - self.headings[agent_idx])

        w_cmd = np.clip(2.4 * alpha, -self.max_w, self.max_w)
        v_cmd = np.clip(self.max_v * max(0.15, np.cos(alpha)), 0.0, self.max_v)
        return float(v_cmd), float(w_cmd)

    def decode_hierarchical_goals(self, regions, points):
        G = self.grid_size
        cell_m = self.world_size / G
        goals = np.zeros((self.n_agents, 2), dtype=np.float32)
        for i in range(self.n_agents):
            g = int(regions[i])
            gr, gc = g // G, g % G
            px, py = float(points[i, 0]), float(points[i, 1])
            goals[i] = [
                np.clip((gr + px) * cell_m, 0.6, self.world_size - 0.6),
                np.clip((gc + py) * cell_m, 0.6, self.world_size - 0.6),
            ]
        return goals

    def step_high_level(self, regions, points, active_comm_adj, use_connectivity_filter=True):
        self.merge_maps_by_comm(active_comm_adj)
        goals = self.decode_hierarchical_goals(regions, points)
        self.last_goals = goals.copy()

        for i in range(self.n_agents):
            gr, gc = self._world_to_grid(goals[i])
            self.goal_hist_maps[i, gr, gc] = 1.0
            self._plan_astar_path(i, goals[i])

        total_reward = 0.0
        done = False
        info = {}

        for _ in range(self.goal_interval):
            self.step_count += 1
            disconnected_attempts = 0
            collision_count = 0
            old_positions = self.positions.copy()

            for i in range(self.n_agents):
                v_cmd, w_cmd = self._pure_pursuit_from_cache(i, goals[i])

                v = 0.65 * self.velocities[i, 0] + 0.35 * v_cmd
                w = 0.65 * self.velocities[i, 1] + 0.35 * w_cmd
                self.velocities[i] = [v, w]

                new_theta = wrap_angle(self.headings[i] + w * self.dt)
                dx = v * np.cos(new_theta) * self.dt
                dy = v * np.sin(new_theta) * self.dt
                cand_p = self.positions[i] + np.array([dx, dy], dtype=np.float32)

                self.headings[i] = new_theta
                wall_hit = self._is_collision(cand_p)
                drone_hit = any(
                    np.linalg.norm(cand_p - self.positions[j]) < 2.0 * self.drone_radius
                    for j in range(self.n_agents) if j != i
                )

                if wall_hit or drone_hit:
                    collision_count += 1
                    self.velocities[i, 0] = 0.0
                else:
                    cand_positions = self.positions.copy()
                    cand_positions[i] = cand_p
                    cand_adj = self._get_phys_adj(cand_positions)
                    if use_connectivity_filter and compute_algebraic_connectivity(cand_adj) <= 1e-5:
                        disconnected_attempts += 1
                        self.velocities[i, 0] = 0.0
                    else:
                        self.positions = cand_positions
                        self.phys_adj = cand_adj
                        noise = np.random.normal(0.0, self.odom_noise_std, size=2).astype(np.float32)
                        self.est_positions[i] = self.est_positions[i] + np.array([dx, dy], dtype=np.float32) + noise

            self.trace_maps *= 0.94
            for i in range(self.n_agents):
                er, ec = self._world_to_grid(self.est_positions[i])
                self.trace_maps[i, er, ec] = 1.0

            new_free, new_wall, overlap_inc = self._sense_fov_rays_vectorized()
            valid_active = active_comm_adj * self.phys_adj
            self.merge_maps_by_comm(valid_active)

            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    if valid_active[i, j] > 0:
                        corr = 0.08 * ((self.positions[j] - self.positions[i]) - (self.est_positions[j] - self.est_positions[i]))
                        self.est_positions[i] -= corr
                        self.est_positions[j] += corr

            lambda_2 = compute_algebraic_connectivity(self.phys_adj)
            coverage = float(np.sum(self.global_explored_map == 0.0) / self.true_free_total)
            moved_dist = np.sum(np.linalg.norm(self.positions - old_positions, axis=1))

            step_reward = (
                0.15 * new_free
                + 0.02 * new_wall
                + 0.03 * moved_dist
                - 0.008 * overlap_inc
                - 0.05 * collision_count
                - 0.08 * disconnected_attempts
                - 0.02
            )

            reached = coverage >= self.target_coverage
            if reached:
                step_reward += 20.0 + 6.0 * (1.0 - self.step_count / self.max_steps)

            total_reward += step_reward
            done = (self.step_count >= self.max_steps) or reached or (lambda_2 <= 1e-5)
            info = {
                "coverage": coverage,
                "lambda_2": lambda_2,
                "goals": goals.copy(),
                "active_comm": valid_active.copy(),
            }
            if done:
                break

        return self._get_obs(), self.phys_adj.copy(), total_reward, done, info

    def _get_obs(self):
        spatial_list = []
        aux_list = []
        for i in range(self.n_agents):
            m = self.merged_maps[i]
            obs_ch = (m > 0.6).astype(np.float32)
            exp_ch = (m != -1.0).astype(np.float32)
            pos_ch = np.zeros((self.map_dim, self.map_dim), dtype=np.float32)
            r, c = self._world_to_grid(self.est_positions[i])
            pos_ch[r, c] = 1.0
            trace_ch = self.trace_maps[i]
            last_g_ch = np.zeros((self.map_dim, self.map_dim), dtype=np.float32)
            gr, gc = self._world_to_grid(self.last_goals[i])
            last_g_ch[gr, gc] = 1.0
            hist_g_ch = self.goal_hist_maps[i]

            spatial_list.append(np.stack([obs_ch, exp_ch, pos_ch, trace_ch, last_g_ch, hist_g_ch], axis=0))

            deg = np.sum(self.phys_adj[i]) / max(self.n_agents - 1, 1)
            th = self.headings[i]
            aux_list.append(np.array([
                self.est_positions[i, 0] / self.world_size,
                self.est_positions[i, 1] / self.world_size,
                np.cos(th),
                np.sin(th),
                deg,
                (self.last_goals[i, 0] - self.est_positions[i, 0]) / self.world_size,
                (self.last_goals[i, 1] - self.est_positions[i, 1]) / self.world_size,
            ], dtype=np.float32))

        return (np.stack(spatial_list, axis=0), np.stack(aux_list, axis=0))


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
        self.point_mean = nn.Sequential(nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, 2))
        self.point_logstd = nn.Parameter(torch.zeros(1, 1, 2) - 0.5)
        self.value_head = nn.Sequential(nn.Linear(n_embd, n_embd), nn.GELU(), nn.Linear(n_embd, 1))

    def _encode_spatial_grid(self, spatial_obs, aux_obs):
        b, n, c, h, w = spatial_obs.shape
        feat_map = self.cnn(spatial_obs.reshape(b * n, c, h, w))
        grid_tokens = feat_map.flatten(2).transpose(1, 2).reshape(b, n, self.g2, self.n_embd)
        aux_emb = self.aux_proj(aux_obs).unsqueeze(2)
        return grid_tokens + aux_emb + self.grid_pos_emb

    def forward(self, spatial_obs, aux_obs, phys_adj_mask, exact_graph=False):
        grid_tokens = self._encode_spatial_grid(spatial_obs, aux_obs)
        node_summary = grid_tokens.mean(dim=2)
        relations = self.graph_gen(node_summary, phys_adj_mask, exact=exact_graph)
        rel_embed = self.edges_embed(relations.long())

        x = grid_tokens
        for blk in self.blocks:
            x = blk(x, rel_embed, relations)

        region_logits = self.region_head(x).squeeze(-1)
        pooled = x.mean(dim=2)
        pt_mu = self.point_mean(pooled)
        pt_std = torch.exp(self.point_logstd).expand_as(pt_mu)
        values = self.value_head(pooled).squeeze(-1)
        return region_logits, pt_mu, pt_std, values, relations

    @torch.no_grad()
    def act(self, spatial_obs, aux_obs, phys_adj_mask):
        """학습용: 확률 분포에서 샘플링하여 탐험 수행"""
        region_logits, pt_mu, pt_std, values, relations = self.forward(
            spatial_obs, aux_obs, phys_adj_mask, exact_graph=True
        )
        reg_dist = Categorical(logits=region_logits)
        regions = reg_dist.sample()
        pt_dist = Normal(pt_mu, pt_std)
        raw_pts = pt_dist.sample()
        points = torch.sigmoid(raw_pts)
        log_prob = reg_dist.log_prob(regions) + pt_dist.log_prob(raw_pts).sum(dim=-1)
        return regions, raw_pts, points, log_prob, values, relations

    @torch.no_grad()
    def act_deterministic(self, spatial_obs, aux_obs, phys_adj_mask):
        """추론용: 최대 확률 영역(argmax) 및 평균 좌표(pt_mu)를 결정론적으로 선택"""
        region_logits, pt_mu, _, _, relations = self.forward(
            spatial_obs, aux_obs, phys_adj_mask, exact_graph=True
        )
        regions = torch.argmax(region_logits, dim=-1)
        points = torch.sigmoid(pt_mu)
        return regions, points, relations

    def evaluate_actions(self, spatial_obs, aux_obs, phys_adj_mask, regions, raw_pts):
        region_logits, pt_mu, pt_std, values, _ = self.forward(
            spatial_obs, aux_obs, phys_adj_mask, exact_graph=False
        )
        reg_dist = Categorical(logits=region_logits)
        pt_dist = Normal(pt_mu, pt_std)
        log_prob = reg_dist.log_prob(regions) + pt_dist.log_prob(raw_pts).sum(dim=-1)
        entropy = (reg_dist.entropy() + pt_dist.entropy().sum(dim=-1)).mean()
        return values, log_prob, entropy


def compute_ppo_loss(policy, batch, device, ent_coef=0.02):
    sp_t, aux_t, adj_t, reg_t, rpt_t, old_logp, ret_t, adv_t = [
        torch.tensor(np.array(x), dtype=torch.long if idx == 3 else torch.float32, device=device)
        for idx, x in enumerate(batch)
    ]
    v_pred, logp, entropy = policy.evaluate_actions(sp_t, aux_t, adj_t, reg_t, rpt_t)
    ratio = torch.exp(logp - old_logp)
    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
    return -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(v_pred, ret_t) - ent_coef * entropy


def bilevel_ppo_update(policy, policy_opt, graph_opt, buf, last_value, device, gamma=0.99, lam=0.95):
    sp_b, aux_b, adj_b, reg_b, rpt_b, logp_b, val_b, rew_b, done_b = buf
    T = len(rew_b)
    if T < 2:
        return

    vals = np.array(val_b)
    rews = np.array(rew_b)[:, None]
    dones = np.array(done_b)[:, None]

    advantages = np.zeros_like(vals)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else vals[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rews[t] + gamma * next_val * nonterminal - vals[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + vals
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    split = max(1, T // 2)
    full_tensors = [sp_b, aux_b, adj_b, reg_b, rpt_b, logp_b, returns, advantages]
    train_batch = [item[:split] for item in full_tensors]
    val_batch = [item[split:] for item in full_tensors] if T - split >= 1 else train_batch

    for _ in range(2):
        loss_train = compute_ppo_loss(policy, train_batch, device)
        policy_opt.zero_grad()
        loss_train.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        policy_opt.step()

        loss_val = compute_ppo_loss(policy, val_batch, device)
        graph_opt.zero_grad()
        loss_val.backward()
        nn.utils.clip_grad_norm_(policy.graph_gen.parameters(), 0.5)
        graph_opt.step()


# ==========================================
# 4. 실시간 학습 & 체크포인트 저장 루프
# ==========================================
def live_train_and_visualize(total_episodes=300, save_dir="checkpoints"):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sparsity = 0.35
    env = RealisticMultiDroneEnv(
        world_size=18.0, resolution=0.3, n_agents=6,
        comm_range=7.5, wall_attenuation=2.5, sensor_range=4.5, fov_deg=115.0,
        dt=0.25, max_steps=260, goal_interval=8, grid_size=6
    )
    policy = HierarchicalCommMSP(
        env.map_channels, env.aux_dim, env.n_agents,
        grid_size=env.grid_size, sparsity=sparsity
    ).to(device)

    graph_params = list(policy.graph_gen.parameters())
    graph_param_ids = {id(p) for p in graph_params}
    policy_params = [p for p in policy.parameters() if id(p) not in graph_param_ids]

    policy_opt = torch.optim.Adam(policy_params, lr=4e-4)
    graph_opt = torch.optim.Adam(graph_params, lr=3e-4)

    update_interval = 16
    render_every_n_episodes = 3
    frame_pause = 0.005

    plt.ion()
    fig, (ax_true, ax_exp, ax_curve) = plt.subplots(1, 3, figsize=(17.5, 5.5))
    fig.canvas.manager.set_window_title("Fast Realistic Drone Swarm: Vectorized Raycast + Cached A*")

    true_cmap = ListedColormap(["#F8F9FA", "#212529"])
    exp_cmap = ListedColormap(["#ADB5BD", "#FFFFFF", "#FF4900"])
    extent = [0, env.world_size, env.world_size, 0]

    im_true = ax_true.imshow(env.true_map, cmap=true_cmap, vmin=0, vmax=1, extent=extent)
    im_exp = ax_exp.imshow(env.global_explored_map + 1, cmap=exp_cmap, vmin=0, vmax=2, extent=extent)

    ax_true.set_title("Floorplan, FOV Cones & RF Links", fontweight="bold")
    ax_exp.set_title("Reconstructed Map & Global Goals (★)", fontweight="bold")
    ax_curve.set_title("Exploration Performance", fontweight="bold")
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

    cov_history = []
    best_coverage = -1.0
    line_cov, = ax_curve.plot([], [], color="#FF4900", linewidth=2, label="Coverage (%)")
    ax_curve.legend(loc="upper left")

    suptitle = fig.suptitle("Initializing...", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    n_updates = 0
    fov_half_deg = np.rad2deg(env.fov_rad) * 0.5
    model_config = {
        "map_channels": int(env.map_channels),
        "aux_dim": int(env.aux_dim),
        "n_agent": int(env.n_agents),
        "grid_size": int(env.grid_size),
        "sparsity": float(sparsity),
    }

    for ep in range(1, total_episodes + 1):
        if not plt.fignum_exists(fig.number):
            break

        (sp_obs, aux_obs), phys_adj = env.reset()
        show_this_ep = (ep % render_every_n_episodes == 0)

        if show_this_ep:
            im_true.set_data(env.true_map)
        trails = [[(env.positions[i, 1], env.positions[i, 0])] for i in range(env.n_agents)]
        buf = [[] for _ in range(9)]

        while True:
            sp_t = torch.tensor(sp_obs, dtype=torch.float32, device=device).unsqueeze(0)
            aux_t = torch.tensor(aux_obs, dtype=torch.float32, device=device).unsqueeze(0)
            adj_t = torch.tensor(phys_adj, dtype=torch.float32, device=device).unsqueeze(0)

            regions, raw_pts, points, log_probs, values, active_rel = policy.act(sp_t, aux_t, adj_t)

            reg_np = regions.squeeze(0).cpu().numpy()
            rpt_np = raw_pts.squeeze(0).cpu().numpy()
            pts_np = points.squeeze(0).cpu().numpy()
            rel_np = active_rel.squeeze(0).cpu().numpy()

            (next_sp, next_aux), next_adj, reward, done, info = env.step_high_level(
                reg_np, pts_np, rel_np, use_connectivity_filter=True
            )

            items = [
                sp_obs, aux_obs, phys_adj, reg_np, rpt_np,
                log_probs.squeeze(0).cpu().numpy(),
                values.squeeze(0).cpu().numpy(),
                reward, float(done)
            ]
            for b, item in zip(buf, items):
                b.append(item)

            if len(buf[7]) >= update_interval or done:
                if done:
                    last_value = 0.0
                else:
                    with torch.no_grad():
                        nsp_t = torch.tensor(next_sp, dtype=torch.float32, device=device).unsqueeze(0)
                        naux_t = torch.tensor(next_aux, dtype=torch.float32, device=device).unsqueeze(0)
                        nadj_t = torch.tensor(next_adj, dtype=torch.float32, device=device).unsqueeze(0)
                        _, _, _, nv, _ = policy.forward(nsp_t, naux_t, nadj_t, exact_graph=True)
                        last_value = nv.squeeze(0).cpu().numpy()

                bilevel_ppo_update(policy, policy_opt, graph_opt, buf, last_value, device)
                n_updates += 1
                buf = [[] for _ in range(9)]

            if show_this_ep:
                im_exp.set_data(env.global_explored_map + 1)
                true_yx = np.column_stack((env.positions[:, 1], env.positions[:, 0]))
                est_yx = np.column_stack((env.est_positions[:, 1], env.est_positions[:, 0]))
                goal_yx = np.column_stack((info["goals"][:, 1], info["goals"][:, 0]))

                scat_true.set_offsets(true_yx)
                scat_exp.set_offsets(est_yx)
                scat_goals.set_offsets(goal_yx)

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
                status = "Connected" if info["lambda_2"] > 1e-5 else "DISCONNECTED"
                suptitle.set_text(
                    f"Ep {ep}/{total_episodes} | Time {sim_sec:4.1f}s (Step {env.step_count:03d}) | "
                    f"Coverage {info['coverage']*100:5.1f}% | {status} | Updates {n_updates}"
                )
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(frame_pause)

            sp_obs, aux_obs, phys_adj = next_sp, next_aux, next_adj
            if done:
                break

        current_cov = float(info["coverage"] * 100.0)
        cov_history.append(current_cov)

        # 최고 커버리지 달성 시 베스트 모델 저장 (순수 Python float로 캐스팅하여 weights_only=True 호환)
        if current_cov > best_coverage:
            best_coverage = float(current_cov)
            torch.save(
                {
                    "episode": int(ep),
                    "coverage": float(best_coverage),
                    "model_state_dict": policy.state_dict(),
                    "config": model_config,
                },
                os.path.join(save_dir, "best_drone_policy.pt"),
            )

        xs = np.arange(1, len(cov_history) + 1)
        line_cov.set_data(xs, cov_history)
        ax_curve.relim()
        ax_curve.autoscale_view()
        if not show_this_ep:
            suptitle.set_text(
                f"[Fast Training] Ep {ep}/{total_episodes} | Last Coverage {current_cov:5.1f}% "
                f"(Best {best_coverage:5.1f}%) | Updates {n_updates}"
            )
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

    # 최종 에피소드 모델 저장
    final_path = os.path.join(save_dir, "final_drone_policy.pt")
    torch.save(
        {
            "episode": int(len(cov_history)),
            "coverage": float(cov_history[-1]) if cov_history else 0.0,
            "model_state_dict": policy.state_dict(),
            "config": model_config,
        },
        final_path,
    )
    print(f"Training complete. Best coverage: {best_coverage:.1f}% -> saved to '{save_dir}/best_drone_policy.pt'")

    plt.ioff()
    plt.close(fig)


# ==========================================
# 5. 저장된 모델 불러오기 및 결정론적 추론 루프
# ==========================================
def run_inference(checkpoint_path="checkpoints/best_drone_policy.pt", num_episodes=5, frame_pause=0.03):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # weights_only=False: 기존에 numpy scalar가 포함된 체크포인트도 안전하게 로드
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    env = RealisticMultiDroneEnv(
        world_size=18.0, resolution=0.3, n_agents=cfg["n_agent"],
        comm_range=7.5, wall_attenuation=2.5, sensor_range=4.5, fov_deg=115.0,
        dt=0.25, max_steps=260, goal_interval=8, grid_size=cfg["grid_size"]
    )

    policy = HierarchicalCommMSP(
        cfg["map_channels"], cfg["aux_dim"], cfg["n_agent"],
        grid_size=cfg["grid_size"], sparsity=cfg["sparsity"]
    ).to(device)
    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    print(f"Loaded '{checkpoint_path}' (Trained Ep {ckpt['episode']}, Saved Cov {float(ckpt['coverage']):.1f}%)")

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

        (sp_obs, aux_obs), phys_adj = env.reset()
        im_true.set_data(env.true_map)
        trails = [[(env.positions[i, 1], env.positions[i, 0])] for i in range(env.n_agents)]

        while True:
            sp_t = torch.tensor(sp_obs, dtype=torch.float32, device=device).unsqueeze(0)
            aux_t = torch.tensor(aux_obs, dtype=torch.float32, device=device).unsqueeze(0)
            adj_t = torch.tensor(phys_adj, dtype=torch.float32, device=device).unsqueeze(0)

            regions, points, active_rel = policy.act_deterministic(sp_t, aux_t, adj_t)

            (sp_obs, aux_obs), phys_adj, _, done, info = env.step_high_level(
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
                        help="Run mode: 'train', 'infer', or 'both' (train then infer)")
    parser.add_argument("--episodes", type=int, default=300, help="Number of training episodes")
    parser.add_argument("--infer_episodes", type=int, default=5, help="Number of inference episodes")
    parser.add_argument("--ckpt", type=str, default="checkpoints/best_drone_policy.pt",
                        help="Checkpoint path for inference")
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        live_train_and_visualize(total_episodes=args.episodes, save_dir="checkpoints")

    if args.mode in ("infer", "both"):
        run_inference(checkpoint_path=args.ckpt, num_episodes=args.infer_episodes)