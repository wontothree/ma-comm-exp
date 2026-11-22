import os
import argparse
import heapq
from collections import deque
 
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
        max_steps=280,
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
 
        # 채널: [벽, 탐색완료, 프론티어, 현재위치, 이동궤적, 직전목표, 목표이력] -> 7채널
        self.map_channels = 7
        self.aux_dim = 7
        self.scan_at_goal = False  # True면 목표 도달 후 제자리 회전(뒤쪽 셀 관측)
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
 
    def _compute_frontier_map(self, m):
        """탐색된 자유 공간(m == 0) 중 미탐색 영역(m == -1)과 인접한 프론티어 셀 추출"""
        free = (m == 0.0)
        unknown = (m == -1.0)
        padded_unk = np.pad(unknown, 1, constant_values=False)
        adj_unknown = (
            padded_unk[:-2, 1:-1] | padded_unk[2:, 1:-1] |
            padded_unk[1:-1, :-2] | padded_unk[1:-1, 2:]
        )
        return (free & adj_unknown).astype(np.float32)
 
    def _compute_region_mask(self, m):
        """이미 98% 이상 탐색 완료된 6x6 영역을 마스킹 (단, 모든 영역이 완료되면 전체 허용)"""
        G = self.grid_size
        cell_h = self.map_dim // G
        cell_w = self.map_dim // G
        valid = np.ones(G * G, dtype=np.float32)
        for gr in range(G):
            for gc in range(G):
                patch = m[gr * cell_h:(gr + 1) * cell_h, gc * cell_w:(gc + 1) * cell_w]
                unknown_ratio = np.mean(patch == -1.0)
                if unknown_ratio < 0.02:
                    valid[gr * G + gc] = 0.0
        if np.sum(valid) == 0:
            valid[:] = 1.0
        return valid
 
    def _plan_astar_path(self, agent_idx, goal_xy):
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
        curr_p = self.est_positions[agent_idx]
        if np.linalg.norm(goal_xy - curr_p) < 0.35:
            # 목표 도달: finisher 단계에서는 제자리 회전하여 뒤쪽 셀까지 관측
            return 0.0, (0.6 * self.max_w if self.scan_at_goal else 0.0)
 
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
 
        prev_goals = self.last_goals.copy()
        self.last_goals = goals.copy()
 
        goal_quality_bonus = 0.0
        for i in range(self.n_agents):
            gr, gc = self._world_to_grid(goals[i])
            self.goal_hist_maps[i, gr, gc] = 1.0
            self._plan_astar_path(i, goals[i])
 
            r0, r1 = max(0, gr - 2), min(self.map_dim, gr + 3)
            c0, c1 = max(0, gc - 2), min(self.map_dim, gc + 3)
            local_patch = self.merged_maps[i, r0:r1, c0:c1]
            if np.any(local_patch == -1.0):
                goal_quality_bonus += 0.12
            if np.linalg.norm(goals[i] - prev_goals[i]) < 0.4:
                goal_quality_bonus -= 0.10
 
        total_reward = goal_quality_bonus
        interval_new_free = 0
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
            interval_new_free += new_free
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
                0.20 * new_free
                + 0.03 * new_wall
                + 0.04 * moved_dist
                - 0.005 * overlap_inc
                - 0.04 * collision_count
                - 0.06 * disconnected_attempts
                - 0.02
            )
 
            reached = coverage >= self.target_coverage
            if reached:
                step_reward += 30.0 + 10.0 * (1.0 - self.step_count / self.max_steps)
 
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
 
        if not done and interval_new_free == 0:
            total_reward -= 0.25
 
        return self._get_obs(), self.phys_adj.copy(), total_reward, done, info
 
    def _get_obs(self):
        spatial_list = []
        aux_list = []
        mask_list = []
        for i in range(self.n_agents):
            m = self.merged_maps[i]
            obs_ch = (m > 0.6).astype(np.float32)
            exp_ch = (m != -1.0).astype(np.float32)
            frontier_ch = self._compute_frontier_map(m)
 
            pos_ch = np.zeros((self.map_dim, self.map_dim), dtype=np.float32)
            r, c = self._world_to_grid(self.est_positions[i])
            pos_ch[r, c] = 1.0
            trace_ch = self.trace_maps[i]
            last_g_ch = np.zeros((self.map_dim, self.map_dim), dtype=np.float32)
            gr, gc = self._world_to_grid(self.last_goals[i])
            last_g_ch[gr, gc] = 1.0
            hist_g_ch = self.goal_hist_maps[i]
 
            spatial_list.append(
                np.stack([obs_ch, exp_ch, frontier_ch, pos_ch, trace_ch, last_g_ch, hist_g_ch], axis=0)
            )
            mask_list.append(self._compute_region_mask(m))
 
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
 
        return (
            np.stack(spatial_list, axis=0),
            np.stack(aux_list, axis=0),
            np.stack(mask_list, axis=0),
        )
 
 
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
# 3.5 Finisher: 실내 전체(100%) 맵핑 완료용 프론티어 탐색
# ==========================================
def _frontier_cells_8(m):
    """Known-free cells with at least one unknown cell among 8 neighbours."""
    H, W = m.shape
    free = (m == 0.0)
    unk = np.pad(m == -1.0, 1, constant_values=False)
    adj = np.zeros_like(free)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            adj |= unk[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
    return free & adj
 
 
def _bfs_dist(free_mask, start_rc):
    H, W = free_mask.shape
    dist = np.full((H, W), -1, dtype=np.int32)
    dist[start_rc] = 0
    dq = deque([start_rc])
    while dq:
        r, c = dq.popleft()
        d = dist[r, c] + 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and dist[nr, nc] < 0 and free_mask[nr, nc]:
                dist[nr, nc] = d
                dq.append((nr, nc))
    return dist
 
 
def finish_full_mapping(env, frame_cb=None, max_intervals=400, scan_dwell=3):
    """Scripted frontier exploration until true free-space coverage reaches 100%."""
    n, G = env.n_agents, env.grid_size
    cell_m = env.world_size / G
    saved = (env.max_steps, env.target_coverage, env.scan_at_goal)
    env.max_steps, env.target_coverage, env.scan_at_goal = 10**9, 1.0, True
 
    ignore = np.zeros((env.map_dim, env.map_dim), dtype=bool)  # 스캔 후에도 남은 프론티어
    dwell = np.zeros(n, dtype=np.int32)
    start_step = env.step_count
 
    def cov():
        return float(np.sum(env.global_explored_map == 0.0) / env.true_free_total)
 
    coverage = cov()
    try:
        for _ in range(max_intervals):
            if coverage >= 1.0 - 1e-9:
                break
            frontier = _frontier_cells_8(env.global_explored_map) & ~ignore
            if not frontier.any():
                if ignore.any():
                    ignore[:] = False      # 무시했던 프론티어 한 번 더 재시도
                    continue
                break
            fr_rc = np.argwhere(frontier)
            fr_xy = (fr_rc + 0.5) * env.res
            known_free = (env.global_explored_map == 0.0)
 
            regions = np.zeros(n, dtype=np.int64)
            points = np.zeros((n, 2), dtype=np.float32)
            taken = []
            for i in range(n):
                dist = _bfs_dist(known_free, env._world_to_grid(env.est_positions[i]))
                d = dist[fr_rc[:, 0], fr_rc[:, 1]].astype(np.float32)
                d[d < 0] = 1e6
                if d.min() >= 1e6:         # 시작 셀이 known free와 연결되지 않은 경우
                    d = np.linalg.norm(fr_xy - env.est_positions[i], axis=1) + 1e3
                score = d.copy()
                for t_xy in taken:         # 에이전트마다 다른 프론티어로 분산
                    score += 30.0 * (np.linalg.norm(fr_xy - t_xy, axis=1) < 2.0)
                k = int(np.argmin(score))
                tgt_xy = np.clip(fr_xy[k], 0.6, env.world_size - 0.6)
                taken.append(tgt_xy)
 
                # 도달 + 스캔했는데도 프론티어가 남음 -> 가짜 프론티어, 3x3 패치 무시
                if np.linalg.norm(tgt_xy - env.est_positions[i]) < 0.6:
                    dwell[i] += 1
                    if dwell[i] >= scan_dwell:
                        r, c = fr_rc[k]
                        ignore[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = True
                        dwell[i] = 0
                else:
                    dwell[i] = 0
 
                gr = int(np.clip(tgt_xy[0] // cell_m, 0, G - 1))
                gc = int(np.clip(tgt_xy[1] // cell_m, 0, G - 1))
                regions[i] = gr * G + gc
                points[i] = np.clip(tgt_xy / cell_m - np.array([gr, gc]), 0.02, 0.98)
 
            # 이미 연결이 끊긴 상태라면 connectivity filter가 모든 이동을 막으므로 해제
            connected = compute_algebraic_connectivity(env.phys_adj) > 1e-5
            _, _, _, _, info = env.step_high_level(
                regions, points, env.phys_adj.copy(), use_connectivity_filter=connected
            )
            coverage = info["coverage"]
            if frame_cb is not None:
                frame_cb(info)
    finally:
        env.max_steps, env.target_coverage, env.scan_at_goal = saved
 
    return {"coverage": coverage, "extra_steps": env.step_count - start_step, "complete": coverage >= 1.0 - 1e-6}
 
 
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
 
        def draw_frame(info, adj, trails, title):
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
            for i in range(env.n_agents):
                for j in range(i + 1, env.n_agents):
                    xs = [env.positions[i, 1], env.positions[j, 1]]
                    ys = [env.positions[i, 0], env.positions[j, 0]]
                    phys_lines[idx].set_data(xs if adj[i, j] > 0 else [], ys if adj[i, j] > 0 else [])
                    active_lines[idx].set_data(xs if info["active_comm"][i, j] > 0 else [], ys if info["active_comm"][i, j] > 0 else [])
                    idx += 1
            suptitle.set_text(title)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(frame_pause)
 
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
                draw_frame(
                    info, next_adj, trails,
                    f"Ep {ep}/{total_episodes} | Time {env.step_count * env.dt:4.1f}s | "
                    f"Coverage {info['coverage'] * 100:5.1f}% | Updates {n_updates}"
                )
 
            sp_obs, aux_obs, reg_mask, phys_adj = next_sp, next_aux, next_mask, next_adj
            if done:
                break
 
        # 정책이 달성한 값 (메트릭/체크포인트 기준)
        policy_steps = env.step_count
 
        # 다음 에피소드로 넘어가기 전에 실내 전체(100%) 맵핑 완료
        cb = None
        if show_this_ep:
            cb = lambda inf: draw_frame(
                inf, env.phys_adj, trails,
                f"Ep {ep} | FINISHING MAP | Coverage {inf['coverage'] * 100:5.1f}%"
            )
        fin = finish_full_mapping(env, frame_cb=cb)
        if not fin["complete"]:
            print(f"  [warn] Ep {ep}: finisher stopped at {fin['coverage'] * 100:.2f}%")
 
        # finisher 스텝은 PPO 버퍼에 저장하지 않음 (on-policy 유지)
        ep_ret, ep_adv = compute_gae(ep_rew, ep_val, ep_done, last_value=0.0)
        for t in range(len(ep_rew)):
            items = [ep_sp[t], ep_aux[t], ep_adj[t], ep_msk[t], ep_reg[t], ep_rpt[t], ep_logp[t], ep_ret[t], ep_adv[t]]
            for rb, it in zip(rollout_buf, items):
                rb.append(it)
 
        if len(rollout_buf[7]) >= rollout_target_steps:
            ent_coef = max(0.005, 0.03 * (1.0 - ep / total_episodes))
            bilevel_ppo_update(policy, policy_params, graph_params, policy_opt, graph_opt, rollout_buf, device, ent_coef=ent_coef)
            n_updates += 1
            rollout_buf = [[] for _ in range(9)]
 
        # info는 정책 단계의 마지막 info -> 정책 coverage 기록
        current_cov = float(info["coverage"] * 100.0)
        cov_history.append(current_cov)
        ma_cov = float(np.mean(cov_history[-10:]))
        ma_history.append(ma_cov)
 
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
 
        if ep % 20 == 0:
            print(
                f"Ep {ep:03d}/{total_episodes} | Policy Cov: {current_cov:5.1f}% ({policy_steps} steps) "
                f"+ finisher {fin['extra_steps']} steps | 10-Ep Avg: {ma_cov:5.1f}% | "
                f"Best Avg: {best_ma_coverage:5.1f}% | Updates: {n_updates}"
            )
 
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
# 5. 저장된 모델 불러오기 및 전체 맵핑(100%) 완료 추론 루프
# ==========================================
def run_inference(checkpoint_path="checkpoints/best_drone_policy.pt", num_episodes=5, frame_pause=0.03):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
 
    env = RealisticMultiDroneEnv(
        world_size=18.0,
        resolution=0.3,
        n_agents=cfg["n_agent"],
        comm_range=7.5,
        wall_attenuation=2.5,
        sensor_range=4.5,
        fov_deg=115.0,
        dt=0.25,
        max_steps=2000,         # 100% 맵핑 완료까지 충분히 주행하도록 상한 확대
        goal_interval=8,
        grid_size=cfg["grid_size"],
        target_coverage=1.0,    # 자유 공간 100% 탐색 완료 시 종료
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
    fig.canvas.manager.set_window_title("Drone Swarm Inference - Full 100% Indoor Mapping")
 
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
 
    def draw_frame(info, adj, trails, title):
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
        for i in range(env.n_agents):
            for j in range(i + 1, env.n_agents):
                xs = [env.positions[i, 1], env.positions[j, 1]]
                ys = [env.positions[i, 0], env.positions[j, 0]]
                phys_lines[idx].set_data(xs if adj[i, j] > 0 else [], ys if adj[i, j] > 0 else [])
                active_lines[idx].set_data(xs if info["active_comm"][i, j] > 0 else [], ys if info["active_comm"][i, j] > 0 else [])
                idx += 1
        suptitle.set_text(title)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(frame_pause)
 
    for ep in range(1, num_episodes + 1):
        if not plt.fignum_exists(fig.number):
            break
 
        (sp_obs, aux_obs, _), phys_adj = env.reset()
        im_true.set_data(env.true_map)
        trails = [[(env.positions[i, 1], env.positions[i, 0])] for i in range(env.n_agents)]
        stagnant_intervals = 0
        prev_cov = 0.0
 
        while True:
            # 6x6 영역 내 미탐색 셀(-1)이 단 1개라도 남아있으면 마스킹하지 않음
            G = env.grid_size
            cell_h, cell_w = env.map_dim // G, env.map_dim // G
            strict_masks = np.ones((env.n_agents, G * G), dtype=np.float32)
            for i in range(env.n_agents):
                m = env.merged_maps[i]
                for gr in range(G):
                    for gc in range(G):
                        patch = m[gr * cell_h:(gr + 1) * cell_h, gc * cell_w:(gc + 1) * cell_w]
                        if not np.any(patch == -1.0):
                            strict_masks[i, gr * G + gc] = 0.0
                if np.sum(strict_masks[i]) == 0:
                    strict_masks[i, :] = 1.0
 
            sp_t = torch.tensor(sp_obs, dtype=torch.float32, device=device).unsqueeze(0)
            aux_t = torch.tensor(aux_obs, dtype=torch.float32, device=device).unsqueeze(0)
            adj_t = torch.tensor(phys_adj, dtype=torch.float32, device=device).unsqueeze(0)
            msk_t = torch.tensor(strict_masks, dtype=torch.float32, device=device).unsqueeze(0)
 
            regions, points, active_rel = policy.act_deterministic(sp_t, aux_t, adj_t, msk_t)
            reg_np = regions.squeeze(0).cpu().numpy()
            pts_np = points.squeeze(0).cpu().numpy()
            rel_np = active_rel.squeeze(0).cpu().numpy()
 
            (sp_obs, aux_obs, _), phys_adj, _, done, info = env.step_high_level(
                reg_np, pts_np, rel_np, use_connectivity_filter=True
            )
 
            if info["coverage"] <= prev_cov + 1e-5:
                stagnant_intervals += 1
            else:
                stagnant_intervals = 0
            prev_cov = info["coverage"]
 
            status = "Connected" if info["lambda_2"] > 1e-5 else "DISCONNECTED"
            draw_frame(
                info, phys_adj, trails,
                f"[Full-Map Inference] Ep {ep}/{num_episodes} | Time {env.step_count * env.dt:4.1f}s "
                f"(Step {env.step_count:03d}) | Coverage {info['coverage'] * 100:5.1f}% | {status}"
            )
 
            # 정책이 끝났거나 정체되면 finisher로 남은 영역을 스크립트 방식으로 마무리
            if info["coverage"] < 1.0 - 1e-6 and (done or stagnant_intervals >= 3):
                fin = finish_full_mapping(
                    env,
                    frame_cb=lambda inf: draw_frame(
                        inf, env.phys_adj, trails,
                        f"[Finisher] Ep {ep}/{num_episodes} | Coverage {inf['coverage'] * 100:5.1f}%"
                    ),
                )
                info["coverage"] = fin["coverage"]
                if not fin["complete"]:
                    print(f"  [warn] Inference Ep {ep}: finisher stopped at {fin['coverage'] * 100:.2f}%")
                    break
 
            if info["coverage"] >= 1.0 - 1e-6:
                break
 
        print(
            f"Inference Ep {ep}: Coverage = {info['coverage'] * 100:.2f}%, "
            f"Time = {env.step_count * env.dt:.1f}s ({env.step_count} steps)"
        )
 
    plt.ioff()
    plt.show()
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Drone Exploration Training & Full-Map Inference")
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
 