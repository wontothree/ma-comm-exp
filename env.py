"""
Multi-drone cooperative exploration environment (refactored).
 
Conventions
-----------
* World positions are [row_axis, col_axis] in meters (pos[0] -> grid row, pos[1] -> grid col).
* Agent-map cell values: -1 = unknown, 0 = free, 1 = wall.
* Action is hierarchical: (region index in a grid_size x grid_size layout, point inside the region).
 
Map types (map_type argument)
-----------------------------
"open"           : empty room (easiest, good for debugging)
"pillars"        : empty room with scattered 2x2 pillars
"four_rooms"     : four rooms around an open central hub, one door per arm
"corridor_rooms" : central corridor with 6 rooms (the original layout)
"random"         : picks one of the above on every reset()
A tuple/list of names also works, e.g. map_type=("open", "pillars").
"""
import heapq
from collections import deque
 
import numpy as np
 
BASE_MAP_TYPES = ("open", "pillars", "four_rooms", "corridor_rooms")
DEFAULT_OBSTACLES = {"open": 0, "pillars": 8, "four_rooms": 0, "corridor_rooms": 4}
 
 
# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def count_walls_on_segment(grid, p0, p1, res):
    """Bresenham walk between two world points; returns number of wall cells crossed."""
    r0, c0 = int(p0[0] / res), int(p0[1] / res)
    r1, c1 = int(p1[0] / res), int(p1[1] / res)
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
 
    walls = 0
    while True:
        if 0 <= r0 < grid.shape[0] and 0 <= c0 < grid.shape[1] and grid[r0, c0] == 1:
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
    """Second-smallest Laplacian eigenvalue (lambda_2). A single node counts as connected."""
    n = adj.shape[0]
    if n < 2:
        return 1.0
    laplacian = np.diag(np.sum(adj, axis=1)) - adj
    return float(np.linalg.eigvalsh(laplacian)[1])
 
 
def connected_components(adj):
    """List of node-index lists, one per connected component of the graph."""
    n = adj.shape[0]
    seen = np.zeros(n, dtype=bool)
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        comp, queue = [], deque([s])
        seen[s] = True
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in np.where(adj[u] > 0)[0]:
                if not seen[v]:
                    seen[v] = True
                    queue.append(int(v))
        comps.append(comp)
    return comps
 
 
def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi
 
 
def _dilate(mask, r):
    """Binary dilation with a (2r+1)x(2r+1) square kernel."""
    H, W = mask.shape
    padded = np.pad(mask, r)
    out = np.zeros_like(mask)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            out |= padded[r + dr:r + dr + H, r + dc:r + dc + W]
    return out
 
 
# --------------------------------------------------------------------------- #
# Floorplan generation
# --------------------------------------------------------------------------- #
class FloorplanGenerator:
    """Builds square occupancy grids (1 = wall). Every returned map is fully reachable
    from its central seed cell, so the coverage target is always attainable."""
 
    def __init__(self, map_dim, door_width=5, corridor_half_width=4, n_obstacles=None):
        self.D = map_dim
        self.door_width = door_width
        self.corridor_half_width = corridor_half_width
        self.n_obstacles = n_obstacles  # None -> per-map default
 
    def generate(self, map_type, rng):
        D = self.D
        grid = np.zeros((D, D), dtype=np.int32)
        grid[0:2, :] = grid[-2:, :] = grid[:, 0:2] = grid[:, -2:] = 1
 
        getattr(self, f"_build_{map_type}")(grid, rng)
 
        n_obs = DEFAULT_OBSTACLES[map_type] if self.n_obstacles is None else self.n_obstacles
        self._add_obstacles(grid, rng, n_obs)
        return self._keep_reachable(grid)
 
    # ---- layouts ---------------------------------------------------------- #
    def _build_open(self, grid, rng):
        pass
 
    def _build_pillars(self, grid, rng):
        pass  # obstacles are added afterwards
 
    def _build_four_rooms(self, grid, rng):
        D, dw = self.D, self.door_width
        mid, hub = D // 2, self.door_width + 1  # open hub around the center
        self._wall_with_door(grid, rng, mid, 2, mid - hub, vertical=True)
        self._wall_with_door(grid, rng, mid, mid + hub, D - 2, vertical=True)
        self._wall_with_door(grid, rng, mid, 2, mid - hub, vertical=False)
        self._wall_with_door(grid, rng, mid, mid + hub, D - 2, vertical=False)
 
    def _build_corridor_rooms(self, grid, rng):
        D, dw, half = self.D, self.door_width, self.corridor_half_width
        top, bot = D // 2 - half, D // 2 + half
        grid[top, 2:-2] = 1
        grid[bot, 2:-2] = 1
 
        split_cols = [D // 3, (2 * D) // 3]
        for sc in split_cols:
            grid[2:top, sc] = 1
            grid[bot + 1:-2, sc] = 1
 
        room_ranges = [(3, split_cols[0] - 3),
                       (split_cols[0] + 2, split_cols[1] - 3),
                       (split_cols[1] + 2, D - 5)]
        for c_start, c_end in room_ranges:
            high = max(c_start + 1, c_end - dw + 1)  # whole door stays inside the room
            for wall_row in (top, bot):
                s = int(rng.integers(c_start, high))
                grid[wall_row, s:s + dw] = 0
 
    def _wall_with_door(self, grid, rng, fixed, lo, hi, vertical):
        dw = self.door_width
        if hi - lo <= dw:
            return
        s = int(rng.integers(lo, hi - dw + 1))
        if vertical:
            grid[lo:hi, fixed] = 1
            grid[s:s + dw, fixed] = 0
        else:
            grid[fixed, lo:hi] = 1
            grid[fixed, s:s + dw] = 0
 
    # ---- obstacles / post-processing -------------------------------------- #
    def _add_obstacles(self, grid, rng, n):
        if n <= 0:
            return
        D = self.D
        forbid = _dilate(grid == 1, 3)                      # keep doors and walls clear
        forbid[D // 2 - 5:D // 2 + 6, D // 2 - 5:D // 2 + 6] = True  # spawn zone
        placed, tries = 0, 0
        while placed < n and tries < 400:
            tries += 1
            rr = int(rng.integers(4, D - 6))
            cc = int(rng.integers(4, D - 6))
            if forbid[max(0, rr - 1):rr + 3, max(0, cc - 1):cc + 3].any():
                continue
            grid[rr:rr + 2, cc:cc + 2] = 1
            forbid[max(0, rr - 3):rr + 5, max(0, cc - 3):cc + 5] = True  # spacing
            placed += 1
 
    def _keep_reachable(self, grid):
        """Fill free cells that cannot be reached from the cell nearest the map center."""
        D = self.D
        free = grid == 0
        cells = np.argwhere(free)
        d2 = np.sum((cells - np.array([D / 2, D / 2])) ** 2, axis=1)
        seed = tuple(int(x) for x in cells[np.argmin(d2)])
 
        visited = np.zeros_like(free)
        visited[seed] = True
        queue = deque([seed])
        while queue:
            r, c = queue.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < D and 0 <= nc < D and free[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        grid[free & ~visited] = 1
        return grid, seed
 
 
# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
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
        # --- map options ---
        map_type="random",
        door_width=5,
        corridor_half_width=4,
        n_obstacles=None,
        # --- behavior options ---
        multi_hop=True,            # maps relay through connected components
        peer_correction=True,      # drift correction between linked drones
        replan_every=4,            # re-run A* every N low-level steps (0 = plan once)
        astar_max_iters=900,
        goal_patch_radius=2,       # 2 -> 5x5 patch around the goal
        disconnect_penalty=5.0,
        seed=None,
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
 
        self.multi_hop = multi_hop
        self.peer_correction = peer_correction
        self.replan_every = replan_every
        self.astar_max_iters = astar_max_iters
        self.goal_patch_radius = goal_patch_radius
        self.disconnect_penalty = disconnect_penalty
 
        self.rng = np.random.default_rng(seed)
        self.map_pool = self._resolve_map_pool(map_type)
        self.floorplan = FloorplanGenerator(self.map_dim, door_width, corridor_half_width, n_obstacles)
 
        # ray-casting tables
        self.num_rays = 36
        self.rel_angles = np.linspace(-0.5 * self.fov_rad, 0.5 * self.fov_rad, self.num_rays, dtype=np.float32)
        self.ray_dists = np.arange(self.res * 0.5, self.sensor_range + 1e-5, self.res * 0.5, dtype=np.float32)
 
        # channels: wall, explored, frontier, position, trace, last goal, goal history
        self.map_channels = 7
        self.aux_dim = 7
        self.reset()
 
    @staticmethod
    def _resolve_map_pool(map_type):
        if isinstance(map_type, str):
            pool = BASE_MAP_TYPES if map_type == "random" else (map_type,)
        else:
            pool = tuple(map_type)
        for m in pool:
            if m not in BASE_MAP_TYPES:
                raise ValueError(f"Unknown map_type '{m}'. Choose from {BASE_MAP_TYPES} or 'random'.")
        return pool
 
    # ------------------------------------------------------------------ #
    # Reset / spawning
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, map_type=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if map_type is not None:
            self.map_pool = self._resolve_map_pool(map_type)
 
        self.step_count = 0
        self.map_type = self.map_pool[int(self.rng.integers(len(self.map_pool)))]
        self.true_map, self.seed_cell = self.floorplan.generate(self.map_type, self.rng)
        self.true_free_total = max(int(np.sum(self.true_map == 0)), 1)
 
        shape = (self.n_agents, self.map_dim, self.map_dim)
        self.agent_maps = np.full(shape, -1.0, dtype=np.float32)
        self.merged_maps = np.full(shape, -1.0, dtype=np.float32)
        self.global_explored_map = np.full((self.map_dim, self.map_dim), -1.0, dtype=np.float32)
        self.trace_maps = np.zeros(shape, dtype=np.float32)
        self.goal_hist_maps = np.zeros(shape, dtype=np.float32)
 
        self.positions = self._spawn_agents()
        self.est_positions = self.positions.copy()
        self.headings = self.rng.uniform(-np.pi, np.pi, size=self.n_agents).astype(np.float32)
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
 
    def _spawn_agents(self):
        """Cluster the drones around the central free cell, preferring a connected start."""
        center = (np.array(self.seed_cell, dtype=np.float32) + 0.5) * self.res
        best = None
        for attempt in range(60):
            radius = 1.0 + 0.1 * attempt
            pos, ok = [], True
            for _ in range(self.n_agents):
                for _try in range(100):
                    cand = center + self.rng.uniform(-radius, radius, 2).astype(np.float32)
                    if self._is_collision(cand):
                        continue
                    if any(np.linalg.norm(cand - p) < 0.7 for p in pos):
                        continue
                    pos.append(cand)
                    break
                else:
                    ok = False
                    break
            if not ok:
                continue
            arr = np.array(pos, dtype=np.float32)
            best = arr
            if compute_algebraic_connectivity(self._get_phys_adj(arr)) > 1e-5:
                break
        if best is None:
            raise RuntimeError("Could not place agents; try a larger world or fewer agents.")
        return best
 
    # ------------------------------------------------------------------ #
    # Geometry, collision, communication
    # ------------------------------------------------------------------ #
    def _world_to_grid(self, pos):
        r = int(np.clip(pos[0] / self.res, 0, self.map_dim - 1))
        c = int(np.clip(pos[1] / self.res, 0, self.map_dim - 1))
        return r, c
 
    def _is_collision(self, pos):
        margin = self.drone_radius + 0.05
        if not (margin <= pos[0] <= self.world_size - margin and margin <= pos[1] <= self.world_size - margin):
            return True
        r_min = max(0, int((pos[0] - self.drone_radius) / self.res))
        r_max = min(self.map_dim - 1, int((pos[0] + self.drone_radius) / self.res))
        c_min = max(0, int((pos[1] - self.drone_radius) / self.res))
        c_max = min(self.map_dim - 1, int((pos[1] + self.drone_radius) / self.res))
        return bool(np.any(self.true_map[r_min:r_max + 1, c_min:c_max + 1] == 1))
 
    def _drone_collision(self, i, cand_p):
        d = np.linalg.norm(self.positions - cand_p, axis=1)
        d[i] = np.inf
        return bool(np.any(d < 2.0 * self.drone_radius))
 
    def _link(self, p, q):
        dist = np.linalg.norm(p - q)
        if dist > self.comm_range:
            return False
        n_walls = count_walls_on_segment(self.true_map, p, q, self.res)
        return dist + n_walls * self.wall_attenuation <= self.comm_range
 
    def _get_phys_adj(self, positions):
        n = self.n_agents
        adj = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                if self._link(positions[i], positions[j]):
                    adj[i, j] = adj[j, i] = 1.0
        return adj
 
    def _adj_after_move(self, i, cand_p):
        """Recompute only the links of drone i (cheaper than rebuilding the whole graph)."""
        adj = self.phys_adj.copy()
        for j in range(self.n_agents):
            if j != i:
                adj[i, j] = adj[j, i] = 1.0 if self._link(cand_p, self.positions[j]) else 0.0
        return adj
 
    # ------------------------------------------------------------------ #
    # Sensing and map merging
    # ------------------------------------------------------------------ #
    def _sense_fov_rays_vectorized(self):
        prev_global = self.global_explored_map.copy()
        prev_agent_maps = self.agent_maps.copy()
        D = self.map_dim
 
        angles = self.headings[:, None] + self.rel_angles[None, :]
        cos_a = np.cos(angles)[:, :, None]
        sin_a = np.sin(angles)[:, :, None]
        dists = self.ray_dists[None, None, :]
 
        # true cell hit by each ray sample
        tr = np.floor((self.positions[:, 0:1, None] + dists * cos_a) / self.res).astype(np.int32)
        tc = np.floor((self.positions[:, 1:2, None] + dists * sin_a) / self.res).astype(np.int32)
        # where the drone *believes* that sample is (odometry-drifted)
        er = np.floor((self.est_positions[:, 0:1, None] + dists * cos_a) / self.res).astype(np.int32)
        ec = np.floor((self.est_positions[:, 1:2, None] + dists * sin_a) / self.res).astype(np.int32)
 
        in_bounds = (tr >= 0) & (tr < D) & (tc >= 0) & (tc < D)
        tr_c, tc_c = np.clip(tr, 0, D - 1), np.clip(tc, 0, D - 1)
 
        is_wall = self.true_map[tr_c, tc_c] == 1
        blocked = (~in_bounds) | is_wall
        prev_blocked = np.zeros_like(blocked)
        prev_blocked[:, :, 1:] = np.cumsum(blocked[:, :, :-1], axis=2) > 0
        valid = in_bounds & (~prev_blocked)
 
        for i in range(self.n_agents):
            v_i, w_i = valid[i], is_wall[i]
            free_m, wall_m = v_i & ~w_i, v_i & w_i
            self.global_explored_map[tr_c[i][free_m], tc_c[i][free_m]] = 0.0
            self.global_explored_map[tr_c[i][wall_m], tc_c[i][wall_m]] = 1.0
 
            e_in = v_i & (er[i] >= 0) & (er[i] < D) & (ec[i] >= 0) & (ec[i] < D)
            self.agent_maps[i, er[i][e_in & ~w_i], ec[i][e_in & ~w_i]] = 0.0
            self.agent_maps[i, er[i][e_in & w_i], ec[i][e_in & w_i]] = 1.0
 
        new_free = int(np.sum((prev_global == -1.0) & (self.global_explored_map == 0.0)))
        new_wall = int(np.sum((prev_global == -1.0) & (self.global_explored_map == 1.0)))
        newly_seen = (prev_agent_maps == -1.0) & (self.agent_maps != -1.0)
        overlap_inc = int(np.sum(newly_seen & (prev_global != -1.0)[None]))
        return new_free, new_wall, overlap_inc
 
    def merge_maps_by_comm(self, comm_adj):
        """Cell-wise max over a group (-1 < 0 < 1, so wall > free > unknown).
        multi_hop=True shares maps across whole connected components; otherwise only direct neighbors."""
        if self.multi_hop:
            for comp in connected_components(comm_adj):
                merged = self.agent_maps[comp].max(axis=0)
                for i in comp:
                    self.merged_maps[i] = merged
        else:
            for i in range(self.n_agents):
                group = [i] + list(np.where(comm_adj[i] > 0)[0])
                self.merged_maps[i] = self.agent_maps[group].max(axis=0)
 
    # ------------------------------------------------------------------ #
    # Map-derived features
    # ------------------------------------------------------------------ #
    @staticmethod
    def _compute_frontier_map(m):
        """Free cells that touch an unknown cell (4-neighborhood)."""
        free, unknown = (m == 0.0), (m == -1.0)
        p = np.pad(unknown, 1, constant_values=False)
        adj_unknown = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        return (free & adj_unknown).astype(np.float32)
 
    def _compute_region_mask(self, m):
        """0 for regions that are >= 98% explored; if all are done, everything is allowed."""
        G = self.grid_size
        ch, cw = self.map_dim // G, self.map_dim // G
        valid = np.ones(G * G, dtype=np.float32)
        for gr in range(G):
            for gc in range(G):
                patch = m[gr * ch:(gr + 1) * ch, gc * cw:(gc + 1) * cw]
                if np.mean(patch == -1.0) < 0.02:
                    valid[gr * G + gc] = 0.0
        if valid.sum() == 0:
            valid[:] = 1.0
        return valid
 
    # ------------------------------------------------------------------ #
    # Planning and control
    # ------------------------------------------------------------------ #
    def _plan_astar_path(self, agent_idx, goal_xy):
        start = self._world_to_grid(self.est_positions[agent_idx])
        goal = self._world_to_grid(goal_xy)
        m = self.merged_maps[agent_idx]
        H = W = self.map_dim
 
        wall_bin = (m > 0.6).astype(np.float32)  # unknown cells are treated as traversable
        p = np.pad(wall_bin, 1)
        near_wall = (
            p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
        ) > 0
 
        def heur(rc):
            return float(np.hypot(rc[0] - goal[0], rc[1] - goal[1]))
 
        open_heap = [(heur(start), 0.0, start)]
        came_from, g_score = {}, {start: 0.0}
        best_node, best_h = start, heur(start)
        moves = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414))
 
        iters = 0
        while open_heap and iters < self.astar_max_iters:
            iters += 1
            _, g, curr = heapq.heappop(open_heap)
            if curr == goal:
                best_node = goal
                break
            h = heur(curr)
            if h < best_h:
                best_h, best_node = h, curr
            if g > g_score.get(curr, 1e9):
                continue
            cr, cc = curr
            for dr, dc, cost in moves:
                nr, nc = cr + dr, cc + dc
                if 0 <= nr < H and 0 <= nc < W and wall_bin[nr, nc] == 0:
                    ng = g + cost + (0.6 if near_wall[nr, nc] else 0.0)
                    if ng < g_score.get((nr, nc), 1e9):
                        g_score[(nr, nc)] = ng
                        came_from[(nr, nc)] = curr
                        heapq.heappush(open_heap, (ng + heur((nr, nc)), ng, (nr, nc)))
 
        path, curr = [], best_node
        while curr in came_from:
            path.append(np.array([(curr[0] + 0.5) * self.res, (curr[1] + 0.5) * self.res], dtype=np.float32))
            curr = came_from[curr]
        path.reverse()
        self.cached_paths[agent_idx] = path
 
    def _plan_all(self, goals):
        for i in range(self.n_agents):
            self._plan_astar_path(i, goals[i])
 
    def _pure_pursuit_from_cache(self, agent_idx, goal_xy):
        curr_p = self.est_positions[agent_idx]
        if np.linalg.norm(goal_xy - curr_p) < 0.35:
            return 0.0, 0.0
 
        path = self.cached_paths[agent_idx]
        while len(path) > 1 and np.linalg.norm(path[0] - curr_p) < 0.45:
            path.pop(0)
        if not path:
            return 0.0, 0.0  # no feasible path: hold position instead of driving into a wall
 
        wp = path[min(2, len(path) - 1)]
        vec = wp - curr_p
        alpha = wrap_angle(np.arctan2(vec[1], vec[0]) - self.headings[agent_idx])
        w_cmd = np.clip(2.4 * alpha, -self.max_w, self.max_w)
        v_cmd = np.clip(self.max_v * max(0.15, np.cos(alpha)), 0.0, self.max_v)
        return float(v_cmd), float(w_cmd)
 
    def decode_hierarchical_goals(self, regions, points):
        G = self.grid_size
        cell_m = self.world_size / G
        goals = np.zeros((self.n_agents, 2), dtype=np.float32)
        for i in range(self.n_agents):
            gr, gc = divmod(int(regions[i]), G)
            px, py = float(points[i, 0]), float(points[i, 1])
            goals[i] = [
                np.clip((gr + px) * cell_m, 0.6, self.world_size - 0.6),
                np.clip((gc + py) * cell_m, 0.6, self.world_size - 0.6),
            ]
        return goals
 
    # ------------------------------------------------------------------ #
    # Stepping
    # ------------------------------------------------------------------ #
    def _register_goals(self, goals):
        """Store goals, update goal history, and return the goal-quality bonus."""
        prev_goals = self.last_goals.copy()
        self.last_goals = goals.copy()
        k = self.goal_patch_radius
        bonus = 0.0
        for i in range(self.n_agents):
            gr, gc = self._world_to_grid(goals[i])
            self.goal_hist_maps[i, gr, gc] = 1.0
            patch = self.merged_maps[i, max(0, gr - k):gr + k + 1, max(0, gc - k):gc + k + 1]
            if np.any(patch == -1.0):
                bonus += 0.12
            if np.linalg.norm(goals[i] - prev_goals[i]) < 0.4:
                bonus -= 0.10
        return bonus
 
    def _try_move(self, i, goal_xy, use_connectivity_filter):
        """Move drone i one low-level step. Returns 'ok', 'collision' or 'disconnected'."""
        v_cmd, w_cmd = self._pure_pursuit_from_cache(i, goal_xy)
        v = 0.65 * self.velocities[i, 0] + 0.35 * v_cmd
        w = 0.65 * self.velocities[i, 1] + 0.35 * w_cmd
        self.velocities[i] = [v, w]
 
        theta = wrap_angle(self.headings[i] + w * self.dt)
        self.headings[i] = theta
        delta = np.array([v * np.cos(theta) * self.dt, v * np.sin(theta) * self.dt], dtype=np.float32)
        cand_p = self.positions[i] + delta
 
        if self._is_collision(cand_p) or self._drone_collision(i, cand_p):
            self.velocities[i, 0] = 0.0
            return "collision"
 
        cand_adj = self._adj_after_move(i, cand_p)
        if use_connectivity_filter and compute_algebraic_connectivity(cand_adj) <= 1e-5:
            self.velocities[i, 0] = 0.0
            return "disconnected"
 
        self.positions[i] = cand_p
        self.phys_adj = cand_adj
        noise = self.rng.normal(0.0, self.odom_noise_std, size=2).astype(np.float32)
        self.est_positions[i] = self.est_positions[i] + delta + noise
        return "ok"
 
    def _apply_peer_correction(self, link_adj):
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                if link_adj[i, j] > 0:
                    err = (self.positions[j] - self.positions[i]) - (self.est_positions[j] - self.est_positions[i])
                    corr = 0.08 * err
                    self.est_positions[i] -= corr
                    self.est_positions[j] += corr
 
    def step_high_level(self, regions, points, active_comm_adj, use_connectivity_filter=True):
        active_comm_adj = np.asarray(active_comm_adj, dtype=np.float32)
        # Only links that are both requested AND physically possible may carry map data.
        self.merge_maps_by_comm(active_comm_adj * self.phys_adj)
 
        goals = self.decode_hierarchical_goals(regions, points)
        total_reward = self._register_goals(goals)
        self._plan_all(goals)
 
        interval_new_free = 0
        done, info = False, {}
 
        for t in range(self.goal_interval):
            self.step_count += 1
            if self.replan_every and t > 0 and t % self.replan_every == 0:
                self.merge_maps_by_comm(active_comm_adj * self.phys_adj)
                self._plan_all(goals)
 
            old_positions = self.positions.copy()
            collisions = disconnected_attempts = 0
            for i in range(self.n_agents):
                status = self._try_move(i, goals[i], use_connectivity_filter)
                collisions += status == "collision"
                disconnected_attempts += status == "disconnected"
 
            self.trace_maps *= 0.94
            for i in range(self.n_agents):
                r, c = self._world_to_grid(self.est_positions[i])
                self.trace_maps[i, r, c] = 1.0
 
            new_free, new_wall, overlap_inc = self._sense_fov_rays_vectorized()
            interval_new_free += new_free
 
            valid_active = active_comm_adj * self.phys_adj
            self.merge_maps_by_comm(valid_active)
            if self.peer_correction:
                self._apply_peer_correction(valid_active)
 
            lambda_2 = compute_algebraic_connectivity(self.phys_adj)
            coverage = float(np.sum(self.global_explored_map == 0.0) / self.true_free_total)
            moved = float(np.sum(np.linalg.norm(self.positions - old_positions, axis=1)))
 
            step_reward = (
                0.20 * new_free + 0.03 * new_wall + 0.04 * moved
                - 0.005 * overlap_inc - 0.04 * collisions
                - 0.06 * disconnected_attempts - 0.02
            )
 
            success = coverage >= self.target_coverage
            if success:
                step_reward += 30.0 + 10.0 * (1.0 - self.step_count / self.max_steps)
 
            disconnected = lambda_2 <= 1e-5
            if disconnected and not success:
                step_reward -= self.disconnect_penalty
 
            timeout = self.step_count >= self.max_steps
            total_reward += step_reward
            done = timeout or success or disconnected
            info = {
                "coverage": coverage,
                "lambda_2": lambda_2,
                "goals": goals.copy(),
                "active_comm": valid_active.copy(),
                "success": success,
                "timeout": timeout and not success,   # truncation, not a true terminal state
                "disconnected": disconnected,
                "map_type": self.map_type,
            }
            if done:
                break
 
        if not done and interval_new_free == 0:
            total_reward -= 0.25  # stagnation penalty
 
        return self._get_obs(), self.phys_adj.copy(), total_reward, done, info
 
    # ------------------------------------------------------------------ #
    # Observations / debugging
    # ------------------------------------------------------------------ #
    def _get_obs(self):
        D = self.map_dim
        spatial, aux, masks = [], [], []
        for i in range(self.n_agents):
            m = self.merged_maps[i]
 
            pos_ch = np.zeros((D, D), dtype=np.float32)
            pos_ch[self._world_to_grid(self.est_positions[i])] = 1.0
            goal_ch = np.zeros((D, D), dtype=np.float32)
            goal_ch[self._world_to_grid(self.last_goals[i])] = 1.0
 
            spatial.append(np.stack([
                (m > 0.6).astype(np.float32),
                (m != -1.0).astype(np.float32),
                self._compute_frontier_map(m),
                pos_ch,
                self.trace_maps[i],
                goal_ch,
                self.goal_hist_maps[i],
            ], axis=0))
            masks.append(self._compute_region_mask(m))
 
            th = self.headings[i]
            deg = np.sum(self.phys_adj[i]) / max(self.n_agents - 1, 1)
            rel_goal = (self.last_goals[i] - self.est_positions[i]) / self.world_size
            aux.append(np.array([
                self.est_positions[i, 0] / self.world_size,
                self.est_positions[i, 1] / self.world_size,
                np.cos(th), np.sin(th), deg, rel_goal[0], rel_goal[1],
            ], dtype=np.float32))
 
        return np.stack(spatial), np.stack(aux), np.stack(masks)
 
    def render_ascii(self, downsample=2):
        """Text preview: '#' wall, '.' free, digits = drones (true positions)."""
        D = self.map_dim
        canvas = [["#" if self.true_map[r, c] else "." for c in range(0, D, downsample)]
                  for r in range(0, D, downsample)]
        for i, p in enumerate(self.positions):
            r, c = self._world_to_grid(p)
            canvas[r // downsample][c // downsample] = str(i % 10)
        return "\n".join("".join(row) for row in canvas)
 
 
# --------------------------------------------------------------------------- #
# Quick demo: preview every map type and run a short random-policy rollout
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    for mt in BASE_MAP_TYPES:
        env = RealisticMultiDroneEnv(map_type=mt, n_agents=4, seed=0)
        obs, adj = env.reset()
        print(f"\n=== {mt} | free cells: {env.true_free_total} | links: {int(adj.sum() // 2)} ===")
        print(env.render_ascii())
 
        _, _, mask = obs
        for _ in range(5):
            regions = [env.rng.choice(np.flatnonzero(mask[i])) for i in range(env.n_agents)]
            points = env.rng.uniform(0.2, 0.8, size=(env.n_agents, 2))
            obs, adj, reward, done, info = env.step_high_level(regions, points, np.ones_like(adj))
            mask = obs[2]
            if done:
                break
        print(f"after rollout -> coverage {info['coverage']:.2f}, reward {reward:.2f}, done {done}")
 