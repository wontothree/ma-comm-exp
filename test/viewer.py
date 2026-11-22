"""Live matplotlib viewer, shared by training (3 panels) and inference (2 panels)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_hex
from matplotlib.patches import Wedge


class DroneViewer:
    def __init__(self, env, window_title, with_curve=False, frame_pause=0.002):
        self.frame_pause = frame_pause
        self.n_agents = env.n_agents
        self.fov_half_deg = np.rad2deg(env.fov_rad) * 0.5
        self.trails = []

        plt.ion()
        if with_curve:
            self.fig, (self.ax_true, self.ax_exp, self.ax_curve) = plt.subplots(1, 3, figsize=(17.5, 5.5))
        else:
            self.fig, (self.ax_true, self.ax_exp) = plt.subplots(1, 2, figsize=(12.5, 5.8))
            self.ax_curve = None
        self.fig.canvas.manager.set_window_title(window_title)

        true_cmap = ListedColormap(["#F8F9FA", "#212529"])
        exp_cmap = ListedColormap(["#ADB5BD", "#FFFFFF", "#FF4900"])
        extent = [0, env.world_size, env.world_size, 0]
        self.im_true = self.ax_true.imshow(env.true_map, cmap=true_cmap, vmin=0, vmax=1, extent=extent)
        self.im_exp = self.ax_exp.imshow(env.global_explored_map + 1, cmap=exp_cmap, vmin=0, vmax=2, extent=extent)

        self.ax_true.set_title("Floorplan, FOV Cones & RF Links", fontweight="bold")
        self.ax_exp.set_title("Reconstructed Map & Global Goals (★)", fontweight="bold")

        colors = [to_hex(plt.cm.tab10(i % 10)) for i in range(env.n_agents)]
        num_pairs = env.n_agents * (env.n_agents - 1) // 2

        self.phys_lines = [self.ax_true.plot([], [], color="#ADB5BD", linestyle=":", linewidth=1.0, zorder=2)[0]
                           for _ in range(num_pairs)]
        self.active_lines = [self.ax_true.plot([], [], color="#00C853", linestyle="-", linewidth=2.2, zorder=3)[0]
                             for _ in range(num_pairs)]
        self.trail_lines = [self.ax_exp.plot([], [], color=colors[i], linewidth=1.3, alpha=0.8, zorder=3)[0]
                            for i in range(env.n_agents)]

        self.fov_wedges = []
        for i in range(env.n_agents):
            w = Wedge((0, 0), env.sensor_range, 0, 10, color=colors[i], alpha=0.14, zorder=2)
            self.ax_true.add_patch(w)
            self.fov_wedges.append(w)

        self.scat_true = self.ax_true.scatter(env.positions[:, 1], env.positions[:, 0], c=colors, s=75,
                                              edgecolors="k", zorder=4)
        self.scat_exp = self.ax_exp.scatter(env.est_positions[:, 1], env.est_positions[:, 0], c=colors, s=75,
                                            edgecolors="k", zorder=4)
        self.scat_goals = self.ax_exp.scatter(env.last_goals[:, 1], env.last_goals[:, 0], c=colors, marker="*",
                                              s=140, edgecolors="k", zorder=5)
        self.labels = [
            self.ax_true.text(env.positions[i, 1], env.positions[i, 0], f"{i}", color="white", fontsize=6,
                              fontweight="bold", ha="center", va="center", zorder=5)
            for i in range(env.n_agents)
        ]

        for ax in (self.ax_true, self.ax_exp):
            ax.set_xlim(0, env.world_size)
            ax.set_ylim(env.world_size, 0)
            ax.set_xlabel("Y (meters)")
            ax.set_ylabel("X (meters)")

        if self.ax_curve is not None:
            self.ax_curve.set_title("Exploration Performance (10-Ep Moving Avg)", fontweight="bold")
            self.ax_curve.set_xlabel("Episode")
            self.ax_curve.set_ylabel("Coverage (%)")
            self.ax_curve.grid(True, linestyle="--", alpha=0.5)
            self.line_cov, = self.ax_curve.plot([], [], color="#FF4900", alpha=0.35, linewidth=1.2,
                                                label="Episode Coverage")
            self.line_ma, = self.ax_curve.plot([], [], color="#D50000", linewidth=2.2, label="10-Ep Moving Avg")
            self.ax_curve.legend(loc="upper left")

        self.suptitle = self.fig.suptitle("Initializing...", fontsize=12, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.92])

    # ---- lifecycle ---------------------------------------------------- #
    def is_open(self):
        return plt.fignum_exists(self.fig.number)

    def close(self):
        plt.ioff()
        plt.close(self.fig)

    # ---- per-episode / per-step updates ------------------------------- #
    def start_episode(self, env):
        self.im_true.set_data(env.true_map)
        self.trails = [[(env.positions[i, 1], env.positions[i, 0])] for i in range(self.n_agents)]

    def update(self, env, info, phys_adj, title):
        """Redraw one frame. `phys_adj` = current physical links, info['active_comm'] = learned links."""
        self.im_exp.set_data(env.global_explored_map + 1)
        self.scat_true.set_offsets(np.column_stack((env.positions[:, 1], env.positions[:, 0])))
        self.scat_exp.set_offsets(np.column_stack((env.est_positions[:, 1], env.est_positions[:, 0])))
        self.scat_goals.set_offsets(np.column_stack((info["goals"][:, 1], info["goals"][:, 0])))

        for i in range(self.n_agents):
            self.labels[i].set_position((env.positions[i, 1], env.positions[i, 0]))
            scr_deg = np.rad2deg(np.arctan2(np.cos(env.headings[i]), np.sin(env.headings[i])))
            self.fov_wedges[i].set_center((env.positions[i, 1], env.positions[i, 0]))
            self.fov_wedges[i].set_theta1(scr_deg - self.fov_half_deg)
            self.fov_wedges[i].set_theta2(scr_deg + self.fov_half_deg)

            self.trails[i].append((env.positions[i, 1], env.positions[i, 0]))
            tx, ty = zip(*self.trails[i])
            self.trail_lines[i].set_data(tx, ty)

        idx = 0
        active_comm = info["active_comm"]
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                xs = [env.positions[i, 1], env.positions[j, 1]]
                ys = [env.positions[i, 0], env.positions[j, 0]]
                self.phys_lines[idx].set_data(xs if phys_adj[i, j] > 0 else [], ys if phys_adj[i, j] > 0 else [])
                self.active_lines[idx].set_data(xs if active_comm[i, j] > 0 else [],
                                                ys if active_comm[i, j] > 0 else [])
                idx += 1

        self.suptitle.set_text(title)
        self.refresh()
        plt.pause(self.frame_pause)

    def update_curve(self, cov_history, ma_history):
        xs = np.arange(1, len(cov_history) + 1)
        self.line_cov.set_data(xs, cov_history)
        self.line_ma.set_data(xs, ma_history)
        self.ax_curve.relim()
        self.ax_curve.autoscale_view()

    def set_title(self, text):
        self.suptitle.set_text(text)

    def refresh(self):
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
