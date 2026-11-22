"""Shared settings so training and inference always build the same environment."""
from env import RealisticMultiDroneEnv

# Environment settings (n_agents and map_type are passed separately)
ENV_KWARGS = dict(
    world_size=18.0,
    resolution=0.3,
    comm_range=7.5,
    wall_attenuation=2.5,
    sensor_range=4.5,
    fov_deg=115.0,
    dt=0.25,
    max_steps=280,
    goal_interval=8,
    grid_size=6,
)

# Model / training hyper-parameters
N_AGENTS = 6
SPARSITY = 0.35
ROLLOUT_TARGET_STEPS = 256
RENDER_EVERY_N_EPISODES = 10
POLICY_LR = 3e-4
GRAPH_LR = 2e-4


def make_env(n_agents=N_AGENTS, **overrides):
    """Build the environment from the defaults, with optional overrides (e.g. map_type, seed)."""
    kwargs = {**ENV_KWARGS, "n_agents": n_agents}
    kwargs.update(overrides)
    return RealisticMultiDroneEnv(**kwargs)
