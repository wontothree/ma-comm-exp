"""Small helpers shared by training and inference."""
import torch


def obs_to_tensors(sp_obs, aux_obs, phys_adj, reg_mask, device):
    """Numpy observations -> batched (B=1) tensors, in the order policy.act() expects."""
    sp_t = torch.tensor(sp_obs, dtype=torch.float32, device=device).unsqueeze(0)
    aux_t = torch.tensor(aux_obs, dtype=torch.float32, device=device).unsqueeze(0)
    adj_t = torch.tensor(phys_adj, dtype=torch.float32, device=device).unsqueeze(0)
    msk_t = torch.tensor(reg_mask, dtype=torch.float32, device=device).unsqueeze(0)
    return sp_t, aux_t, adj_t, msk_t


def save_checkpoint(path, policy, episode, coverage, model_config, env_kwargs):
    torch.save(
        {
            "episode": int(episode),
            "coverage": float(coverage),
            "model_state_dict": policy.state_dict(),
            "config": model_config,
            "env_kwargs": env_kwargs,   # so inference rebuilds the same environment
        },
        path,
    )
