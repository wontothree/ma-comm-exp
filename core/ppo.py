"""PPO pieces: GAE, clipped loss, bi-level update (policy first, graph generator second)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RolloutBuffer:
    """Accumulates transitions from several episodes.
    Field order: spatial, aux, adj, mask, region, raw_point, old_logp, return, advantage."""

    N_FIELDS = 9

    def __init__(self):
        self.clear()

    def clear(self):
        self.data = [[] for _ in range(self.N_FIELDS)]

    def __len__(self):
        return len(self.data[7])

    def add_episode(self, sp, aux, adj, msk, reg, rpt, logp, ret, adv):
        for t in range(len(ret)):
            items = [sp[t], aux[t], adj[t], msk[t], reg[t], rpt[t], logp[t], ret[t], adv[t]]
            for store, item in zip(self.data, items):
                store.append(item)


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
    """buf: a RolloutBuffer (or the raw list of 9 lists)."""
    data = buf.data if isinstance(buf, RolloutBuffer) else buf
    sp_b, aux_b, adj_b, msk_b, reg_b, rpt_b, logp_b, ret_b, adv_b = data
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

    shuffled = np.random.permutation(T)
    split = max(4, (T * 3) // 4)
    train_idx = shuffled[:split]
    val_idx = shuffled[split:] if T - split >= 4 else train_idx
    mb_size = min(64, len(train_idx))

    # 1) Lower level: policy & value update (graph generator frozen)
    for p in graph_params:
        p.requires_grad_(False)
    for _ in range(4):
        perm = train_idx[np.random.permutation(len(train_idx))]
        for start in range(0, len(perm), mb_size):
            mb = perm[start:start + mb_size]
            loss_train = compute_ppo_loss(policy, tensors, mb, ent_coef=ent_coef)
            policy_opt.zero_grad()
            loss_train.backward()
            nn.utils.clip_grad_norm_(policy_params, 0.5)
            policy_opt.step()
    for p in graph_params:
        p.requires_grad_(True)

    # 2) Upper level: graph generator update on validation data (policy frozen)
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