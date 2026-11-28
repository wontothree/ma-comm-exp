"""Neural network: CNN encoder + learnable comm graph + Spatial/Team transformer + PPO heads."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
from scipy.sparse.csgraph import minimum_spanning_tree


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
            nn.Conv2d(64, n_embd, kernel_size=1),
        )
        self.aux_proj = nn.Linear(aux_dim, n_embd)
        self.grid_pos_emb = nn.Parameter(torch.randn(1, 1, self.g2, n_embd) * 0.02)

        self.graph_gen = CommGraphGenerator(n_agent, n_embd, sparsity=sparsity)
        self.edges_embed = nn.Embedding(2, n_embd)
        self.blocks = nn.ModuleList([SpatialTeamFormerBlock(n_embd, n_head) for _ in range(n_block)])

        self.region_head = nn.Linear(n_embd, 1)
        # per-cell point head: predicts fine coordinates for every grid cell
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
