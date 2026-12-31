from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import _zero_init_head, _init_softplus_output_bias

TEMPORAL_MODES = ("plain", "bidirectional_attention", "stacked_bidir_uni_attention")


class GCNLayer(nn.Module):


    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    @staticmethod
    def _normalize(adj: torch.Tensor) -> torch.Tensor:
        N = adj.shape[-1]
        adj = adj + torch.eye(N, device=adj.device)
        deg = adj.sum(dim=-1)
        deg_inv_sqrt = deg.clamp(min=1e-6) ** -0.5
        return adj * deg_inv_sqrt.unsqueeze(-1) * deg_inv_sqrt.unsqueeze(0)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:

        a_hat = self._normalize(adj)
        agg = torch.matmul(a_hat.unsqueeze(0), h)                
        return F.relu(self.linear(agg))


class GCNGRUBaseline(nn.Module):


    RESIDUAL_FLOOR = 1.0
    CORRECTION_CLAMP = 3.0

    def __init__(self, num_stations: int, hidden_dim: int = 64, horizon: int = 4,
                 use_seasonal_residual: bool = True, output_bias_init: tuple | None = None,
                 bidirectional_attention: bool = False, temporal_mode: str | None = None):
        super().__init__()
        self.horizon = horizon
        self.use_seasonal_residual = use_seasonal_residual


        if temporal_mode is None:
            temporal_mode = "bidirectional_attention" if bidirectional_attention else "plain"
        assert temporal_mode in TEMPORAL_MODES, f"temporal_mode must be one of {TEMPORAL_MODES}, got {temporal_mode!r}"
        self.temporal_mode = temporal_mode

        self.gcn = GCNLayer(2, hidden_dim)                                                         
        self.time_proj = nn.Linear(4, hidden_dim)                                       


        if temporal_mode == "stacked_bidir_uni_attention":
            self.gru_bidir = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.gru_uni = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True)
            self.gru = None
            self.attn_pool = nn.Linear(hidden_dim, 1)
            head_in_dim = hidden_dim
        elif temporal_mode == "bidirectional_attention":
            self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
            self.gru_bidir = self.gru_uni = None
            self.attn_pool = nn.Linear(hidden_dim * 2, 1)
            head_in_dim = hidden_dim * 2
        else:
            self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
            self.gru_bidir = self.gru_uni = None
            self.attn_pool = None
            head_in_dim = hidden_dim
        self.head = nn.Linear(head_in_dim, horizon * 2)

        if use_seasonal_residual:
            _zero_init_head(self.head)
        else:
            _init_softplus_output_bias(self.head, output_bias_init, horizon)

    def forward(self, x, time_feat, extra=None, seasonal_horizon=None,
                adj_physical=None, adj_corr=None):


        B, T, N, _ = x.shape
        h_log = torch.log1p(x)             


        h_flat = h_log.reshape(B * T, N, 2)
        h_flat = self.gcn(h_flat, adj_physical)                          
        h = h_flat.reshape(B, T, N, -1)                                    

        tf = self.time_proj(time_feat).unsqueeze(2)                  
        h = h + tf

        h_seq = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)                  

        if self.temporal_mode == "stacked_bidir_uni_attention":
            bidir_out, _ = self.gru_bidir(h_seq)                             
            uni_out, _ = self.gru_uni(bidir_out)                             
            scores = self.attn_pool(uni_out).squeeze(-1)              
            weights = F.softmax(scores, dim=-1)
            pooled = (uni_out * weights.unsqueeze(-1)).sum(dim=1)                 
        elif self.temporal_mode == "bidirectional_attention":
            gru_out, _ = self.gru(h_seq)                                  
            scores = self.attn_pool(gru_out).squeeze(-1)             
            weights = F.softmax(scores, dim=-1)
            pooled = (gru_out * weights.unsqueeze(-1)).sum(dim=1)                   
        else:
            _, hN = self.gru(h_seq)
            pooled = hN[-1]                                                

        raw = self.head(pooled)                    
        raw = raw.reshape(B, N, self.horizon, 2).permute(0, 2, 1, 3)             

        if self.use_seasonal_residual:
            correction = torch.clamp(raw, -self.CORRECTION_CLAMP, self.CORRECTION_CLAMP)
            pred = (seasonal_horizon + self.RESIDUAL_FLOOR) * torch.exp(correction)
        else:
            pred = F.softplus(raw)
        return {"pred": pred}
