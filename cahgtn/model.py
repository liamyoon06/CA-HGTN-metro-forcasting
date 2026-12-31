from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


GRAPH_MODES = ("full", "physical_only", "no_physical", "adaptive_only", "correlation_only")


class MultiGraphAttention(nn.Module):


    def __init__(self, hidden_dim: int, num_stations: int, dropout: float = 0.3,
                 use_multigraph: bool | None = None, graph_mode: str | None = None,
                 edge_dropout: float = 0.0, correlation_temperature: float = 1.0):
        super().__init__()
        if graph_mode is None:
            graph_mode = "full" if (use_multigraph is None or use_multigraph) else "physical_only"
        assert graph_mode in GRAPH_MODES, f"graph_mode must be one of {GRAPH_MODES}, got {graph_mode!r}"
        self.graph_mode = graph_mode
        self.edge_dropout = edge_dropout
        self.correlation_temperature = correlation_temperature

        self.node_emb1 = nn.Parameter(torch.randn(num_stations, 16) * 0.01)
        self.node_emb2 = nn.Parameter(torch.randn(num_stations, 16) * 0.01)

        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)

        n_graphs = 3 if graph_mode == "full" else 1
        self.graph_gate = nn.Parameter(torch.ones(n_graphs))

        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)


        self._physical_norm_cache = None
        self._physical_norm_cache_id = None
        self._corr_norm_cache = None
        self._corr_norm_cache_id = None

    def _cached_row_normalize_physical(self, adj_physical: torch.Tensor) -> torch.Tensor:
        if self._physical_norm_cache_id != id(adj_physical):
            self._physical_norm_cache = self._row_normalize(adj_physical)
            self._physical_norm_cache_id = id(adj_physical)
        return self._physical_norm_cache

    def _apply_edge_dropout(self, adj: torch.Tensor) -> torch.Tensor:


        if not self.training or self.edge_dropout <= 0.0:
            return adj
        keep_mask = (torch.rand_like(adj) >= self.edge_dropout).float()
        return adj * keep_mask

    def _cached_row_normalize_corr(self, adj_corr: torch.Tensor) -> torch.Tensor:
        if self._corr_norm_cache_id != id(adj_corr):
            self._corr_norm_cache = self._row_normalize(adj_corr, temperature=self.correlation_temperature)
            self._corr_norm_cache_id = id(adj_corr)
        return self._corr_norm_cache

    def _adaptive_adj(self) -> torch.Tensor:
        logits = F.relu(self.node_emb1 @ self.node_emb2.t())
        return F.softmax(logits, dim=-1)

    def adaptive_entropy(self) -> torch.Tensor | None:


        if self.graph_mode not in ("full", "no_physical", "adaptive_only"):
            return None
        adaptive_adj = self._adaptive_adj()
        return -(adaptive_adj * torch.log(adaptive_adj + 1e-9)).sum(dim=-1).mean()

    @staticmethod
    def _row_normalize(adj: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:


        adj = adj + torch.eye(adj.shape[-1], device=adj.device)
        if temperature != 1.0:
            adj = adj.clamp(min=1e-8) ** (1.0 / temperature)
        row_sum = adj.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        return adj / row_sum

    def forward(self, h: torch.Tensor, adj_physical: torch.Tensor, adj_corr: torch.Tensor) -> torch.Tensor:
        B, N, D = h.shape
        Q, K, V = self.q(h), self.k(h), self.v(h)
        attn_logits = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(D)

        if self.graph_mode == "full":
            gates = F.softmax(self.graph_gate, dim=0)
            fused_mask = (
                gates[0] * self._apply_edge_dropout(self._cached_row_normalize_physical(adj_physical))
                + gates[1] * self._apply_edge_dropout(self._cached_row_normalize_corr(adj_corr))
                + gates[2] * self._apply_edge_dropout(self._adaptive_adj())
            )
        elif self.graph_mode == "physical_only":
            fused_mask = self._apply_edge_dropout(self._cached_row_normalize_physical(adj_physical))
        elif self.graph_mode == "correlation_only":
            fused_mask = self._apply_edge_dropout(self._cached_row_normalize_corr(adj_corr))
        elif self.graph_mode == "adaptive_only":
            fused_mask = self._apply_edge_dropout(self._adaptive_adj())
        elif self.graph_mode == "no_physical":
            gates = F.softmax(self.graph_gate, dim=0)                                                                  
            fused_mask = (self._apply_edge_dropout(self._cached_row_normalize_corr(adj_corr))
                          + self._apply_edge_dropout(self._adaptive_adj()))
        else:
            raise ValueError(f"unknown graph_mode {self.graph_mode!r}")

        fused_mask = fused_mask.unsqueeze(0)
        attn = F.softmax(attn_logits + torch.log(fused_mask + 1e-6), dim=-1)
        attn = self.dropout(attn)
        out = self.out_proj(torch.matmul(attn, V))
        return self.norm(h + out)


class TemporalFusion(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.gru_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trans_out = self.transformer(x)
        gru_out, _ = self.gru(x)
        gru_out = self.gru_proj(gru_out)
        gate = torch.sigmoid(self.gate(torch.cat([trans_out, gru_out], dim=-1)))
        fused = gate * trans_out + (1 - gate) * gru_out
        weights = F.softmax(fused.mean(dim=-1), dim=-1).unsqueeze(-1)
        return (fused * weights).sum(dim=1)


class TimeEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, in_dim: int = 4):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.proj(feat)


def _zero_init_head(layer: nn.Linear):


    with torch.no_grad():
        layer.weight.data[...] = 0.0
        layer.bias.data[...] = 0.0


def _init_softplus_output_bias(layer: nn.Linear, target: tuple | None, horizon: int):


    if target is None:
        return
    mean_in, mean_out = target
    with torch.no_grad():
        bias = layer.bias.data
        for h in range(horizon):
            bias[h * 2 + 0] = mean_in
            bias[h * 2 + 1] = mean_out


class CAHGTN(nn.Module):


    RESIDUAL_FLOOR = 1.0                                                                                       
    CORRECTION_CLAMP = 3.0                                                                                     

    def __init__(
        self,
        num_stations: int,
        hidden_dim: int = 64,
        horizon: int = 4,
        spatial_layers: int = 2,
        dropout: float = 0.3,
        head_type: str = "nb",
        use_multigraph: bool | None = None,
        graph_mode: str | None = None,
        use_seasonal_residual: bool = True,
        output_bias_init: tuple | None = None,
        edge_dropout: float = 0.0,
        correlation_temperature: float = 1.0,
    ):
        super().__init__()
        assert head_type in ("nb", "point")
        self.horizon = horizon
        self.head_type = head_type
        self.num_stations = num_stations
        self.use_seasonal_residual = use_seasonal_residual


        self.input_proj = nn.Linear(2, hidden_dim)
        self.time_emb = TimeEmbedding(hidden_dim, in_dim=4)
        self.extra_proj = nn.Linear(4, hidden_dim)

        self.spatial_layers = nn.ModuleList([
            MultiGraphAttention(hidden_dim, num_stations, dropout,
                                 use_multigraph=use_multigraph, graph_mode=graph_mode,
                                 edge_dropout=edge_dropout, correlation_temperature=correlation_temperature)
            for _ in range(spatial_layers)
        ])
        self.temporal = TemporalFusion(hidden_dim, dropout=dropout)

        self.trunk = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        if head_type == "nb":

            self.mu_head = nn.Linear(hidden_dim, horizon * 2)
            self.r_head = nn.Linear(hidden_dim, horizon * 2)
            _init_softplus_output_bias(self.r_head, (10.0, 10.0), horizon)                                
            if use_seasonal_residual:


                _zero_init_head(self.mu_head)
            else:


                _init_softplus_output_bias(self.mu_head, output_bias_init, horizon)
        else:
            self.point_head = nn.Linear(hidden_dim, horizon * 2)
            if use_seasonal_residual:
                _zero_init_head(self.point_head)
            else:
                _init_softplus_output_bias(self.point_head, output_bias_init, horizon)

    def adaptive_graph_entropy_regularization(self) -> torch.Tensor | None:


        entropies = [e for e in (layer.adaptive_entropy() for layer in self.spatial_layers) if e is not None]
        if not entropies:
            return None
        return -sum(entropies) / len(entropies)

    def forward(self, x: torch.Tensor, time_feat: torch.Tensor, extra: torch.Tensor,
                seasonal_horizon: torch.Tensor,
                adj_physical: torch.Tensor, adj_corr: torch.Tensor):
        B, T, N, _ = x.shape

        h = self.input_proj(torch.log1p(x))
        h = h + self.time_emb(time_feat).unsqueeze(2)

        h_flat = h.reshape(B * T, N, -1)
        for layer in self.spatial_layers:
            h_flat = layer(h_flat, adj_physical, adj_corr)
        h = h_flat.reshape(B, T, N, -1)

        h_seq = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        pooled = self.temporal(h_seq)                                    
        pooled = pooled.reshape(B, N, -1)
        pooled = pooled + self.extra_proj(torch.log1p(extra))                                       
        pooled = self.trunk(pooled)                                         

        if self.head_type == "nb":
            raw_mu = self.mu_head(pooled)                                                      
            r = F.softplus(self.r_head(pooled)) + 1e-3
            raw_mu = raw_mu.reshape(B, N, self.horizon, 2).permute(0, 2, 1, 3)                 
            r = r.reshape(B, N, self.horizon, 2).permute(0, 2, 1, 3)

            if self.use_seasonal_residual:


                correction = torch.clamp(raw_mu, -self.CORRECTION_CLAMP, self.CORRECTION_CLAMP)
                mu = (seasonal_horizon + self.RESIDUAL_FLOOR) * torch.exp(correction)
            else:
                mu = F.softplus(raw_mu) + 1e-3
            return {"mu": mu, "r": r}
        else:
            raw_pred = self.point_head(pooled)
            raw_pred = raw_pred.reshape(B, N, self.horizon, 2).permute(0, 2, 1, 3)
            if self.use_seasonal_residual:
                correction = torch.clamp(raw_pred, -self.CORRECTION_CLAMP, self.CORRECTION_CLAMP)
                pred = (seasonal_horizon + self.RESIDUAL_FLOOR) * torch.exp(correction)
            else:
                pred = F.softplus(raw_pred)
            return {"pred": pred}


class GRUOnlyBaseline(nn.Module):


    RESIDUAL_FLOOR = 1.0
    CORRECTION_CLAMP = 3.0

    def __init__(self, hidden_dim: int = 64, horizon: int = 4, output_bias_init: tuple | None = None,
                 use_seasonal_residual: bool = True):
        super().__init__()
        self.horizon = horizon
        self.use_seasonal_residual = use_seasonal_residual
        self.input_proj = nn.Linear(6, hidden_dim)                          
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, horizon * 2)
        if use_seasonal_residual:
            _zero_init_head(self.head)
        else:
            _init_softplus_output_bias(self.head, output_bias_init, horizon)

    def forward(self, x, time_feat, extra=None, seasonal_horizon=None, adj_physical=None, adj_corr=None):
        B, T, N, _ = x.shape
        tf = time_feat.unsqueeze(2).expand(-1, -1, N, -1)
        inp = torch.cat([torch.log1p(x), tf], dim=-1)                     
        inp = self.input_proj(inp)                                                  
        inp = inp.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        _, hN = self.gru(inp)
        raw_pred = self.head(hN[-1])
        raw_pred = raw_pred.reshape(B, N, self.horizon, 2).permute(0, 2, 1, 3)
        if self.use_seasonal_residual:
            correction = torch.clamp(raw_pred, -self.CORRECTION_CLAMP, self.CORRECTION_CLAMP)
            pred = (seasonal_horizon + self.RESIDUAL_FLOOR) * torch.exp(correction)
        else:
            pred = F.softplus(raw_pred)
        return {"pred": pred}
