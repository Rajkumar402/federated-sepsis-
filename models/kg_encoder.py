"""Relation-aware Graph Attention encoder for the clinical sepsis knowledge graph.

Uses the typed clinical edges stored in `kg/sepsis_kg.pt` (`edge_type`:
sepsis_marker, hemodynamic, respiratory_acid_base, renal_metabolic,
hepatic_coagulation, demographic_context, plus self-loops) together with
`edge_weight`. Runs purely in PyTorch (`torch_rgat`) so it works identically on
PyTorch 2.1-2.16+ without PyG `torch.jit.script` version conflicts.

Optionally supports PyTorch Geometric's `GATv2Conv` when explicitly requested
on compatible PyTorch versions (`use_pyg=True`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATv2Conv  # type: ignore

    HAS_PYG = True
    PYG_FALLBACK_REASON: Optional[str] = None
except Exception as exc:
    GATv2Conv = None  # type: ignore[assignment]
    HAS_PYG = False
    PYG_FALLBACK_REASON = f"{type(exc).__name__}: {exc}"


class _RelationalEdgeAttentionLayer(nn.Module):
    """Pure-PyTorch relation-aware weighted graph attention layer (RGAT)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_relations: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        # Learnable relation-type embedding modulates both attention and messages
        self.rel_emb = nn.Embedding(num_relations, out_dim)
        self.attn_vec = nn.Parameter(torch.empty(out_dim))
        self.edge_bias = nn.Linear(1, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.lin_src.weight)
        nn.init.xavier_uniform_(self.lin_dst.weight)
        nn.init.normal_(self.rel_emb.weight, std=0.05)
        nn.init.normal_(self.attn_vec, std=0.05)
        nn.init.constant_(self.edge_bias.weight, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        num_nodes = x.size(0)

        h_src = self.lin_src(x)
        h_dst = self.lin_dst(x)
        # Shift self-loop sentinel (-1) to the last embedding slot
        rel_ids = torch.where(
            edge_type >= 0, edge_type, torch.full_like(edge_type, self.rel_emb.num_embeddings - 1)
        ).clamp(0, self.rel_emb.num_embeddings - 1)
        r_vec = self.rel_emb(rel_ids)

        msg = h_src[src] + r_vec
        e_in = F.leaky_relu(msg + h_dst[dst], negative_slope=0.2)
        logits = (e_in * self.attn_vec).sum(dim=-1) + self.edge_bias(
            edge_weight.unsqueeze(-1)
        ).squeeze(-1)

        # Numerically stable segment softmax grouped by destination node `dst`
        max_per_dst = torch.full(
            (num_nodes,), -1e9, device=logits.device, dtype=logits.dtype
        )
        max_per_dst.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
        exp_scores = torch.exp(logits - max_per_dst[dst])
        denom = torch.zeros(num_nodes, device=logits.device, dtype=logits.dtype)
        denom.index_add_(0, dst, exp_scores)
        alpha = exp_scores / (denom[dst] + 1e-12)
        alpha = self.dropout(alpha)

        out = torch.zeros((num_nodes, h_src.size(1)), device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, msg * alpha.unsqueeze(-1))
        return out


class KGEncoder(nn.Module):
    """Encodes the 41-node medical knowledge graph into dense embeddings (41, d_model)."""

    def __init__(
        self,
        kg_data: Dict[str, object],
        d_model: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.15,
        use_pyg: bool = False,
    ) -> None:
        super().__init__()
        edge_index: torch.Tensor = kg_data["edge_index"]  # type: ignore[assignment]
        edge_weight: torch.Tensor = kg_data["edge_weight"]  # type: ignore[assignment]
        node_features: torch.Tensor = kg_data["node_features"]  # type: ignore[assignment]
        edge_type = kg_data.get("edge_type")
        if edge_type is None:
            edge_type_t = torch.zeros(edge_index.size(1), dtype=torch.long)
            num_relations = 2
        else:
            edge_type_t = edge_type.long()  # type: ignore[union-attr]
            max_rel = int(edge_type_t.max().item()) if edge_type_t.numel() > 0 else 0
            num_relations = max(max_rel + 2, 7)  # +1 for zero-index, +1 for self-loop slot

        num_nodes, feat_dim = node_features.shape
        self.num_nodes = num_nodes
        self.d_model = d_model
        # Default to relation-aware pure-PyTorch RGAT so typed clinical edges are always used
        self.use_pyg = bool(use_pyg and HAS_PYG)
        self.backend_name = "pyg_gatv2" if self.use_pyg else "torch_rgat"

        # Non-trainable graph topology buffers (excluded from FL weight averaging)
        self.register_buffer("edge_index", edge_index.long(), persistent=False)
        self.register_buffer("edge_weight", edge_weight.float(), persistent=False)
        self.register_buffer("edge_type", edge_type_t, persistent=False)
        self.register_buffer("node_features", node_features.float(), persistent=False)

        # Learnable identity embedding per clinical node + structural feature projection
        self.node_id_emb = nn.Embedding(num_nodes, d_model)
        self.feat_proj = nn.Linear(feat_dim, d_model)
        self.in_norm = nn.LayerNorm(d_model)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)

        for _ in range(num_layers):
            if self.use_pyg:
                assert d_model % heads == 0, "d_model must be divisible by heads for GATv2Conv"
                self.convs.append(
                    GATv2Conv(
                        in_channels=d_model,
                        out_channels=d_model // heads,
                        heads=heads,
                        concat=True,
                        dropout=dropout,
                        edge_dim=1,
                        add_self_loops=False,
                    )
                )
            else:
                self.convs.append(
                    _RelationalEdgeAttentionLayer(
                        d_model, d_model, num_relations=num_relations, dropout=dropout
                    )
                )
            self.norms.append(nn.LayerNorm(d_model))

    def forward(self) -> torch.Tensor:
        """Compute updated node embeddings of shape (num_nodes, d_model)."""
        node_ids = torch.arange(self.num_nodes, device=self.node_features.device)
        h = self.in_norm(self.node_id_emb(node_ids) + self.feat_proj(self.node_features))

        for conv, norm in zip(self.convs, self.norms):
            if self.use_pyg:
                delta = conv(h, self.edge_index, edge_attr=self.edge_weight.unsqueeze(-1))
            else:
                delta = conv(h, self.edge_index, self.edge_weight, self.edge_type)
            h = norm(h + self.dropout(F.gelu(delta)))
        return h

    @torch.no_grad()
    def export_node_embeddings(self, output_path: Path, node_names=None) -> Path:
        """Save current node embeddings tensor for inspection or downstream reuse."""
        self.eval()
        embeddings = self.forward().detach().cpu()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"embeddings": embeddings, "node_names": node_names}, output_path)
        return output_path
