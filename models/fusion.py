"""Cross-attention fusion between Temporal Transformer and Medical Knowledge Graph."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from models.kg_encoder import KGEncoder
from models.temporal_transformer import (
    TemporalTransformerClassifier,
    TemporalTransformerEncoder,
)


class CrossAttentionFusionModel(nn.Module):
    """Fuses patient temporal representations with knowledge-graph embeddings.

    How patient-specific KG grounding works:
      1. Temporal Transformer encodes the 24h clinical window -> `h_temp (B, d_model)`.
      2. KG Encoder propagates clinical relations across 41 nodes -> `E_kg (41, d_model)`.
      3. Each variable node embedding `E_kg[0..39]` is modulated by the patient's
         current normalized observation value via a tanh gate so elevated biomarkers
         (e.g., high Lactate, low MAP) actively shift cross-attention.
      4. Multi-head cross-attention queries the 41 KG nodes using `h_temp`, producing
         `h_kg (B, d_model)` and interpretable variable attention weights `(B, 41)`.
      5. Gated fusion head outputs a single sepsis logit (apply sigmoid outside or use
         `BCEWithLogitsLoss` / temperature scaling for calibration).
    """

    def __init__(
        self,
        kg_data: Dict[str, object],
        input_dim: int = 40,
        num_clinical_features: int = 40,
        d_model: int = 64,
        nhead: int = 4,
        transformer_layers: int = 2,
        kg_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_clinical_features = num_clinical_features
        assert input_dim % num_clinical_features == 0, (
            f"input_dim ({input_dim}) must be a multiple of num_clinical_features ({num_clinical_features})"
        )
        self.num_streams = input_dim // num_clinical_features  # 1 (val), 2 (val+obs), or 3 (val+obs+dt)
        self.d_model = d_model

        self.temporal_encoder = TemporalTransformerEncoder(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=transformer_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        self.kg_encoder = KGEncoder(
            kg_data=kg_data,
            d_model=d_model,
            num_layers=kg_layers,
            heads=nhead,
            dropout=dropout,
        )

        # Patient-value conditioning gate for the 40 clinical variable KG nodes
        # Uses [value], [value, obs], or [value, obs, delta_t] streams seamlessly
        self.value_gate = nn.Sequential(
            nn.Linear(self.num_streams, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.var_norm = nn.LayerNorm(d_model)

        # Cross-attention: temporal patient state attends over KG clinical nodes
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.kg_ctx_norm = nn.LayerNorm(d_model)

        # Learnable residual mix keeps KG additive and prevents overfitting degradation
        self.kg_residual_gate = nn.Parameter(torch.tensor(0.5))

        # Fusion classification head
        self.fusion_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        h_temp, _ = self.temporal_encoder(x, padding_mask=padding_mask)  # (B, d_model)
        e_kg = self.kg_encoder()  # (41, d_model)

        # Current hour clinical streams (left-padded windows => index -1 is current)
        streams = [
            x[:, -1, s * self.num_clinical_features : (s + 1) * self.num_clinical_features].unsqueeze(-1)
            for s in range(self.num_streams)
        ]
        gate_in = torch.cat(streams, dim=-1)  # (B, 40, num_streams)

        var_nodes = e_kg[: self.num_clinical_features].unsqueeze(0).expand(batch_size, -1, -1)
        gate = torch.tanh(self.value_gate(gate_in))  # (B, 40, d_model)
        var_ctx = self.var_norm(var_nodes * (1.0 + gate))

        # Append the explicit Sepsis prototype node(s)
        sepsis_nodes = e_kg[self.num_clinical_features :].unsqueeze(0).expand(batch_size, -1, -1)
        kg_tokens = torch.cat([var_ctx, sepsis_nodes], dim=1)  # (B, 41, d_model)

        query = h_temp.unsqueeze(1)  # (B, 1, d_model)
        h_kg, attn_weights = self.cross_attn(
            query=query,
            key=kg_tokens,
            value=kg_tokens,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        h_kg = self.kg_ctx_norm(h_kg.squeeze(1))  # (B, d_model)
        h_kg_mixed = torch.sigmoid(self.kg_residual_gate) * h_kg

        fused = torch.cat([h_temp, h_kg_mixed, h_temp * h_kg_mixed], dim=-1)
        logits = self.fusion_head(fused).squeeze(-1)  # (B,)

        if return_attention:
            return logits, attn_weights.squeeze(1)  # (B,), (B, 41)
        return logits


def build_model(
    use_kg: bool = True,
    kg_data: Optional[Dict[str, object]] = None,
    input_dim: int = 40,
    num_clinical_features: int = 40,
    d_model: int = 64,
    nhead: int = 4,
    transformer_layers: int = 2,
    kg_layers: int = 2,
    dim_feedforward: int = 128,
    dropout: float = 0.15,
    max_len: int = 128,
) -> nn.Module:
    """Factory creating either the KG-fused model or the Temporal Transformer baseline."""
    if use_kg:
        if kg_data is None:
            raise ValueError("kg_data must be provided when use_kg=True")
        return CrossAttentionFusionModel(
            kg_data=kg_data,
            input_dim=input_dim,
            num_clinical_features=num_clinical_features,
            d_model=d_model,
            nhead=nhead,
            transformer_layers=transformer_layers,
            kg_layers=kg_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
    return TemporalTransformerClassifier(
        input_dim=input_dim,
        d_model=d_model,
        nhead=nhead,
        num_layers=transformer_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        max_len=max_len,
    )
