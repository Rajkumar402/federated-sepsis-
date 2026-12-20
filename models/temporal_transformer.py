"""Temporal Transformer encoder for hourly ICU clinical time-series windows."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding over hourly timesteps."""

    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TemporalTransformerEncoder(nn.Module):
    """Encodes a left-padded hourly clinical window into a patient representation.

    Args:
        input_dim: Number of clinical features per hour (40 for PhysioNet 2019).
        d_model: Hidden transformer dimension.
        nhead: Number of self-attention heads.
        num_layers: Number of TransformerEncoder layers.
        dim_feedforward: Feed-forward inner dimension.
        dropout: Dropout probability.
        max_len: Maximum supported window length.
    """

    def __init__(
        self,
        input_dim: int = 40,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Learned temporal attention pooling combined with the current hour state
        self.attn_pool = nn.Linear(d_model, 1)
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (B, T, input_dim) normalized hourly clinical features.
            padding_mask: (B, T) boolean mask where True indicates a padded timestep.

        Returns:
            h_temp: (B, d_model) pooled temporal representation.
            h_seq: (B, T, d_model) per-hour contextualized embeddings.
        """
        if padding_mask is not None:
            # Guarantee at least the final (current) hour is valid to avoid NaN softmax
            safe_mask = padding_mask.clone().bool()
            safe_mask[:, -1] = False
        else:
            safe_mask = None

        h = self.input_proj(x)
        h = self.pos_encoder(h)
        h_seq = self.transformer(h, src_key_padding_mask=safe_mask)
        h_seq = self.out_norm(h_seq)

        attn_scores = self.attn_pool(h_seq).squeeze(-1)  # (B, T)
        if safe_mask is not None:
            attn_scores = attn_scores.masked_fill(safe_mask, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        h_attn = torch.bmm(attn_weights.unsqueeze(1), h_seq).squeeze(1)  # (B, d_model)

        # Because preprocessing left-pads windows, index -1 is always the current hour
        h_last = h_seq[:, -1, :]
        h_temp = self.pool_proj(torch.cat([h_attn, h_last], dim=-1))
        return h_temp, h_seq


class TemporalTransformerClassifier(nn.Module):
    """Standalone Temporal Transformer baseline (no knowledge graph)."""

    def __init__(
        self,
        input_dim: int = 40,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.15,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = TemporalTransformerEncoder(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        self.head = nn.Sequential(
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
    ):
        h_temp, _ = self.encoder(x, padding_mask=padding_mask)
        logits = self.head(h_temp).squeeze(-1)  # (B,)
        if return_attention:
            return logits, None
        return logits
