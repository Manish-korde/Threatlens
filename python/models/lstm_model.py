"""
Bidirectional LSTM encoder with attention for vulnerability text.

Architecture (from the report, Section 7.3.1):
  - Embedding (300d, GloVe-initialisable)
  - 2-layer BiLSTM (256 units/direction)
  - Self-attention pooling -> fixed-length context vector
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LSTMConfig


class Attention(nn.Module):
    """Additive (Bahdanau-style) attention over LSTM hidden states."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.context = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lstm_output: (batch, seq_len, hidden_dim)
        Returns:
            context_vector: (batch, hidden_dim)
        """
        energy = torch.tanh(self.attn(lstm_output))       # (B, L, H)
        scores = self.context(energy).squeeze(-1)          # (B, L)
        weights = F.softmax(scores, dim=1)                 # (B, L)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (B, H)
        return context


class BiLSTMEncoder(nn.Module):
    """
    BiLSTM shared encoder that outputs a fixed-size representation
    suitable for feeding into multi-task classification heads.
    """

    def __init__(self, vocab_size: int, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        total_hidden = cfg.hidden_dim * (2 if cfg.bidirectional else 1)

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=cfg.embedding_dim,
            padding_idx=0,
        )
        self.lstm = nn.LSTM(
            input_size=cfg.embedding_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)

        if cfg.use_attention:
            self.attention = Attention(total_hidden)
        else:
            self.attention = None

        self.output_dim = total_hidden

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) LongTensor of token indices.
        Returns:
            representation: (batch, output_dim)
        """
        embedded = self.dropout(self.embedding(input_ids))  # (B, L, E)
        lstm_out, _ = self.lstm(embedded)                   # (B, L, H*2)

        if self.attention is not None:
            representation = self.attention(lstm_out)        # (B, H*2)
        else:
            # Use final hidden state (fwd + bwd concatenated)
            representation = lstm_out[:, -1, :]

        return self.dropout(representation)
