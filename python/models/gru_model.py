"""
Bidirectional GRU encoder for vulnerability text.

Why GRU for Vulnerability Analysis?
===================================
GRU (Gated Recurrent Unit) is a simplified version of LSTM that:
  1. Has fewer parameters (no separate cell state) → 20-30% faster training
  2. Performs similarly to LSTM on text classification tasks
  3. Less prone to overfitting on medium-sized datasets like NVD (~126k samples)
  4. Better gradient flow than vanilla RNN, handles long sequences well

Architecture:
  - Embedding (300d, same as LSTM)
  - 2-layer BiGRU (256 units/direction)
  - Self-attention pooling → fixed-length context vector
  - Dropout regularization

Why suitable for CVE descriptions?
  - CVE descriptions are sequential text (200-300 tokens typically)
  - GRU captures temporal dependencies: "allows remote attackers to execute..."
  - Bidirectional reading helps: context from both directions matters
  - Attention focuses on key vulnerability indicators (e.g., "SQL injection", "buffer overflow")
  - Faster than LSTM, so better for CPU training and real-time inference

Comparison to LSTM:
  - LSTM: 3 gates (input, forget, output) + cell state
  - GRU: 2 gates (reset, update) + hidden state only
  - Result: GRU is simpler, faster, and often performs just as well
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LSTMConfig
from models.attention import Attention  # Shared attention mechanism



class BiGRUEncoder(nn.Module):
    """
    BiGRU shared encoder that outputs a fixed-size representation
    suitable for feeding into multi-task classification heads.
    """

    def __init__(self, vocab_size: int, cfg: LSTMConfig):
        """
        Args:
            vocab_size: Number of unique tokens in vocabulary (e.g., 50000)
            cfg: LSTMConfig (reused for GRU — same hyperparameters work well)
        """
        super().__init__()
        self.cfg = cfg
        # Total hidden size = hidden_dim × 2 if bidirectional, else just hidden_dim
        total_hidden = cfg.hidden_dim * (2 if cfg.bidirectional else 1)

        # Embedding layer: maps token IDs (integers) to dense vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=cfg.embedding_dim,
            padding_idx=0,
        )
        
        # GRU layer: processes sequence of embeddings
        # Key difference from LSTM: GRU has no cell state, only hidden state
        self.gru = nn.GRU(
            input_size=cfg.embedding_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(cfg.dropout)

        # Optional attention pooling (default: enabled)
        if cfg.use_attention:
            self.attention = Attention(total_hidden)
        else:
            self.attention = None

        # Output dimension that classification heads will receive
        self.output_dim = total_hidden  # 512 for BiGRU with 256 units/direction

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) LongTensor of token indices.
        Returns:
            representation: (batch, output_dim) — fixed-size vector per sample
        """
        # Step 1: Convert token IDs to dense embeddings
        embedded = self.dropout(self.embedding(input_ids))
        
        # Step 2: Run BiGRU over the sequence
        # gru_out shape: (batch, seq_len, hidden_dim*2)
        # _ = h_n final hidden state — we don't use it directly
        gru_out, _ = self.gru(embedded)

        # Step 3: Pool the sequence into a single vector
        if self.attention is not None:
            # Attention-weighted pooling: learns which timesteps matter most
            representation = self.attention(gru_out)
        else:
            # Simple pooling: just take the last timestep's output
            representation = gru_out[:, -1, :]

        # Step 4: Apply dropout before passing to classification heads
        return self.dropout(representation)
