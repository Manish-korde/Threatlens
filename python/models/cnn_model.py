"""
CNN text encoder for vulnerability classification.

Architecture (from the report, Section 7.3.2 — Kim 2014 style):
  - Embedding (300d)
  - Parallel conv filters with widths [2, 3, 4], 128 filters each
  - Max-over-time pooling
  - Concatenation -> FC(256) -> shared representation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CNNConfig


class CNNEncoder(nn.Module):
    """
    Multi-kernel CNN encoder that outputs a fixed-size representation.
    """

    def __init__(self, vocab_size: int, cfg: CNNConfig):
        super().__init__()
        self.cfg = cfg

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=cfg.embedding_dim,
            padding_idx=0,
        )

        # Parallel convolution branches
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=cfg.embedding_dim,
                out_channels=cfg.num_filters,
                kernel_size=ks,
            )
            for ks in cfg.filter_sizes
        ])

        total_filters = cfg.num_filters * len(cfg.filter_sizes)  # 384
        self.fc = nn.Linear(total_filters, cfg.fc_hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)

        self.output_dim = cfg.fc_hidden_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) LongTensor of token indices.
        Returns:
            representation: (batch, output_dim)
        """
        embedded = self.embedding(input_ids)            # (B, L, E)
        embedded = embedded.transpose(1, 2)             # (B, E, L) for Conv1d

        conv_outs = []
        for conv in self.convs:
            c = F.relu(conv(embedded))                  # (B, F, L')
            c = F.max_pool1d(c, c.size(2)).squeeze(2)   # (B, F) max-over-time
            conv_outs.append(c)

        concatenated = torch.cat(conv_outs, dim=1)      # (B, F*num_kernels)
        dropped = self.dropout(concatenated)
        representation = F.relu(self.fc(dropped))        # (B, fc_hidden_dim)
        return self.dropout(representation)
