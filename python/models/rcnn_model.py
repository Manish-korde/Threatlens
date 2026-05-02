"""
Recurrent Convolutional Neural Network (RCNN) for vulnerability text.

Why RCNN for Vulnerability Analysis?
====================================
RCNN combines the strengths of both RNN and CNN:
  1. BiLSTM captures sequential context and long-range dependencies
  2. CNN extracts local n-gram patterns (e.g., "SQL injection", "buffer overflow")
  3. Together: contextual word representations + pattern detection

Architecture (Lai et al. 2015):
  - Embedding (300d)
  - BiLSTM to enrich word representations with context
  - CNN filters over contextualized embeddings
  - Max-pooling to extract most salient features
  - FC layer → fixed representation

Why suitable for CVE descriptions?
  - CVE text has both sequential structure AND key phrases
  - Example: "A buffer overflow in Apache 2.4.49 allows remote code execution"
    * BiLSTM learns: "buffer overflow" appears before "allows" (causal flow)
    * CNN detects: "buffer overflow", "remote code execution" as patterns
  - Better than LSTM alone: CNN adds explicit n-gram detection
  - Better than CNN alone: BiLSTM adds word-order and context awareness
  - Hybrid approach often outperforms single-architecture models

Use case:
  - When you want the best of both worlds
  - Slightly slower than pure CNN, but more accurate
  - Good for ensemble diversity (different from pure LSTM/CNN)

Expected performance:
  - Accuracy: between LSTM and BERT (closer to BERT)
  - Speed: slower than CNN, faster than LSTM
  - Parameters: ~25-30M (more than LSTM due to both components)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LSTMConfig, CNNConfig


class RCNNEncoder(nn.Module):
    """
    Recurrent CNN: BiLSTM → CNN → pooling
    Combines contextual representations with local pattern detection.
    """

    def __init__(self, vocab_size: int, lstm_cfg: LSTMConfig, cnn_cfg: CNNConfig):
        """
        Args:
            vocab_size: Number of unique tokens in vocabulary (e.g., 50000)
            lstm_cfg: LSTM hyperparameters (embedding_dim, hidden_dim, etc.)
            cnn_cfg: CNN hyperparameters (num_filters, filter_sizes, etc.)
        """
        super().__init__()
        self.lstm_cfg = lstm_cfg
        self.cnn_cfg = cnn_cfg
        
        # Embedding layer: shared by both LSTM and CNN
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=lstm_cfg.embedding_dim,
            padding_idx=0,
        )
        
        # BiLSTM to capture sequential context
        # Output: contextualized word representations
        self.lstm = nn.LSTM(
            input_size=lstm_cfg.embedding_dim,
            hidden_size=lstm_cfg.hidden_dim,
            num_layers=1,  # Single layer is enough (CNN will extract features)
            batch_first=True,
            bidirectional=True,
        )
        
        lstm_out_dim = lstm_cfg.hidden_dim * 2  # Bidirectional doubles the size
        
        # CNN on top of LSTM outputs
        # Each filter detects patterns in the contextualized representations
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=lstm_out_dim,  # Input: BiLSTM output (512-dim)
                out_channels=cnn_cfg.num_filters,  # Output: 128 filters per size
                kernel_size=ks,  # 2, 3, or 4 (bigram, trigram, 4-gram)
            )
            for ks in cnn_cfg.filter_sizes
        ])
        
        # Total features after concatenating all filter outputs
        total_filters = cnn_cfg.num_filters * len(cnn_cfg.filter_sizes)
        
        # Fully connected layer to compress concatenated features
        self.fc = nn.Linear(total_filters, cnn_cfg.fc_hidden_dim)
        self.dropout = nn.Dropout(cnn_cfg.dropout)
        
        # Output dimension that classification heads will receive
        self.output_dim = cnn_cfg.fc_hidden_dim  # 256

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) LongTensor of token indices.
        Returns:
            representation: (batch, output_dim) — fixed-size vector per sample
        """
        # Step 1: Convert token IDs to dense embeddings
        # Shape: (batch, seq_len, embedding_dim) e.g., (32, 256, 300)
        embedded = self.embedding(input_ids)
        
        # Step 2: Run BiLSTM to get contextualized representations
        # Each word embedding is now enriched with context from surrounding words
        # Shape: (batch, seq_len, lstm_out_dim) e.g., (32, 256, 512)
        lstm_out, _ = self.lstm(embedded)
        
        # Step 3: Transpose for Conv1d (expects channels-first: batch, features, length)
        # Shape: (batch, lstm_out_dim, seq_len) e.g., (32, 512, 256)
        lstm_out = lstm_out.transpose(1, 2)

        # Step 4: Apply each convolutional filter in parallel
        conv_outs = []
        for conv in self.convs:
            # Conv1d output shape: (batch, num_filters, seq_len - kernel_size + 1)
            c = F.relu(conv(lstm_out))
            
            # Max-over-time pooling: take the maximum activation across the sequence
            # This captures the most important contextualized n-gram pattern
            # Shape after pooling: (batch, num_filters) e.g., (32, 128)
            c = F.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outs.append(c)

        # Step 5: Concatenate outputs from all filter sizes
        # Shape: (batch, num_filters * len(filter_sizes)) e.g., (32, 384)
        concatenated = torch.cat(conv_outs, dim=1)
        
        # Step 6: Apply dropout
        dropped = self.dropout(concatenated)
        
        # Step 7: Fully connected layer with ReLU activation
        # Shape: (batch, fc_hidden_dim) e.g., (32, 256)
        representation = F.relu(self.fc(dropped))
        
        # Step 8: Apply dropout again before classification heads
        return self.dropout(representation)
