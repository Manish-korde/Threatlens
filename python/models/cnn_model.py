"""
CNN text encoder for vulnerability classification.

Architecture (from the report, Section 7.3.2 — Kim 2014 style):
  - Embedding (300d)
  - Parallel conv filters with widths [2, 3, 4], 128 filters each
  - Max-over-time pooling
  - Concatenation -> FC(256) -> shared representation

How it works:
  1. Token IDs → Embedding → (batch, seq_len, 300)
  2. Transpose to (batch, 300, seq_len) for Conv1d (channels-first format)
  3. Three parallel 1D convolutions detect n-gram patterns:
     - Filter size 2: detects bigrams like "sql injection"
     - Filter size 3: detects trigrams like "remote code execution"
     - Filter size 4: detects 4-grams like "denial of service attack"
  4. Max-pool each filter's output → single value per filter
  5. Concatenate all filter outputs → (batch, 384) where 384 = 128 filters × 3 sizes
  6. FC layer → (batch, 256) final representation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CNNConfig


class CNNEncoder(nn.Module):
    """
    Multi-kernel CNN encoder that outputs a fixed-size representation.
    
    This encoder treats text as a 1D sequence and applies parallel convolutional
    filters to detect n-gram patterns (like "SQL injection", "buffer overflow").
    
    Architecture flow:
      Input text → Embedding → Conv filters (parallel) → Max pooling → FC → Output
    """

    def __init__(self, vocab_size: int, cfg: CNNConfig):
        """
        Initialize the CNN text encoder.
        
        Args:
            vocab_size (int): Total number of unique words in vocabulary.
                             Example: 50000 means we have 50k different words.
                             Each word gets a unique integer ID (0-49999).
                             
            cfg (CNNConfig): Configuration object containing hyperparameters:
                - embedding_dim (int): Size of word vectors (default: 300).
                                      Each word is represented as a 300-dimensional vector.
                - num_filters (int): Number of filters per kernel size (default: 128).
                                    More filters = more patterns detected.
                - filter_sizes (List[int]): Kernel sizes for convolutions (default: [2,3,4]).
                                           2 = bigrams, 3 = trigrams, 4 = 4-grams.
                - dropout (float): Dropout probability (default: 0.5).
                                  Randomly zeros 50% of neurons during training to prevent overfitting.
                - fc_hidden_dim (int): Output dimension (default: 256).
                                      Final representation size.
        
        Example:
            vocab_size = 50000  # We have 50k unique words
            cfg.embedding_dim = 300  # Each word → 300-dim vector
            cfg.num_filters = 128  # 128 filters per kernel size
            cfg.filter_sizes = [2, 3, 4]  # Detect 2-grams, 3-grams, 4-grams
            
            Total filters = 128 × 3 = 384 features after concatenation
        """
        super().__init__()
        self.cfg = cfg

        # Embedding layer: maps token IDs to dense vectors
        # padding_idx=0 means padding tokens always map to zero vector
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,  # e.g., 50000 tokens
            embedding_dim=cfg.embedding_dim,  # e.g., 300-dim vectors
            padding_idx=0,  # padding tokens don't contribute to gradients
        )

        # Parallel convolution branches — one for each n-gram size
        # Each Conv1d detects patterns of a specific width in the sequence
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=cfg.embedding_dim,  # 300 input features (embedding dim)
                out_channels=cfg.num_filters,  # 128 output features per filter size
                kernel_size=ks,  # 2, 3, or 4 (bigram, trigram, 4-gram)
            )
            for ks in cfg.filter_sizes  # [2, 3, 4] by default
        ])

        # Total features after concatenating all filter outputs
        # Example: 128 filters × 3 sizes = 384 features
        total_filters = cfg.num_filters * len(cfg.filter_sizes)
        
        # Fully connected layer to compress concatenated features
        self.fc = nn.Linear(total_filters, cfg.fc_hidden_dim)  # 384 → 256
        self.dropout = nn.Dropout(cfg.dropout)  # applied twice (Kim 2014)

        # Output dimension that classification heads will receive
        self.output_dim = cfg.fc_hidden_dim  # 256

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: convert token IDs to embeddings, apply CNN, pool, and project.
        
        Args:
            input_ids (torch.Tensor): Token indices for each word in the batch.
                                     Shape: (batch_size, seq_len)
                                     Example: [[42, 1337, 89, 0, 0], [12, 34, 56, 78, 90]]
                                     
                                     - batch_size: Number of CVE descriptions in this batch (e.g., 32)
                                     - seq_len: Maximum sequence length (e.g., 256 tokens)
                                     - Values: Integer IDs from 0 to vocab_size-1
                                     - 0 = padding token (for shorter sequences)
        
        Returns:
            torch.Tensor: Fixed-size representation vector for each sample.
                         Shape: (batch_size, output_dim)
                         Example shape: (32, 256) for batch_size=32
                         
                         This vector encodes the entire CVE description and is
                         passed to the classification heads for predictions.
        
        Processing steps:
            1. Embedding lookup: token IDs → dense vectors (batch, seq_len, 300)
            2. Transpose: (batch, 300, seq_len) for Conv1d
            3. Parallel convolutions: detect n-gram patterns
            4. Max pooling: extract strongest pattern per filter
            5. Concatenate: combine all filter outputs
            6. Dropout: regularization
            7. FC layer: project to final dimension
            8. Dropout again: more regularization
        
        Example:
            Input:  [[42, 1337, 89, 0, 0]]  # 1 CVE description, 5 tokens (3 real + 2 padding)
            Output: [[0.23, -0.45, 0.67, ...]]  # 256-dim vector representing this CVE
        """
        # Step 1: Convert token IDs to dense embeddings
        # Shape: (batch, seq_len, embedding_dim) e.g., (32, 256, 300)
        embedded = self.embedding(input_ids)
        
        # Step 2: Transpose for Conv1d (expects channels-first: batch, features, length)
        # Shape: (batch, embedding_dim, seq_len) e.g., (32, 300, 256)
        embedded = embedded.transpose(1, 2)

        # Step 3: Apply each convolutional filter in parallel
        conv_outs = []
        for conv in self.convs:
            # Conv1d output shape: (batch, num_filters, seq_len - kernel_size + 1)
            # Example for kernel_size=3: (32, 128, 254)
            c = F.relu(conv(embedded))
            
            # Max-over-time pooling: take the maximum activation across the sequence
            # This captures the most important n-gram pattern detected by this filter
            # Shape after pooling: (batch, num_filters) e.g., (32, 128)
            c = F.max_pool1d(c, c.size(2)).squeeze(2)
            conv_outs.append(c)

        # Step 4: Concatenate outputs from all filter sizes
        # Shape: (batch, num_filters * len(filter_sizes)) e.g., (32, 384)
        concatenated = torch.cat(conv_outs, dim=1)
        
        # Step 5: Apply dropout (first time)
        dropped = self.dropout(concatenated)
        
        # Step 6: Fully connected layer with ReLU activation
        # Shape: (batch, fc_hidden_dim) e.g., (32, 256)
        representation = F.relu(self.fc(dropped))
        
        # Step 7: Apply dropout again (second time, as in Kim 2014)
        return self.dropout(representation)
