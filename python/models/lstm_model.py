"""
Bidirectional LSTM encoder with attention for vulnerability text.

Architecture (from the report, Section 7.3.1):
  - Embedding (300d, GloVe-initialisable)
  - 2-layer BiLSTM (256 units/direction)
  - Self-attention pooling -> fixed-length context vector

How it works:
  1. Token IDs → Embedding layer → dense vectors (batch, seq_len, 300)
  2. BiLSTM reads sequence forward and backward → (batch, seq_len, 512)
     - 512 = 256 hidden units × 2 directions
  3. Attention mechanism weighs each timestep's importance → (batch, 512)
  4. Dropout → final representation ready for classification heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LSTMConfig
from models.attention import Attention  # Shared attention mechanism



class BiLSTMEncoder(nn.Module):
    """
    BiLSTM shared encoder that outputs a fixed-size representation
    suitable for feeding into multi-task classification heads.
    
    LSTM (Long Short-Term Memory) is a type of recurrent neural network that:
    - Reads text sequentially, word by word
    - Maintains a "memory" of what it has seen so far
    - Uses gates to decide what to remember and what to forget
    
    Bidirectional means it reads the text twice:
    - Forward pass: left → right ("SQL injection allows...")
    - Backward pass: right → left ("...allows injection SQL")
    - Combines both directions for richer understanding
    
    Why LSTM for CVE descriptions?
    - Captures word order: "allows remote execution" vs "execution allows remote"
    - Long-range dependencies: connects "buffer overflow" at start with "code execution" at end
    - Context-aware: word meaning depends on surrounding words
    """

    def __init__(self, vocab_size: int, cfg: LSTMConfig):
        """
        Initialize BiLSTM encoder.
        
        Args:
            vocab_size (int): Total number of unique words in vocabulary.
                             Example: 50000 means we have 50k different words.
                             
            cfg (LSTMConfig): Configuration object containing:
                - embedding_dim (int): Word vector size (default: 300).
                                      Each word → 300-dimensional vector.
                                      
                - hidden_dim (int): LSTM hidden units per direction (default: 256).
                                   Total output = 256 × 2 = 512 (bidirectional).
                                   More units = more memory capacity.
                                   
                - num_layers (int): Number of stacked LSTM layers (default: 2).
                                   Layer 1 output feeds into Layer 2 input.
                                   More layers = deeper understanding.
                                   
                - dropout (float): Dropout probability (default: 0.3).
                                  Randomly zeros 30% of connections during training.
                                  Prevents overfitting.
                                  
                - bidirectional (bool): Whether to use BiLSTM (default: True).
                                       True = read both directions.
                                       False = only left→right.
                                       
                - use_attention (bool): Whether to use attention pooling (default: True).
                                       True = weighted sum of all timesteps.
                                       False = just use last timestep.
        
        Example configuration:
            vocab_size = 50000
            embedding_dim = 300
            hidden_dim = 256
            num_layers = 2
            bidirectional = True
            
            Result: 2-layer BiLSTM with 512-dim output (256×2 directions)
        """
        super().__init__()
        self.cfg = cfg
        # Total hidden size = hidden_dim × 2 if bidirectional, else just hidden_dim
        # Example: 256 × 2 = 512 for BiLSTM
        total_hidden = cfg.hidden_dim * (2 if cfg.bidirectional else 1)

        # Embedding layer: maps token IDs (integers) to dense vectors
        # padding_idx=0 means token 0 (padding) always maps to zero vector
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,  # e.g., 50000 tokens
            embedding_dim=cfg.embedding_dim,  # e.g., 300-dim vectors
            padding_idx=0,  # padding tokens don't get gradients
        )
        
        # LSTM layer: processes sequence of embeddings
        self.lstm = nn.LSTM(
            input_size=cfg.embedding_dim,  # 300-dim word vectors
            hidden_size=cfg.hidden_dim,  # 256 units per direction
            num_layers=cfg.num_layers,  # 2 stacked LSTM layers
            batch_first=True,  # input shape is (batch, seq_len, features)
            bidirectional=cfg.bidirectional,  # read sequence both ways
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,  # dropout between LSTM layers
        )
        self.dropout = nn.Dropout(cfg.dropout)  # dropout on embeddings and final output

        # Optional attention pooling (default: enabled)
        if cfg.use_attention:
            self.attention = Attention(total_hidden)
        else:
            self.attention = None

        # Output dimension that classification heads will receive
        self.output_dim = total_hidden  # 512 for BiLSTM with 256 units/direction

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) LongTensor of token indices.
                       Example: [[42, 1337, 89, 0, 0], [12, 34, 56, 78, 90]]
        Returns:
            representation: (batch, output_dim) — fixed-size vector per sample
                            Example shape: (32, 512) for batch_size=32
        """
        # Step 1: Convert token IDs to dense embeddings
        # Shape: (batch, seq_len, embedding_dim) e.g., (32, 256, 300)
        embedded = self.dropout(self.embedding(input_ids))
        
        # Step 2: Run BiLSTM over the sequence
        # lstm_out shape: (batch, seq_len, hidden_dim*2) e.g., (32, 256, 512)
        # _ = (h_n, c_n) final hidden/cell states — we don't use them
        lstm_out, _ = self.lstm(embedded)

        # Step 3: Pool the sequence into a single vector
        if self.attention is not None:
            # Attention-weighted pooling: learns which timesteps matter most
            representation = self.attention(lstm_out)  # (batch, 512)
        else:
            # Simple pooling: just take the last timestep's output
            # For BiLSTM, lstm_out[:, -1, :] contains both forward and backward final states
            representation = lstm_out[:, -1, :]

        # Step 4: Apply dropout before passing to classification heads
        return self.dropout(representation)
