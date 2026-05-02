"""
Shared Attention Mechanism
===========================
Additive (Bahdanau-style) attention used by LSTM and GRU models.

This module is shared between BiLSTM and BiGRU to avoid code duplication.
Both models use the same attention mechanism to pool sequence outputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """
    Additive (Bahdanau-style) attention over RNN hidden states.
    
    Attention mechanism learns which words in the CVE description are most
    important for classification. Instead of treating all words equally,
    it assigns higher weights to vulnerability-indicating words.
    
    Example:
        Input: "SQL injection in login form allows remote code execution"
        Attention might focus heavily on:
          - "SQL injection" (high weight)
          - "remote code execution" (high weight)
        And downweight:
          - "in", "form", "allows" (low weight)
    
    How it works:
        1. Transform each timestep's hidden state through a learned projection
        2. Compute a scalar "importance score" for each timestep
        3. Apply softmax to get attention weights (sum to 1)
        4. Weighted sum of all timesteps = context vector
    """

    def __init__(self, hidden_dim: int):
        """
        Initialize attention mechanism.
        
        Args:
            hidden_dim (int): Size of RNN output vectors.
                             For BiLSTM/BiGRU with 256 units/direction: hidden_dim = 512
                             (256 forward + 256 backward = 512 total)
                             
                             This is the dimension of each timestep's representation
                             that we want to compute attention over.
        
        Example:
            If RNN has 256 units per direction and is bidirectional:
            hidden_dim = 256 * 2 = 512
        """
        super().__init__()
        # Projects RNN output to attention space
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        # Computes scalar attention score per timestep
        self.context = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, rnn_output: torch.Tensor) -> torch.Tensor:
        """
        Compute attention-weighted context vector from RNN outputs.
        
        Args:
            rnn_output (torch.Tensor): BiRNN output for all timesteps.
                                       Shape: (batch_size, seq_len, hidden_dim)
                                       
                                       Example: (32, 256, 512)
                                       - 32 CVE descriptions in batch
                                       - 256 tokens per description
                                       - 512-dim vector per token (BiRNN output)
                                       
                                       Each token's vector contains information from:
                                       - All previous tokens (forward RNN)
                                       - All future tokens (backward RNN)
        
        Returns:
            torch.Tensor: Attention-weighted context vector.
                         Shape: (batch_size, hidden_dim)
                         Example: (32, 512)
                         
                         This is a single vector per CVE that summarizes the
                         entire description, with more weight on important words.
        
        Processing steps:
            1. Transform: Apply learned projection + tanh activation
               - Projects each timestep to attention space
               - tanh squashes values to [-1, 1]
               
            2. Score: Compute scalar importance score per timestep
               - Higher score = more important word
               - Shape: (batch, seq_len)
               
            3. Softmax: Normalize scores to probabilities
               - All weights sum to 1.0 per sample
               - Shape: (batch, seq_len)
               
            4. Weighted sum: Multiply each timestep by its weight and sum
               - Important words contribute more to final vector
               - Shape: (batch, hidden_dim)
        
        Example:
            Input:  RNN outputs for "SQL injection in login form"
            Scores: [0.4, 0.3, 0.05, 0.15, 0.1]  # SQL=0.4, injection=0.3, ...
            Output: Weighted combination emphasizing "SQL" and "injection"
        """
        # Step 1: Transform each timestep through tanh activation
        # Shape: (batch, seq_len, hidden_dim)
        energy = torch.tanh(self.attn(rnn_output))
        
        # Step 2: Compute scalar attention score for each timestep
        # Shape: (batch, seq_len)
        scores = self.context(energy).squeeze(-1)
        
        # Step 3: Softmax to get attention weights (sum to 1 across seq_len)
        # Shape: (batch, seq_len)
        weights = F.softmax(scores, dim=1)
        
        # Step 4: Weighted sum — multiply each timestep by its attention weight
        # bmm = batch matrix multiply: (batch, 1, seq_len) × (batch, seq_len, hidden_dim)
        # Result: (batch, 1, hidden_dim) → squeeze → (batch, hidden_dim)
        context = torch.bmm(weights.unsqueeze(1), rnn_output).squeeze(1)
        return context
