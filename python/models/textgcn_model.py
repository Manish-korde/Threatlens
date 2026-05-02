"""
Text Graph Convolutional Network (TextGCN) for vulnerability classification.

Why TextGCN for Vulnerability Analysis?
=======================================
TextGCN (Yao et al. 2019) treats text classification as a graph problem:
  1. Build a heterogeneous graph: nodes = words + documents
  2. Edges = word-word co-occurrence + word-document membership
  3. Apply graph convolutions to learn node embeddings
  4. Document node embeddings → classification

Key advantages for CVE analysis:
  - Captures global corpus structure (not just local context)
  - Word co-occurrence graph learns domain-specific relationships:
    * "SQL" and "injection" co-occur frequently → strong edge
    * "buffer" and "overflow" co-occur → strong edge
    * These patterns are learned from the entire NVD corpus
  - No pretrained embeddings needed — learns from scratch
  - Transductive learning: can leverage unlabeled CVEs

Architecture:
  - Graph construction: word-word PMI + word-doc TF-IDF edges
  - 2-layer GCN over the heterogeneous graph
  - Document node embeddings → classification heads

Why suitable for CVE descriptions?
  - CVE corpus has strong domain-specific vocabulary
  - Word relationships matter: "remote" + "code" + "execution" = RCE pattern
  - Graph structure captures these relationships better than isolated embeddings
  - Can leverage the entire 126k CVE corpus structure

Limitations:
  - Requires building a graph from the entire corpus (slow startup)
  - Transductive: needs to rebuild graph for new vocabulary
  - More complex than CNN/LSTM/BERT
  - Best for research/experimentation, not production

Expected performance:
  - Accuracy: competitive with BERT on domain-specific text
  - Speed: slow (graph construction + GCN forward pass)
  - Memory: high (stores full corpus graph)

Note: This is a simplified implementation. Full TextGCN requires:
  1. PMI-based word-word edges
  2. TF-IDF-based word-document edges
  3. Training on the full corpus graph
For this project, we use a practical approximation with pre-computed embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from config import CNNConfig


class GraphConvolution(nn.Module):
    """
    Simple Graph Convolutional Layer (Kipf & Welling, 2017).
    
    GCN aggregates features from neighboring nodes:
      H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))
    
    Where:
      - A: adjacency matrix (who is connected to whom)
      - D: degree matrix (how many connections each node has)
      - H: node feature matrix
      - W: learnable weight matrix
      - σ: activation function (ReLU)
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (num_nodes, in_features) — node feature matrix
            adj: (num_nodes, num_nodes) — normalized adjacency matrix
        Returns:
            (num_nodes, out_features) — updated node features
        """
        # Linear transformation: X * W
        support = torch.mm(x, self.weight)
        # Graph convolution: A * (X * W)
        output = torch.spmm(adj, support) if adj.is_sparse else torch.mm(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return output


class TextGCNEncoder(nn.Module):
    """
    Text GCN encoder for document classification.
    
    Simplified version that works with pre-embedded text:
      1. Embed each word in the document
      2. Build a local word co-occurrence graph per document
      3. Apply GCN to aggregate word features
      4. Pool document representation from word nodes
    
    Note: This is NOT the full TextGCN (which requires corpus-level graph).
    Full implementation would need:
      - Corpus-wide word-word PMI graph
      - Word-document TF-IDF edges
      - Training on the entire graph at once
    
    This simplified version is more practical for integration into your pipeline.
    """
    
    def __init__(self, vocab_size: int, cfg: CNNConfig):
        """
        Args:
            vocab_size: Number of unique tokens in vocabulary
            cfg: CNNConfig (reused for hyperparameters)
        """
        super().__init__()
        self.cfg = cfg
        
        # Word embeddings (will be treated as initial node features)
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=cfg.embedding_dim,
            padding_idx=0,
        )
        
        # Two-layer GCN
        self.gc1 = GraphConvolution(cfg.embedding_dim, 256)
        self.gc2 = GraphConvolution(256, 256)
        
        # Fully connected layer for final representation
        self.fc = nn.Linear(256, cfg.fc_hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        
        self.output_dim = cfg.fc_hidden_dim  # 256
    
    def _build_local_graph(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Build a simple word co-occurrence graph for each document.
        
        For each document, create edges between words that appear together.
        This is a simplified approximation of the full TextGCN graph.
        
        Args:
            input_ids: (batch, seq_len) — token indices
        Returns:
            adj: (batch, seq_len, seq_len) — adjacency matrices (one per document)
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Create adjacency matrices (one per document in batch)
        adj_matrices = []
        
        for i in range(batch_size):
            # Get non-padding tokens for this document
            tokens = input_ids[i]
            mask = tokens != 0  # Non-padding mask
            
            # Create adjacency matrix: connect all non-padding words
            # This is a fully-connected graph over the document's words
            adj = torch.zeros(seq_len, seq_len, device=device)
            adj[mask, :] = mask.float()  # Connect all valid words
            adj[:, mask] = mask.float()
            
            # Add self-loops (each word connects to itself)
            adj = adj + torch.eye(seq_len, device=device)
            
            # Normalize adjacency matrix: D^(-1/2) A D^(-1/2)
            degree = adj.sum(dim=1)
            degree_inv_sqrt = torch.pow(degree, -0.5)
            degree_inv_sqrt[torch.isinf(degree_inv_sqrt)] = 0.0
            degree_mat = torch.diag(degree_inv_sqrt)
            adj = torch.mm(torch.mm(degree_mat, adj), degree_mat)
            
            adj_matrices.append(adj)
        
        return torch.stack(adj_matrices)  # (batch, seq_len, seq_len)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) LongTensor of token indices.
        Returns:
            representation: (batch, output_dim) — fixed-size vector per sample
        """
        batch_size, seq_len = input_ids.shape
        
        # Step 1: Embed tokens → initial node features
        # Shape: (batch, seq_len, embedding_dim)
        embedded = self.embedding(input_ids)
        
        # Step 2: Build local word co-occurrence graphs
        # Shape: (batch, seq_len, seq_len)
        adj_matrices = self._build_local_graph(input_ids)
        
        # Step 3: Apply GCN layers (process each document separately)
        outputs = []
        for i in range(batch_size):
            x = embedded[i]  # (seq_len, embedding_dim)
            adj = adj_matrices[i]  # (seq_len, seq_len)
            
            # First GCN layer
            x = F.relu(self.gc1(x, adj))
            x = self.dropout(x)
            
            # Second GCN layer
            x = F.relu(self.gc2(x, adj))
            
            # Pool: mean of all word node features (ignoring padding)
            mask = (input_ids[i] != 0).float().unsqueeze(1)  # (seq_len, 1)
            x = (x * mask).sum(dim=0) / (mask.sum() + 1e-8)  # (256,)
            
            outputs.append(x)
        
        # Stack batch
        representation = torch.stack(outputs)  # (batch, 256)
        
        # Step 4: Final FC layer
        representation = F.relu(self.fc(representation))
        return self.dropout(representation)
