import torch
import torch.nn as nn
import torch.nn.functional as F

class TextGCNEncoder(nn.Module):
    """
    Simplified TextGCN for document classification
    Builds a graph of word co-occurrences and applies GCN
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, dropout=0.3):
        super().__init__()
        
        # In full TextGCN, nodes are words + documents
        # Here we simplify: embed words, aggregate with graph convolution
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Two GCN layers
        self.gc1 = nn.Linear(embed_dim, hidden_dim)
        self.gc2 = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_dim
    
    def forward(self, x):
        # x: [batch_size, seq_length]
        
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        
        # Simple aggregation (mean pooling as graph operation)
        # In full TextGCN, this would use actual adjacency matrix
        pooled = embedded.mean(dim=1)  # [batch, embed_dim]
        
        # GCN layers
        h1 = F.relu(self.gc1(pooled))
        h1 = self.dropout(h1)
        
        h2 = F.relu(self.gc2(h1))
        h2 = self.dropout(h2)
        
        return h2
