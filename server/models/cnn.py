import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNEncoder(nn.Module):
    """
    CNN for text classification
    Uses multiple filter sizes to capture n-gram patterns
    """
    
    def __init__(self, vocab_size, embed_dim=128, num_filters=128, filter_sizes=[2, 3, 4], dropout=0.3):
        super().__init__()
        
        # vocab_size: total number of unique tokens
        # embed_dim: size of word embeddings
        # num_filters: number of filters per filter size
        # filter_sizes: kernel sizes (e.g., 2-gram, 3-gram, 4-gram)
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Create convolution layers for each filter size
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.output_dim = num_filters * len(filter_sizes)
    
    def forward(self, x):
        # x: [batch_size, seq_length]
        
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        embedded = embedded.permute(0, 2, 1)  # [batch, embed_dim, seq_len]
        
        # Apply each convolution + ReLU + max pooling
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))  # [batch, num_filters, seq_len - kernel + 1]
            pooled = F.max_pool1d(conv_out, conv_out.size(2))  # [batch, num_filters, 1]
            conv_outputs.append(pooled.squeeze(2))
        
        # Concatenate all filter outputs
        concatenated = torch.cat(conv_outputs, dim=1)  # [batch, num_filters * len(filter_sizes)]
        
        return self.dropout(concatenated)
