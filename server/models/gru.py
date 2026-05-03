import torch
import torch.nn as nn

class GRUEncoder(nn.Module):
    """
    BiGRU encoder - lighter alternative to LSTM
    Faster training with similar performance
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        
        # GRU has fewer parameters than LSTM (no separate cell state)
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.output_dim = hidden_dim * 2
    
    def forward(self, x):
        # x: [batch_size, seq_length]
        
        embedded = self.embedding(x)
        gru_out, _ = self.gru(embedded)
        
        # Attention pooling
        attention_weights = torch.softmax(self.attention(gru_out), dim=1)
        attended = torch.sum(attention_weights * gru_out, dim=1)
        
        return self.dropout(attended)
