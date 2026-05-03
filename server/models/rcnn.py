import torch
import torch.nn as nn
import torch.nn.functional as F

class RCNNEncoder(nn.Module):
    """
    RCNN: Recurrent Convolutional Neural Network
    Combines RNN context with CNN feature extraction
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_filters=128, dropout=0.3):
        super().__init__()
        
        # First pass text through RNN to get contextual representations
        # Then apply CNN on top of those representations
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # BiLSTM for context
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            bidirectional=True,
            batch_first=True
        )
        
        # CNN on top of LSTM outputs
        self.conv = nn.Conv1d(hidden_dim * 2, num_filters, kernel_size=3, padding=1)
        
        self.dropout = nn.Dropout(dropout)
        self.output_dim = num_filters
    
    def forward(self, x):
        # x: [batch_size, seq_length]
        
        embedded = self.embedding(x)
        
        # Get contextual representations from LSTM
        lstm_out, _ = self.lstm(embedded)  # [batch, seq_len, hidden_dim * 2]
        
        # Apply CNN
        lstm_out = lstm_out.permute(0, 2, 1)  # [batch, hidden_dim * 2, seq_len]
        conv_out = F.relu(self.conv(lstm_out))  # [batch, num_filters, seq_len]
        
        # Max pooling
        pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)  # [batch, num_filters]
        
        return self.dropout(pooled)
