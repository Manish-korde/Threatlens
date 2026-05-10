import torch
import torch.nn as nn
import torch.nn.functional as F

class RCNNEncoder(nn.Module):
    """
    RCNN: Recurrent Convolutional Neural Network
    Combines RNN context with CNN feature extraction
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_filters=128, dropout=0.3): # constructor
        super().__init__() # Initializes pytorch base model
        
        # First pass text through RNN to get contextual representations
        # Then apply CNN on top of those representations
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0) # converts token IDs into vectors
        
        # BiLSTM for context
        self.lstm = nn.LSTM(
            embed_dim, # Inpue feature size
            hidden_dim, # hidden memory size
            bidirectional=True, # forward + backward
            batch_first=True # input shape starts with batch
        )
        
        # CNN on top of LSTM outputs
        self.conv = nn.Conv1d(
            hidden_dim * 2, # input channels 
            num_filters, # output feature maps
            kernel_size=3, # scans 3 words
            padding=1 # preserves sequence length, without padding -> sequence shrinks
        )
        
        self.dropout = nn.Dropout(dropout)
        self.output_dim = num_filters
    
    def forward(self, x): # forward pass 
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
