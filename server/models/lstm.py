import torch
import torch.nn as nn

class LSTMEncoder(nn.Module): # Neural network creation 
    """
    BiLSTM with attention mechanism, BiLSTM (reads sequence forward+backward), Attention(Focuses on important words)
    Processes text sequentially in both directions
    """
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super().__init__()
        
        # vocab_size: total unique tokens
        # embed_dim: size of each word vector
        # hidden_dim: LSTM hidden state size
        # num_layers: stacked LSTM layers
        # dropout: Regularization to prevent overfitting
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0) # converts token IDs into dense vectors
        
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention weights
        self.attention = nn.Linear(hidden_dim * 2, 1) # Assigns importance to each time step (word)
        
        self.dropout = nn.Dropout(dropout) # Randomly disables neurons during training, prevents overfitting
        self.output_dim = hidden_dim * 2  # bidirectional doubles the size
    
    def forward(self, x): # Defines how data flows through the model
        # x: [batch_size, seq_length]
        
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        
        # LSTM output
        lstm_out, _ = self.lstm(embedded)  # [batch, seq_len, hidden_dim * 2]
        
        # Attention mechanism
        # Calculates attention scores, softmax normalizes them, and applies to LSTM outputs
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)  # [batch, seq_len, 1] Higher value -> more important word
        attended = torch.sum(attention_weights * lstm_out, dim=1)  # [batch, hidden_dim * 2] weighted sum -> sum across sequence
        
        return self.dropout(attended) # by applying regularization returns final encoded vector
