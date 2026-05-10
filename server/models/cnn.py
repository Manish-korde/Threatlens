import torch
import torch.nn as nn # contains neural network layers
import torch.nn.functional as F # contains activation functions

class CNNEncoder(nn.Module): # Creates custome neural network
    """
    CNN for text classification
    Uses multiple filter sizes to capture n-gram patterns
    """
    
    def __init__(self, vocab_size, embed_dim=128, num_filters=128, filter_sizes=[2, 3, 4], dropout=0.3):
        super().__init__() # Initializes base pytorch model
        
        # vocab_size: total unique words
        # embed_dim: word vector size
        # num_filters: number of filters per filter size
        # filter_sizes: kernel sizes (e.g., 2-gram, 3-gram, 4-gram)
        # dropout: regularization rate
        
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Create convolution layers for each filter size
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        # embed_dim: input channels
        # num_filters: output channels
        # kernel_size = window_size
        
        self.dropout = nn.Dropout(dropout) # Randomly disables neuron during training which prevents overfitting 
        self.output_dim = num_filters * len(filter_sizes) # combines output from all filters i.e. 3x in our case
    

    def forward(self, x): # forward pass 
        # x: [batch_size, seq_length]
        
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        embedded = embedded.permute(0, 2, 1)  # [batch, embed_dim, seq_len]
        # Conv1D expects [batch, channels, sequence] but embedding is [batch, seq_len, embed_dim] so replce them
        
        # Apply each convolution + ReLU + max pooling
        conv_outputs = [] # stores output from each filter size 

        # Runs kernel 1,2,3
        for conv in self.convs:
            # Relu adds non-linearity, negative -> 0, positive -> keep (unchanged)
            conv_out = F.relu(conv(embedded))  # [batch, num_filters, seq_len - kernel + 1]
            pooled = F.max_pool1d(conv_out, conv_out.size(2))  # [batch, num_filters, 1] # Keeps strongest feature
            conv_outputs.append(pooled.squeeze(2)) # appends the output by reducing the dimension (squeeze) of size 1
        
        # Concatenate all filter outputs
        concatenated = torch.cat(conv_outputs, dim=1)  # [batch, num_filters * len(filter_sizes)], combines all filters output 
        
        # Returns final sentence representation
        return self.dropout(concatenated)
