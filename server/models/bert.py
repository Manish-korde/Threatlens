import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer

class BERTEncoder(nn.Module):
    """
    BERT encoder - pretrained transformer
    Uses bert-base-uncased with 110M parameters
    """
    
    def __init__(self, dropout=0.3):
        super().__init__()
        
        # Load pretrained BERT
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(dropout)
        self.output_dim = 768  # BERT base hidden size
        
        # Freeze early layers for faster training (optional)
        # for param in self.bert.embeddings.parameters():
        #     param.requires_grad = False
    
    def forward(self, input_ids, attention_mask):
        # input_ids: [batch_size, seq_length]
        # attention_mask: [batch_size, seq_length]
        
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Use [CLS] token representation
        pooled = outputs.pooler_output  # [batch, 768]
        
        return self.dropout(pooled)

class BERTTokenizerWrapper:
    """Wrapper for BERT tokenizer to match our interface"""
    
    def __init__(self, max_length=256):
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.max_length = max_length
    
    def encode(self, text):
        """Tokenize text for BERT"""
        encoded = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return encoded['input_ids'].squeeze(0), encoded['attention_mask'].squeeze(0)
