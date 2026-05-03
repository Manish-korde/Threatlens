import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class SecureBERTEncoder(nn.Module):
    """
    SecureBERT - BERT pretrained on security texts
    Better for vulnerability descriptions than vanilla BERT
    """
    
    def __init__(self, dropout=0.3):
        super().__init__()
        
        # SecureBERT is trained on security-related corpus
        # Model: ehsanaghaei/SecureBERT
        self.bert = AutoModel.from_pretrained('ehsanaghaei/SecureBERT')
        self.dropout = nn.Dropout(dropout)
        self.output_dim = 768
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        return self.dropout(pooled)

class SecureBERTTokenizerWrapper:
    """Tokenizer for SecureBERT"""
    
    def __init__(self, max_length=256):
        self.tokenizer = AutoTokenizer.from_pretrained('ehsanaghaei/SecureBERT')
        self.max_length = max_length
    
    def encode(self, text):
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
