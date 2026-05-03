import torch
import torch.nn as nn

class MultiTaskModel(nn.Module):
    """
    Multi-task wrapper: one encoder, three prediction heads
    
    Encoder → Shared Representation → [Type Head, Severity Head, CWE Head]
    """
    
    def __init__(self, encoder, num_types, num_severities, num_cwes, dropout=0.3):
        super().__init__()
        
        # encoder: any of CNN, LSTM, GRU, RCNN, BERT, SecureBERT, TextGCN
        # num_types: number of vulnerability type classes
        # num_severities: number of severity levels (usually 4)
        # num_cwes: number of CWE categories
        
        self.encoder = encoder
        hidden_dim = encoder.output_dim
        
        # Three separate classification heads
        self.type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_types)
        )
        
        self.severity_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_severities)
        )
        
        self.cwe_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_cwes)
        )
    
    def forward(self, *args, **kwargs):
        # Get shared representation from encoder
        encoded = self.encoder(*args, **kwargs)
        
        # Pass through each head
        type_logits = self.type_head(encoded)
        severity_logits = self.severity_head(encoded)
        cwe_logits = self.cwe_head(encoded)
        
        return type_logits, severity_logits, cwe_logits
    
    def predict(self, *args, **kwargs):
        """Get predictions with probabilities"""
        self.eval()
        with torch.no_grad():
            type_logits, severity_logits, cwe_logits = self.forward(*args, **kwargs)
            
            type_probs = torch.softmax(type_logits, dim=1)
            severity_probs = torch.softmax(severity_logits, dim=1)
            cwe_probs = torch.softmax(cwe_logits, dim=1)
            
            type_pred = torch.argmax(type_probs, dim=1)
            severity_pred = torch.argmax(severity_probs, dim=1)
            cwe_pred = torch.argmax(cwe_probs, dim=1)
            
            return {
                'type': type_pred,
                'severity': severity_pred,
                'cwe': cwe_pred,
                'type_probs': type_probs,
                'severity_probs': severity_probs,
                'cwe_probs': cwe_probs
            }
