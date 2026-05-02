"""
SecureBERT encoder for vulnerability classification.

Why SecureBERT for Vulnerability Analysis?
==========================================
SecureBERT is a BERT model pretrained specifically on cybersecurity text:
  - Pretrained on: CVE descriptions, security advisories, threat reports, CTI documents
  - Vocabulary: Tuned to security domain (knows "RCE", "SQLi", "XSS", etc.)
  - Better than vanilla BERT for security tasks

Key advantages over regular BERT:
  1. Domain-specific vocabulary: Understands security jargon
  2. Pretrained on CVE-like text: Already seen similar descriptions
  3. Better embeddings for security terms: "exploit", "vulnerability", "payload"
  4. No need for extensive fine-tuning: Already knows the domain

Architecture:
  - Same as BERT-base (12 layers, 768 hidden, 110M params)
  - Different pretraining corpus (cybersecurity text)
  - Different tokenizer vocabulary (security-focused)

Why suitable for CVE descriptions?
  - CVE text is exactly what it was pretrained on
  - Understands security-specific language patterns
  - Knows relationships between vulnerability types and CWEs
  - Expected to outperform vanilla BERT by 2-5% on security tasks

Available SecureBERT models:
  1. ehsanaghaei/SecureBERT - Most popular, trained on CVEs + CTI
  2. jackaduma/SecBERT - Alternative, similar performance

Expected performance:
  - Accuracy: ⭐⭐⭐⭐⭐ (Best, better than vanilla BERT)
  - Speed: ⚡ (Same as BERT - slow on CPU, fast on GPU)
  - Training time: Same as BERT (45 min - 1.5 hr/epoch on CPU)

Use case:
  - When you want the absolute best accuracy
  - When you have GPU available
  - For production deployment (best model)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import BERTConfig


class SecureBERTEncoder(nn.Module):
    """
    SecureBERT encoder wrapper for multi-task vulnerability classification.
    
    Uses HuggingFace's AutoModel to load SecureBERT checkpoint.
    The architecture is identical to BERT, but with security-domain pretraining.
    """

    def __init__(self, cfg: BERTConfig):
        """
        Args:
            cfg: BERTConfig with model_name set to a SecureBERT checkpoint
                 (e.g., "ehsanaghaei/SecureBERT")
        """
        super().__init__()
        self.cfg = cfg
        
        # Load pretrained SecureBERT model
        # AutoModel automatically detects the model type from the checkpoint
        self.bert = AutoModel.from_pretrained(cfg.model_name)
        
        # Optionally freeze bottom layers (transfer learning strategy)
        # Freezing early layers preserves pretrained knowledge
        # Only fine-tune top layers for task-specific features
        if cfg.freeze_layers > 0:
            # BERT has 12 layers (0-11), freeze bottom N layers
            for layer in self.bert.encoder.layer[:cfg.freeze_layers]:
                for param in layer.parameters():
                    param.requires_grad = False
        
        # Dropout for regularization
        self.dropout = nn.Dropout(cfg.dropout)
        
        # Fully connected layer to project BERT output to task space
        # Input: 768-dim [CLS] token representation
        # Output: fc_hidden_dim (typically also 768)
        self.fc = nn.Linear(cfg.hidden_dim, cfg.fc_hidden_dim)
        
        # Output dimension that classification heads will receive
        self.output_dim = cfg.fc_hidden_dim  # 768

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass through SecureBERT.
        
        Args:
            input_ids: (batch, seq_len) — WordPiece token IDs from SecureBERT tokenizer
            attention_mask: (batch, seq_len) — 1 for real tokens, 0 for padding
        
        Returns:
            representation: (batch, output_dim) — fixed-size vector per sample
        """
        # Step 1: Pass through SecureBERT
        # outputs.last_hidden_state: (batch, seq_len, 768)
        # outputs.pooler_output: (batch, 768) — [CLS] token representation
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        # Step 2: Extract [CLS] token representation
        # [CLS] is always the first token (index 0)
        # It's trained to represent the entire sequence
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, 768)
        
        # Step 3: Apply dropout for regularization
        cls_output = self.dropout(cls_output)
        
        # Step 4: Project through FC layer with GELU activation
        # GELU is smoother than ReLU, works better with BERT-style models
        representation = F.gelu(self.fc(cls_output))
        
        # Step 5: Apply dropout again before classification heads
        return self.dropout(representation)


# Convenience function to get the correct tokenizer
def get_securebert_tokenizer(model_name: str = "ehsanaghaei/SecureBERT"):
    """
    Load the SecureBERT tokenizer.
    
    Args:
        model_name: HuggingFace model identifier
    
    Returns:
        AutoTokenizer instance for SecureBERT
    
    Usage:
        tokenizer = get_securebert_tokenizer()
        encoding = tokenizer(
            "SQL injection vulnerability",
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
    """
    return AutoTokenizer.from_pretrained(model_name)
