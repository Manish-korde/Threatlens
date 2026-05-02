"""
BERT-based encoder for vulnerability classification.

Architecture (from the report, Section 7.3.3):
  - bert-base-uncased (12 layers, 768 hidden, 110M params)
  - [CLS] token representation as shared encoding
  - Discriminative fine-tuning with layer-wise learning rate decay

How it works:
  1. Input text → BERT tokenizer → WordPiece token IDs + attention mask
  2. BERT processes the sequence through 12 transformer layers
  3. Extract the [CLS] token's final hidden state (first token, position 0)
     - [CLS] is a special token BERT uses to aggregate sequence-level info
  4. Dropout → (batch, 768) representation ready for classification heads

Discriminative fine-tuning:
  Lower BERT layers (closer to input) learn general language features,
  so they get smaller learning rates. Top layers (closer to output) learn
  task-specific features, so they get the full learning rate.
  Example: layer 0 gets 0.1× LR, layer 11 gets 1.0× LR.
"""

import torch
import torch.nn as nn
from transformers import BertModel

from config import BERTConfig


class BERTEncoder(nn.Module):
    """
    BERT shared encoder that outputs the [CLS] token representation.
    """

    def __init__(self, cfg: BERTConfig):
        """
        Args:
            cfg: BERTConfig with model_name, dropout, freeze_layers, etc.
        """
        super().__init__()
        self.cfg = cfg
        
        # Load pretrained BERT from HuggingFace
        # "bert-base-uncased" = 12 layers, 768 hidden, 110M parameters
        self.bert = BertModel.from_pretrained(cfg.model_name)
        self.dropout = nn.Dropout(cfg.dropout)  # applied to [CLS] output
        
        # Output dimension that classification heads will receive
        self.output_dim = self.bert.config.hidden_size  # 768 for bert-base

        # Optionally freeze bottom N layers to speed up training
        # Frozen layers don't update during backprop
        if cfg.freeze_layers > 0:
            # Freeze embedding layer (word + position + token type embeddings)
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            
            # Freeze first N transformer layers
            for i in range(cfg.freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len) — WordPiece token IDs from BERT tokenizer
                       Example: [[101, 2023, 2003, 102, 0], [101, 7592, 102, 0, 0]]
                       101 = [CLS], 102 = [SEP], 0 = [PAD]
            attention_mask: (batch, seq_len) — 1 for real tokens, 0 for padding
                            Example: [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]
                            Tells BERT which positions to attend to
        Returns:
            representation: (batch, 768) — [CLS] token's final hidden state
        """
        # Run BERT forward pass through all 12 transformer layers
        # outputs.last_hidden_state shape: (batch, seq_len, 768)
        # Each position gets a 768-dim vector; position 0 is [CLS]
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Extract [CLS] token (first token, index 0)
        # BERT is trained so [CLS] aggregates information from the entire sequence
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, 768)
        
        # Apply dropout before passing to classification heads
        return self.dropout(cls_output)

    def get_layer_groups(self):
        """
        Return parameter groups for discriminative fine-tuning.

        Lower BERT layers get smaller learning rates; the top layers and
        task heads get the full learning rate.
        
        This is called by the Trainer to set up the optimizer with different
        learning rates for different parts of the model.
        
        Returns:
            List of dicts, each with:
              - "params": list of parameters in this group
              - "lr_scale": multiplier for the base learning rate
        """
        groups = []
        
        # Group 1: Embedding layer (word + position + token type)
        # Gets 0.1× base LR because embeddings are already well-pretrained
        groups.append({
            "params": list(self.bert.embeddings.parameters()),
            "lr_scale": 0.1,
        })
        
        # Groups 2-13: Each transformer layer gets progressively higher LR
        # Layer 0 (closest to input) gets 0.1× LR
        # Layer 11 (closest to output) gets 1.0× LR
        # Linear interpolation in between
        num_layers = len(self.bert.encoder.layer)  # 12 for bert-base
        for i, layer in enumerate(self.bert.encoder.layer):
            # scale ranges from 0.1 (layer 0) to 1.0 (layer 11)
            scale = 0.1 + 0.9 * (i / max(num_layers - 1, 1))
            groups.append({
                "params": list(layer.parameters()),
                "lr_scale": scale,
            })
        
        # Group 14: Pooler layer (if present)
        # Gets full 1.0× LR since it's task-specific
        if self.bert.pooler is not None:
            groups.append({
                "params": list(self.bert.pooler.parameters()),
                "lr_scale": 1.0,
            })
        
        return groups
