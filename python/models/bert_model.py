"""
BERT-based encoder for vulnerability classification.

Architecture (from the report, Section 7.3.3):
  - bert-base-uncased (12 layers, 768 hidden, 110M params)
  - [CLS] token representation as shared encoding
  - Discriminative fine-tuning with layer-wise learning rate decay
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
        super().__init__()
        self.cfg = cfg
        self.bert = BertModel.from_pretrained(cfg.model_name)
        self.dropout = nn.Dropout(cfg.dropout)
        self.output_dim = self.bert.config.hidden_size  # 768

        # Optionally freeze bottom N layers
        if cfg.freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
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
            input_ids:      (batch, seq_len)
            attention_mask:  (batch, seq_len)
        Returns:
            representation: (batch, 768)
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        return self.dropout(cls_output)

    def get_layer_groups(self):
        """
        Return parameter groups for discriminative fine-tuning.

        Lower BERT layers get smaller learning rates; the top layers and
        task heads get the full learning rate.
        """
        groups = []
        # Embeddings
        groups.append({
            "params": list(self.bert.embeddings.parameters()),
            "lr_scale": 0.1,
        })
        # Encoder layers (progressive scaling)
        num_layers = len(self.bert.encoder.layer)
        for i, layer in enumerate(self.bert.encoder.layer):
            scale = 0.1 + 0.9 * (i / max(num_layers - 1, 1))
            groups.append({
                "params": list(layer.parameters()),
                "lr_scale": scale,
            })
        # Pooler (if present)
        if self.bert.pooler is not None:
            groups.append({
                "params": list(self.bert.pooler.parameters()),
                "lr_scale": 1.0,
            })
        return groups
