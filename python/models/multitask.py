"""
Multi-task learning model wrapper.

Combines a shared encoder (LSTM / CNN / BERT) with three task-specific
classification heads for:
  1. Vulnerability type classification
  2. CVSS severity prediction
  3. CWE category classification

The composite loss is a weighted sum of individual cross-entropy losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from config import Config
from models.lstm_model import BiLSTMEncoder
from models.cnn_model import CNNEncoder
from models.bert_model import BERTEncoder


class ClassificationHead(nn.Module):
    """A lightweight task-specific classifier (dropout + FC + GELU + FC)."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(x)
        x = F.gelu(self.fc1(x))
        return self.fc2(x)


class MultiTaskModel(nn.Module):
    """
    Multi-task model: shared encoder + three classification heads.
    """

    def __init__(self, config: Config, encoder_type: str = "lstm", vocab_size: int = 50000):
        super().__init__()
        self.encoder_type = encoder_type
        self.config = config
        task = config.task

        # Build shared encoder
        if encoder_type == "lstm":
            self.encoder = BiLSTMEncoder(vocab_size, config.lstm)
            enc_dim = self.encoder.output_dim
            head_hidden = enc_dim
            head_dropout = config.lstm.dropout
        elif encoder_type == "cnn":
            self.encoder = CNNEncoder(vocab_size, config.cnn)
            enc_dim = self.encoder.output_dim
            head_hidden = enc_dim
            head_dropout = config.cnn.dropout
        elif encoder_type == "bert":
            self.encoder = BERTEncoder(config.bert)
            enc_dim = self.encoder.output_dim
            head_hidden = config.bert.fc_hidden_dim
            head_dropout = config.bert.dropout
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # Task-specific heads
        self.vuln_type_head = ClassificationHead(
            enc_dim, head_hidden, task.num_vuln_types, head_dropout
        )
        self.severity_head = ClassificationHead(
            enc_dim, head_hidden, task.num_severity, head_dropout
        )
        self.cwe_head = ClassificationHead(
            enc_dim, head_hidden, task.num_cwe, head_dropout
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through encoder + all three heads.

        Returns:
            dict with keys 'vuln_type', 'severity', 'cwe' — each (batch, num_classes) logits.
        """
        if self.encoder_type == "bert":
            representation = self.encoder(input_ids, attention_mask)
        else:
            representation = self.encoder(input_ids)

        return {
            "vuln_type": self.vuln_type_head(representation),
            "severity": self.severity_head(representation),
            "cwe": self.cwe_head(representation),
        }

    def compute_loss(
        self,
        logits: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute weighted multi-task loss.

        Args:
            logits: dict of (batch, num_classes) tensors from forward().
            targets: dict with keys 'vuln_type', 'severity', 'cwe' — each (batch,) LongTensor.
            class_weights: optional per-task class weight tensors.

        Returns:
            (total_loss, {task_name: loss_value})
        """
        task_weights = self.config.task.task_weights
        losses = {}

        for task_name in ["vuln_type", "severity", "cwe"]:
            weight = None
            if class_weights and task_name in class_weights:
                weight = class_weights[task_name].to(logits[task_name].device)
            loss = F.cross_entropy(logits[task_name], targets[task_name], weight=weight)
            losses[task_name] = loss.item()

        total = sum(
            task_weights[name] * F.cross_entropy(
                logits[name],
                targets[name],
                weight=(
                    class_weights[name].to(logits[name].device)
                    if class_weights and name in class_weights
                    else None
                ),
            )
            for name in ["vuln_type", "severity", "cwe"]
        )
        return total, losses
