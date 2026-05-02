"""
Multi-Task Model
================
Wraps any of the three encoders (CNN / LSTM / BERT) with three
classification heads — one per prediction task.

Architecture:
  description text
       ↓
  encoder (CNN or LSTM or BERT)  ← shared, learns one representation
       ↓
  256/512/768-dim vector
       ↙        ↓        ↘
  head1       head2      head3
  vuln_type   severity   cwe
  (10 cls)    (4 cls)    (15 cls)

Why multi-task?
  All three tasks are about the same text. A shared encoder forces the model
  to learn a single rich representation that captures everything useful for
  all three predictions at once. This is more efficient than three separate
  models and lets the tasks help each other (e.g. learning "sql injection"
  helps both the type head and the CWE-89 head).

Loss:
  Total loss = w1 * CE(vuln_type) + w2 * CE(severity) + w3 * CE(cwe)
  All weights are 1.0 by default (equal contribution from each task).
  Class weights can be passed to upweight rare classes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from config import Config
from models.lstm_model import BiLSTMEncoder
from models.cnn_model import CNNEncoder
from models.bert_model import BERTEncoder
from models.gru_model import BiGRUEncoder
from models.rcnn_model import RCNNEncoder
from models.textgcn_model import TextGCNEncoder
from models.securebert_model import SecureBERTEncoder


class ClassificationHead(nn.Module):
    """
    A small task-specific classifier placed on top of the shared encoder.

    Architecture: Dropout → Linear → GELU → Linear → logits

    The intermediate hidden layer lets the head learn a task-specific
    transformation of the shared representation before predicting classes.
    GELU is used instead of ReLU because it's smoother and works better
    with BERT-style representations.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.1):
        """
        Args:
            input_dim: Size of encoder output (256 for CNN, 512 for LSTM, 768 for BERT)
            hidden_dim: Size of intermediate layer (same as input_dim typically)
            num_classes: Number of output classes (10 for vuln_type, 4 for severity, 15 for cwe)
            dropout: Dropout probability applied to encoder output
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # First layer: compress/transform encoder output
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # Second layer: project to class logits
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) — encoder output
        Returns:
            logits: (batch, num_classes) — raw scores (softmax applied later)
        """
        x = self.dropout(x)
        x = F.gelu(self.fc1(x))  # GELU activation (smoother than ReLU)
        return self.fc2(x)  # raw logits (no activation)


class MultiTaskModel(nn.Module):
    """Multi-task model: one shared encoder + three classification heads."""

    def __init__(self, config: Config, encoder_type: str = "lstm", vocab_size: int = 50000):
        """
        Args:
            config: Global Config object with all hyperparameters
            encoder_type: Which encoder to use ("lstm", "cnn", "bert", "gru", "rcnn", "textgcn", "securebert")
            vocab_size: Size of vocabulary for CNN/LSTM/GRU/RCNN/TextGCN (ignored for BERT/SecureBERT)
        """
        super().__init__()
        self.encoder_type = encoder_type
        self.config = config
        task = config.task

        # Build the shared encoder based on encoder_type
        if encoder_type == "lstm":
            # BiLSTM: reads the token sequence bidirectionally, uses attention pooling
            self.encoder = BiLSTMEncoder(vocab_size, config.lstm)
            enc_dim      = self.encoder.output_dim   # 512 (256 × 2 directions)
            head_hidden  = enc_dim  # heads use same dim as encoder output
            head_dropout = config.lstm.dropout

        elif encoder_type == "gru":
            # BiGRU: faster than LSTM, similar performance
            self.encoder = BiGRUEncoder(vocab_size, config.lstm)  # reuse LSTM config
            enc_dim      = self.encoder.output_dim   # 512 (256 × 2 directions)
            head_hidden  = enc_dim
            head_dropout = config.lstm.dropout

        elif encoder_type == "cnn":
            # CNN: parallel filters detect n-gram patterns, max-pool to fixed size
            self.encoder = CNNEncoder(vocab_size, config.cnn)
            enc_dim      = self.encoder.output_dim   # 256
            head_hidden  = enc_dim
            head_dropout = config.cnn.dropout

        elif encoder_type == "rcnn":
            # RCNN: BiLSTM + CNN hybrid for contextual + pattern features
            self.encoder = RCNNEncoder(vocab_size, config.lstm, config.cnn)
            enc_dim      = self.encoder.output_dim   # 256
            head_hidden  = enc_dim
            head_dropout = config.cnn.dropout

        elif encoder_type == "textgcn":
            # TextGCN: graph convolutional network over word co-occurrence
            self.encoder = TextGCNEncoder(vocab_size, config.cnn)  # reuse CNN config
            enc_dim      = self.encoder.output_dim   # 256
            head_hidden  = enc_dim
            head_dropout = config.cnn.dropout

        elif encoder_type == "bert":
            # BERT: pretrained transformer, uses [CLS] token as the representation
            self.encoder = BERTEncoder(config.bert)
            enc_dim      = self.encoder.output_dim   # 768
            head_hidden  = config.bert.fc_hidden_dim  # 768
            head_dropout = config.bert.dropout

        elif encoder_type == "securebert":
            # SecureBERT: BERT pretrained on cybersecurity text (CVEs, CTI, etc.)
            self.encoder = SecureBERTEncoder(config.securebert)
            enc_dim      = self.encoder.output_dim   # 768
            head_hidden  = config.securebert.fc_hidden_dim  # 768
            head_dropout = config.securebert.dropout

        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # Three independent heads — each sees the same encoder output
        # Each head has its own parameters and learns task-specific transformations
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
        Forward pass: encode the input, then run all three heads.

        Args:
            input_ids:      (batch, seq_len) — token ids for CNN/LSTM/GRU/RCNN/TextGCN,
                            or WordPiece ids for BERT/SecureBERT
            attention_mask: (batch, seq_len) — required for BERT/SecureBERT only,
                            1 = real token, 0 = padding

        Returns:
            dict with keys 'vuln_type', 'severity', 'cwe'
            each value is (batch, num_classes) raw logits
        """
        if self.encoder_type in ("bert", "securebert"):
            representation = self.encoder(input_ids, attention_mask)
        else:
            representation = self.encoder(input_ids)

        return {
            "vuln_type": self.vuln_type_head(representation),
            "severity":  self.severity_head(representation),
            "cwe":       self.cwe_head(representation),
        }

    def compute_loss(
        self,
        logits: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the combined multi-task loss.

        Each task contributes its own cross-entropy loss, optionally weighted
        by class frequency (rare classes get higher weight so they're not
        ignored during training).

        Total loss = sum over tasks of (task_weight × cross_entropy)

        Args:
            logits:        output of forward() — raw class scores per task
            targets:       ground-truth class ids per task
            class_weights: optional per-task tensors of shape (num_classes,)

        Returns:
            (total_loss tensor, {task_name: scalar loss value for logging})
        """
        task_weights = self.config.task.task_weights
        losses = {}

        # Compute scalar loss per task for logging
        for task_name in ["vuln_type", "severity", "cwe"]:
            weight = None
            if class_weights and task_name in class_weights:
                weight = class_weights[task_name].to(logits[task_name].device)
            loss = F.cross_entropy(logits[task_name], targets[task_name], weight=weight)
            losses[task_name] = loss.item()

        # Compute weighted sum for backprop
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
