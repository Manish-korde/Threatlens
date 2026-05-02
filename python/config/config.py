"""
Configuration
=============
Single source of truth for every hyperparameter and path in the project.
Edit this file to change how training, evaluation, or the API behaves.

All values are plain Python dataclasses — no YAML, no env-file parsing needed.
CLI flags in main.py can override training values at runtime.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    """Paths and data-shape settings."""
    # Where the raw NVD JSON files live (nvdcve-2.0-<year>.json)
    raw_data_dir: str = "data/raw"
    # Where preprocessor.pkl is saved after training
    processed_data_dir: str = "data/processed"

    # Vocabulary size for CNN/LSTM embedding table
    max_vocab_size: int = 50000
    # Max token sequence length for CNN/LSTM (longer descriptions are truncated)
    max_seq_length: int = 256
    # Max token sequence length for BERT (128 is enough for CVE descriptions)
    bert_max_seq_length: int = 128

    # Train / val / test split ratios
    test_size: float = 0.15   # 15% held out for final test
    val_size: float = 0.15    # 15% used for validation during training


@dataclass
class LSTMConfig:
    """BiLSTM encoder hyperparameters."""
    embedding_dim: int = 300      # word vector size
    hidden_dim: int = 256         # LSTM hidden units per direction
    num_layers: int = 2           # stacked LSTM layers
    dropout: float = 0.3          # dropout between layers and on output
    bidirectional: bool = True    # read sequence both left→right and right→left
    use_attention: bool = True    # additive attention pooling over hidden states


@dataclass
class CNNConfig:
    """CNN text encoder hyperparameters."""
    embedding_dim: int = 300                                    # word vector size
    num_filters: int = 128                                      # filters per kernel size
    filter_sizes: List[int] = field(default_factory=lambda: [2, 3, 4])  # bigram/trigram/4-gram
    dropout: float = 0.5                                        # applied twice (Kim 2014)
    fc_hidden_dim: int = 256                                    # FC layer output size


@dataclass
class BERTConfig:
    """BERT encoder hyperparameters."""
    model_name: str = "bert-base-uncased"  # HuggingFace model id
    hidden_dim: int = 768                  # BERT hidden size (fixed for base)
    dropout: float = 0.1                   # dropout on [CLS] output
    fc_hidden_dim: int = 768               # head input size (= hidden_dim for BERT)
    freeze_layers: int = 0                 # freeze bottom N BERT layers (0 = train all)
    learning_rate: float = 2e-5            # BERT needs a much smaller LR than LSTM/CNN


@dataclass
class SecureBERTConfig:
    """SecureBERT encoder hyperparameters (security-domain BERT)."""
    model_name: str = "ehsanaghaei/SecureBERT"  # HuggingFace model id for SecureBERT
    hidden_dim: int = 768                       # BERT hidden size (fixed for base)
    dropout: float = 0.1                        # dropout on [CLS] output
    fc_hidden_dim: int = 768                    # head input size
    freeze_layers: int = 0                      # freeze bottom N layers (0 = train all)
    learning_rate: float = 2e-5                 # Same as BERT


@dataclass
class TrainingConfig:
    """Training loop settings."""
    batch_size: int = 32           # CNN/LSTM batch size
    bert_batch_size: int = 16      # BERT batch size (smaller due to memory)
    epochs: int = 30               # max epochs (early stopping usually kicks in earlier)
    learning_rate: float = 1e-3    # CNN/LSTM learning rate
    weight_decay: float = 1e-4     # L2 regularisation
    patience: int = 5              # early stopping: stop if val F1 doesn't improve for N epochs
    gradient_clip: float = 1.0     # clip gradient norm to prevent exploding gradients
    use_class_weights: bool = True  # weight rare classes higher in loss + sampler
    seed: int = 42                 # random seed for reproducibility
    device: str = "auto"           # "auto" = use GPU if available, else CPU
    checkpoint_dir: str = "checkpoints"  # where best_*.pt files are saved
    log_dir: str = "logs"                # where training log files are written


@dataclass
class DynamicLabelConfig:
    """Configuration for dynamic label building."""
    # CWE class selection
    cwe_coverage_threshold: float = 0.95  # Keep top CWEs until this % covered
    min_cwe_samples: int = 50             # Min samples for a CWE to be its own class
    
    # Vulnerability type clustering
    vuln_type_clusters: int = 10          # Number of semantic clusters to create
    
    # Severity handling
    use_dynamic_severity: bool = True     # Learn from data vs use CVSS standard


@dataclass
class TaskConfig:
    """Multi-task output class definitions (for loss weights only)."""

    # Loss weight per task — all equal means each task contributes equally
    task_weights: dict = field(default_factory=lambda: {
        "vuln_type": 1.0,
        "severity":  1.0,
        "cwe":       1.0,
    })



@dataclass
class APIConfig:
    """FastAPI server settings."""
    host: str = "0.0.0.0"   # listen on all interfaces
    port: int = 8000


@dataclass
class Config:
    """Master config — groups all sub-configs in one place."""
    data:          DataConfig          = field(default_factory=DataConfig)
    lstm:          LSTMConfig          = field(default_factory=LSTMConfig)
    cnn:           CNNConfig           = field(default_factory=CNNConfig)
    bert:          BERTConfig          = field(default_factory=BERTConfig)
    securebert:    SecureBERTConfig    = field(default_factory=SecureBERTConfig)
    training:      TrainingConfig      = field(default_factory=TrainingConfig)
    task:          TaskConfig          = field(default_factory=TaskConfig)
    api:           APIConfig           = field(default_factory=APIConfig)
    dynamic_label: DynamicLabelConfig  = field(default_factory=DynamicLabelConfig)
