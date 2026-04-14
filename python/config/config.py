"""
Configuration settings for the Threat Intelligence NLP system.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    """Data collection and preprocessing configuration."""
    nvd_api_base_url: str = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    nvd_api_key: str = os.getenv("NVD_API_KEY", "")
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    max_vocab_size: int = 50000
    max_seq_length: int = 256
    bert_max_seq_length: int = 512
    test_size: float = 0.15
    val_size: float = 0.15
    min_class_samples: int = 50
    results_per_page: int = 500


@dataclass
class LSTMConfig:
    """BiLSTM model configuration."""
    embedding_dim: int = 300
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    use_attention: bool = True


@dataclass
class CNNConfig:
    """CNN text classifier configuration."""
    embedding_dim: int = 300
    num_filters: int = 128
    filter_sizes: List[int] = field(default_factory=lambda: [2, 3, 4])
    dropout: float = 0.5
    fc_hidden_dim: int = 256


@dataclass
class BERTConfig:
    """BERT model configuration."""
    model_name: str = "bert-base-uncased"
    hidden_dim: int = 768
    dropout: float = 0.1
    fc_hidden_dim: int = 768
    freeze_layers: int = 0
    learning_rate: float = 2e-5


@dataclass
class TrainingConfig:
    """Training pipeline configuration."""
    batch_size: int = 32
    bert_batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5
    gradient_clip: float = 1.0
    use_class_weights: bool = True
    use_smote: bool = True
    seed: int = 42
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"


@dataclass
class TaskConfig:
    """Multi-task learning configuration."""
    vulnerability_type_classes: List[str] = field(default_factory=lambda: [
        "Buffer Overflow", "SQL Injection", "Cross-Site Scripting",
        "Code Execution", "Denial of Service", "Information Disclosure",
        "Privilege Escalation", "Authentication Bypass", "Path Traversal",
        "Other"
    ])
    severity_classes: List[str] = field(default_factory=lambda: [
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    ])
    cwe_top_categories: List[str] = field(default_factory=lambda: [
        "CWE-119", "CWE-79", "CWE-20", "CWE-200", "CWE-264",
        "CWE-89", "CWE-416", "CWE-125", "CWE-787", "CWE-22",
        "CWE-352", "CWE-190", "CWE-476", "CWE-287", "Other"
    ])
    task_weights: dict = field(default_factory=lambda: {
        "vuln_type": 1.0,
        "severity": 1.0,
        "cwe": 1.0
    })

    @property
    def num_vuln_types(self) -> int:
        return len(self.vulnerability_type_classes)

    @property
    def num_severity(self) -> int:
        return len(self.severity_classes)

    @property
    def num_cwe(self) -> int:
        return len(self.cwe_top_categories)


@dataclass
class APIConfig:
    """FastAPI configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    model_path: str = "checkpoints/best_model.pt"
    default_model: str = "bert"


@dataclass
class Config:
    """Master configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    bert: BERTConfig = field(default_factory=BERTConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    api: APIConfig = field(default_factory=APIConfig)
