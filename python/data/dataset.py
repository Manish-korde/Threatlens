"""
PyTorch Dataset and DataLoader utilities for vulnerability data.

Supports both token-index input (LSTM/CNN) and BERT tokenizer input.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from config import Config
from data.preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)


class VulnerabilityDataset(Dataset):
    """
    PyTorch Dataset for vulnerability classification.

    Each sample returns:
        - input_ids  : token indices (LongTensor)
        - vuln_type  : vulnerability type label
        - severity   : severity label
        - cwe        : CWE category label
    """

    def __init__(
        self,
        texts: List[str],
        vuln_type_labels: List[int],
        severity_labels: List[int],
        cwe_labels: List[int],
        preprocessor: TextPreprocessor,
        max_len: Optional[int] = None,
    ):
        self.texts = texts
        self.vuln_type_labels = vuln_type_labels
        self.severity_labels = severity_labels
        self.cwe_labels = cwe_labels
        self.preprocessor = preprocessor
        self.max_len = max_len or preprocessor.data_cfg.max_seq_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = self.preprocessor.encode_text(self.texts[idx], self.max_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "vuln_type": torch.tensor(self.vuln_type_labels[idx], dtype=torch.long),
            "severity": torch.tensor(self.severity_labels[idx], dtype=torch.long),
            "cwe": torch.tensor(self.cwe_labels[idx], dtype=torch.long),
        }


class BERTVulnerabilityDataset(Dataset):
    """
    Dataset that produces BERT-tokenised inputs (input_ids, attention_mask).
    """

    def __init__(
        self,
        texts: List[str],
        vuln_type_labels: List[int],
        severity_labels: List[int],
        cwe_labels: List[int],
        tokenizer,
        max_len: int = 512,
    ):
        self.texts = texts
        self.vuln_type_labels = vuln_type_labels
        self.severity_labels = severity_labels
        self.cwe_labels = cwe_labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "vuln_type": torch.tensor(self.vuln_type_labels[idx], dtype=torch.long),
            "severity": torch.tensor(self.severity_labels[idx], dtype=torch.long),
            "cwe": torch.tensor(self.cwe_labels[idx], dtype=torch.long),
        }


def create_data_loaders(
    df: pd.DataFrame,
    preprocessor: TextPreprocessor,
    config: Config,
    model_type: str = "lstm",
    tokenizer=None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Split processed DataFrame into train/val/test DataLoaders.

    Args:
        df: Processed DataFrame with cleaned_text and label columns.
        preprocessor: Fitted TextPreprocessor.
        config: Global Config.
        model_type: One of 'lstm', 'cnn', 'bert'.
        tokenizer: HuggingFace tokenizer (required if model_type='bert').

    Returns:
        (train_loader, val_loader, test_loader)
    """
    texts = df["cleaned_text"].tolist()
    vuln_labels = df["vuln_type_id"].values
    sev_labels = df["severity_id"].values
    cwe_labels = df["cwe_id"].values

    # Stratified split on vuln_type (primary task)
    idx_all = np.arange(len(texts))
    idx_trainval, idx_test = train_test_split(
        idx_all,
        test_size=config.data.test_size,
        stratify=vuln_labels,
        random_state=config.training.seed,
    )
    relative_val = config.data.val_size / (1 - config.data.test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=relative_val,
        stratify=vuln_labels[idx_trainval],
        random_state=config.training.seed,
    )

    def _subset(indices):
        return (
            [texts[i] for i in indices],
            vuln_labels[indices].tolist(),
            sev_labels[indices].tolist(),
            cwe_labels[indices].tolist(),
        )

    train_data = _subset(idx_train)
    val_data = _subset(idx_val)
    test_data = _subset(idx_test)

    # Build datasets
    batch_size = (
        config.training.bert_batch_size
        if model_type == "bert"
        else config.training.batch_size
    )

    if model_type == "bert":
        assert tokenizer is not None, "Tokenizer required for BERT datasets"
        max_len = config.data.bert_max_seq_length
        train_ds = BERTVulnerabilityDataset(*train_data, tokenizer, max_len)
        val_ds = BERTVulnerabilityDataset(*val_data, tokenizer, max_len)
        test_ds = BERTVulnerabilityDataset(*test_data, tokenizer, max_len)
    else:
        train_ds = VulnerabilityDataset(*train_data, preprocessor)
        val_ds = VulnerabilityDataset(*val_data, preprocessor)
        test_ds = VulnerabilityDataset(*test_data, preprocessor)

    # Weighted sampler for class-imbalanced training
    if config.training.use_class_weights:
        train_vuln_labels = np.array(train_data[1])
        class_counts = np.bincount(
            train_vuln_labels, minlength=config.task.num_vuln_types
        ).astype(float)
        class_counts = np.maximum(class_counts, 1.0)
        sample_weights = 1.0 / class_counts[train_vuln_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(sample_weights), replacement=True
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=0
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0
        )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(
        f"DataLoaders created — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}"
    )
    return train_loader, val_loader, test_loader
