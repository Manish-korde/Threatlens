"""
PyTorch Datasets and DataLoaders
=================================
Wraps the processed DataFrame into PyTorch Dataset objects and splits them
into train / val / test DataLoaders.

Two dataset classes:
  VulnerabilityDataset      — for CNN and LSTM (uses our own token-id encoding)
  BERTVulnerabilityDataset  — for BERT (uses HuggingFace tokenizer)

Each sample returns three labels:
  vuln_type  — vulnerability type class id  (10 classes)
  severity   — CVSS severity class id       (4 classes)
  cwe        — CWE category class id        (15 classes)

Split: stratified 70 / 15 / 15 on vuln_type so every class appears in all splits.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split

from config import Config
# Try to import unified preprocessor first, fall back to legacy
try:
    from data.unified_preprocessor import UnifiedDynamicPreprocessor as PreprocessorClass
except ImportError:
    from data.preprocessor import TextPreprocessor as PreprocessorClass

logger = logging.getLogger(__name__)


class VulnerabilityDataset(Dataset):
    """
    Dataset for CNN and LSTM models.

    At __getitem__ time it calls preprocessor.encode_text() which:
      1. Cleans the raw description
      2. Tokenises it into words
      3. Maps each word to its integer id from the vocabulary
      4. Pads / truncates to max_seq_length (256 by default)

    Returns a dict with input_ids (LongTensor) and three label tensors.
    """

    def __init__(
        self,
        texts: List[str],
        vuln_type_labels: List[int],
        severity_labels: List[int],
        cwe_labels: List[int],
        preprocessor,  # Can be TextPreprocessor or UnifiedDynamicPreprocessor
        max_len: Optional[int] = None,
    ):
        self.texts = texts
        self.vuln_type_labels = vuln_type_labels
        self.severity_labels = severity_labels
        self.cwe_labels = cwe_labels
        self.preprocessor = preprocessor
        self.max_len = max_len or getattr(preprocessor, 'data_cfg', None)
        if self.max_len and hasattr(self.max_len, 'max_seq_length'):
            self.max_len = self.max_len.max_seq_length
        else:
            self.max_len = 256  # Default fallback

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # encode_text returns a list of ints of length max_len
        input_ids = self.preprocessor.encode_text(self.texts[idx], self.max_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "vuln_type": torch.tensor(self.vuln_type_labels[idx], dtype=torch.long),
            "severity":  torch.tensor(self.severity_labels[idx],  dtype=torch.long),
            "cwe":       torch.tensor(self.cwe_labels[idx],       dtype=torch.long),
        }


class BERTVulnerabilityDataset(Dataset):
    """
    Dataset for BERT.

    Uses the HuggingFace tokenizer instead of our custom vocab.
    The tokenizer returns:
      input_ids      — WordPiece token ids (padded/truncated to bert_max_seq_length=128)
      attention_mask — 1 for real tokens, 0 for padding positions

    BERT needs the attention_mask so it doesn't attend to padding tokens.
    CNN/LSTM don't need it because padding_idx=0 in the embedding layer handles it.
    """

    def __init__(
        self,
        texts: List[str],
        vuln_type_labels: List[int],
        severity_labels: List[int],
        cwe_labels: List[int],
        tokenizer,
        max_len: int = 128,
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
            padding="max_length",   # pad shorter sequences to max_len
            truncation=True,        # cut longer sequences at max_len
            return_tensors="pt",    # return PyTorch tensors
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),       # (max_len,)
            "attention_mask": encoding["attention_mask"].squeeze(0),  # (max_len,)
            "vuln_type": torch.tensor(self.vuln_type_labels[idx], dtype=torch.long),
            "severity":  torch.tensor(self.severity_labels[idx],  dtype=torch.long),
            "cwe":       torch.tensor(self.cwe_labels[idx],       dtype=torch.long),
        }


def create_data_loaders(
    df: pd.DataFrame,
    preprocessor,  # Can be TextPreprocessor or UnifiedDynamicPreprocessor
    config: Config,
    model_type: str = "lstm",
    tokenizer=None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Split the processed DataFrame into train / val / test DataLoaders.

    Split strategy:
      - Stratified on vuln_type so rare classes appear in all three splits
      - 70% train / 15% val / 15% test  (set in config.data.test_size / val_size)

    Class imbalance handling (training set only):
      WeightedRandomSampler gives rare vuln_type classes more chances to appear
      in each batch. This is on top of the class-weighted loss in the trainer.

    Args:
        df:          Processed DataFrame with cleaned_text and *_id label columns
        preprocessor: Fitted preprocessor (TextPreprocessor or UnifiedDynamicPreprocessor)
        config:      Global Config
        model_type:  "lstm", "cnn", "bert", etc.
        tokenizer:   HuggingFace tokenizer (required only for bert)

    Returns:
        (train_loader, val_loader, test_loader)
    """
    texts = df["cleaned_text"].tolist()
    vuln_labels = df["vuln_type_id"].values
    sev_labels  = df["severity_id"].values
    cwe_labels  = df["cwe_id"].values

    # --- Stratified split ---
    idx_all = np.arange(len(texts))

    # First cut off the test set (15%)
    idx_trainval, idx_test = train_test_split(
        idx_all,
        test_size=config.data.test_size,
        stratify=vuln_labels,
        random_state=config.training.seed,
    )

    # Then split the remaining 85% into train (70%) and val (15%)
    # relative_val = 15% / 85% ≈ 0.176 so that the final val is 15% of total
    relative_val = config.data.val_size / (1 - config.data.test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=relative_val,
        stratify=vuln_labels[idx_trainval],
        random_state=config.training.seed,
    )

    def _subset(indices):
        """Extract texts and labels for a given set of indices."""
        return (
            [texts[i] for i in indices],
            vuln_labels[indices].tolist(),
            sev_labels[indices].tolist(),
            cwe_labels[indices].tolist(),
        )

    train_data = _subset(idx_train)
    val_data   = _subset(idx_val)
    test_data  = _subset(idx_test)

    # Batch size: BERT uses a smaller batch (16) because it's much larger in memory
    batch_size = (
        config.training.bert_batch_size
        if model_type == "bert"
        else config.training.batch_size
    )

    # --- Build Dataset objects ---
    if model_type == "bert":
        assert tokenizer is not None, "Tokenizer required for BERT datasets"
        max_len = config.data.bert_max_seq_length
        train_ds = BERTVulnerabilityDataset(*train_data, tokenizer, max_len)
        val_ds   = BERTVulnerabilityDataset(*val_data,   tokenizer, max_len)
        test_ds  = BERTVulnerabilityDataset(*test_data,  tokenizer, max_len)
    else:
        train_ds = VulnerabilityDataset(*train_data, preprocessor)
        val_ds   = VulnerabilityDataset(*val_data,   preprocessor)
        test_ds  = VulnerabilityDataset(*test_data,  preprocessor)

    # --- Weighted sampler for training set ---
    # Gives rare classes more representation in each batch.
    # Example: if "Path Traversal" has 1/10 the samples of "Other",
    # each "Path Traversal" sample gets 10× the sampling probability.
    if config.training.use_class_weights:
        train_vuln_labels = np.array(train_data[1])
        class_counts = np.bincount(
            train_vuln_labels, minlength=config.task.num_vuln_types
        ).astype(float)
        class_counts = np.maximum(class_counts, 1.0)
        sample_weights = 1.0 / class_counts[train_vuln_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=0
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0
        )

    # Val and test loaders don't need shuffling or special sampling
    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(
        f"DataLoaders created — train: {len(train_ds)}, "
        f"val: {len(val_ds)}, test: {len(test_ds)}"
    )
    return train_loader, val_loader, test_loader
