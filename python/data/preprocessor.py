"""
Text Preprocessor
=================
Takes the raw DataFrame from the loader and prepares it for model training.

Three jobs:
  1. Clean text  — lowercase, strip noise, normalise CVE refs / version numbers
  2. Assign labels — derive the 3 training targets from the raw CVE fields:
       - vuln_type  : rule-based keyword match on the description text (10 classes)
       - severity   : taken directly from cvss_severity field, or binned from score
       - cwe        : map primary_cwe to one of 15 top categories (or "Other")
  3. Build vocabulary — top-50k tokens by frequency, saved to preprocessor.pkl
     so the API can reuse the exact same token→id mapping at inference time.
"""

import logging
import os
import pickle
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import Config

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """End-to-end text preprocessing for vulnerability descriptions."""

    def __init__(self, config: Config):
        self.config = config
        self.data_cfg = config.data
        self.task_cfg = config.task

        # Vocabulary: word → integer id (built during training, loaded at inference)
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.vocab_size: int = 0

        # Label encoders: class name → integer id
        self.vuln_type_encoder: Dict[str, int] = {}
        self.severity_encoder: Dict[str, int] = {}
        self.cwe_encoder: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    #  Step 1 — Text cleaning
    # ------------------------------------------------------------------ #

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Minimal text cleaning (kept for backward compatibility).
        
        Note: The dynamic preprocessor learns cleaning patterns from data.
        This minimal version is only used as a fallback.
        """
        if not isinstance(text, str):
            return ""
        # Minimal normalization only
        text = re.sub(r"\s+", " ", text).strip()
        return text.lower()

    # ------------------------------------------------------------------ #
    #  Step 2a — Tokenisation and vocabulary (for LSTM / CNN)
    # ------------------------------------------------------------------ #

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Split cleaned text into word tokens using word-boundary regex."""
        return re.findall(r"\b\w+\b", text)

    def build_vocabulary(self, texts: List[str]) -> None:
        """
        Build a word→id vocabulary from the training corpus.

        Process:
          1. Count every token across all cleaned descriptions
          2. Keep the top max_vocab_size (50k) by frequency
          3. Reserve id=0 for <PAD> (padding) and id=1 for <UNK> (unknown words)

        This is called once during training and saved to preprocessor.pkl.
        At inference time we load the saved vocab so new text gets the same ids.
        """
        counter: Counter = Counter()
        for text in texts:
            tokens = self.tokenize(self.clean_text(text))
            counter.update(tokens)

        # id 0 = padding token (ignored by embedding layer)
        # id 1 = unknown token (used for words not seen during training)
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        for idx, (word, _) in enumerate(
            counter.most_common(self.data_cfg.max_vocab_size - 2), start=2
        ):
            self.word2idx[word] = idx

        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)
        logger.info(f"Vocabulary built: {self.vocab_size} tokens")

    def encode_text(self, text: str, max_len: Optional[int] = None) -> List[int]:
        """
        Convert a raw description string into a fixed-length list of token ids.

        Steps:
          1. Clean the text
          2. Tokenise into words
          3. Map each word to its id (unknown words → id 1)
          4. Truncate to max_len if too long, or pad with 0s if too short

        This is what the CNN/LSTM model receives as input_ids.
        BERT uses its own tokenizer instead (see dataset.py).
        """
        max_len = max_len or self.data_cfg.max_seq_length
        tokens = self.tokenize(self.clean_text(text))
        indices = [self.word2idx.get(t, 1) for t in tokens]  # 1 = <UNK>
        if len(indices) > max_len:
            indices = indices[:max_len]
        else:
            indices += [0] * (max_len - len(indices))         # 0 = <PAD>
        return indices

    # ------------------------------------------------------------------ #
    #  Step 2b — Label assignment
    # ------------------------------------------------------------------ #

    def _build_label_encoders(self) -> None:
        """
        Create class-name → integer-id mappings for all three tasks.
        These are defined in config.py (TaskConfig) and stay fixed.
        """
        self.vuln_type_encoder = {
            c: i for i, c in enumerate(self.task_cfg.vulnerability_type_classes)
        }
        self.severity_encoder = {
            c: i for i, c in enumerate(self.task_cfg.severity_classes)
        }
        self.cwe_encoder = {
            c: i for i, c in enumerate(self.task_cfg.cwe_top_categories)
        }

    @staticmethod
    def classify_severity(score) -> str:
        """
        Bin a raw CVSS base score into a severity category.
        
        Note: This is a fallback method that follows CVSS v3 standard.
        The dynamic preprocessor extracts severity directly from CVSS data.
        """
        try:
            score = float(score)
        except (TypeError, ValueError):
            return "MEDIUM"
        if score <= 3.9:
            return "LOW"
        if score <= 6.9:
            return "MEDIUM"
        if score <= 8.9:
            return "HIGH"
        return "CRITICAL"

    def classify_vuln_type(self, description: str) -> str:
        """
        Legacy rule-based classification (kept for backward compatibility).
        
        Note: This always returns "Other" to indicate the dynamic system should be used.
        Only called when UnifiedDynamicPreprocessor is not available.
        """
        return "Other"

    def map_cwe_category(self, cwe_id: str) -> str:
        """
        Legacy CWE mapping (kept for backward compatibility).
        
        Note: This always returns "CWE-Other" to indicate the dynamic system should be used.
        Only called when UnifiedDynamicPreprocessor is not available.
        """
        return "CWE-Other"

    # ------------------------------------------------------------------ #
    #  Step 3 — Full pipeline (called once per training run)
    # ------------------------------------------------------------------ #

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Legacy preprocessing pipeline (kept for backward compatibility).
        
        WARNING: This uses deprecated rule-based classification.
        Use UnifiedDynamicPreprocessor for data-driven preprocessing.
        See MIGRATION_GUIDE.md for migration instructions.
        """
        logger.warning(
            "\n" + "="*80 + "\n"
            "TextPreprocessor.process_dataframe() is DEPRECATED\n"
            "Use UnifiedDynamicPreprocessor for dynamic, data-driven preprocessing.\n"
            "See MIGRATION_GUIDE.md for migration instructions.\n"
            "="*80
        )
        
        self._build_label_encoders()

        df = df.copy()
        df = df.dropna(subset=["description"]).reset_index(drop=True)

        # Clean the raw description text
        df["cleaned_text"] = df["description"].apply(self.clean_text)

        # Severity label: prefer the value already in the JSON (cvss_severity),
        # fall back to binning the numeric score if the field is missing/empty
        df["severity_label"] = df["cvss_score"].apply(self.classify_severity)
        if "cvss_severity" in df.columns:
            mask = df["cvss_severity"].notna() & (df["cvss_severity"] != "")
            df.loc[mask, "severity_label"] = df.loc[mask, "cvss_severity"].str.upper()

        # Vulnerability type: rule-based keyword scan (deprecated)
        df["vuln_type"] = df["description"].apply(self.classify_vuln_type)

        # CWE category: hardcoded mapping (deprecated)
        df["cwe_category"] = df["primary_cwe"].apply(self.map_cwe_category)

        # Convert string labels to integer ids for PyTorch cross-entropy loss
        df["vuln_type_id"] = df["vuln_type"].map(self.vuln_type_encoder).fillna(
            self.vuln_type_encoder.get("Other", 0)
        ).astype(int)
        df["severity_id"] = df["severity_label"].map(self.severity_encoder).fillna(
            self.severity_encoder.get("MEDIUM", 1)
        ).astype(int)
        df["cwe_id"] = df["cwe_category"].map(self.cwe_encoder).fillna(
            self.cwe_encoder.get("Other", 0)
        ).astype(int)

        logger.info(f"Processed DataFrame with legacy methods: {len(df)} rows")
        return df

    def compute_class_weights(
        self, labels: np.ndarray, num_classes: int
    ) -> np.ndarray:
        """
        Compute inverse-frequency class weights to handle class imbalance.

        "Other" and "Denial of Service" are very common; rare classes like
        "Path Traversal" would be drowned out without this weighting.

        Formula: weight[c] = N / (num_classes * count[c])
        A class with half the average frequency gets 2× the weight in the loss.
        """
        counts = np.bincount(labels, minlength=num_classes).astype(float)
        counts = np.maximum(counts, 1.0)  # avoid division by zero for empty classes
        weights = len(labels) / (num_classes * counts)
        return weights

    # ------------------------------------------------------------------ #
    #  Persistence — save/load vocab and encoders
    # ------------------------------------------------------------------ #

    def save(self, path: Optional[str] = None) -> None:
        """
        Save the vocabulary and label encoders to a pickle file.
        This is loaded by the API server at startup so inference uses
        the exact same token→id mapping that training used.
        """
        path = path or os.path.join(self.data_cfg.processed_data_dir, "preprocessor.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "vocab_size": self.vocab_size,
            "vuln_type_encoder": self.vuln_type_encoder,
            "severity_encoder": self.severity_encoder,
            "cwe_encoder": self.cwe_encoder,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Preprocessor saved to {path}")

    def load(self, path: Optional[str] = None) -> None:
        """Load a previously saved preprocessor state from disk."""
        path = path or os.path.join(self.data_cfg.processed_data_dir, "preprocessor.pkl")
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.word2idx = state["word2idx"]
        self.idx2word = state["idx2word"]
        self.vocab_size = state["vocab_size"]
        self.vuln_type_encoder = state["vuln_type_encoder"]
        self.severity_encoder = state["severity_encoder"]
        self.cwe_encoder = state["cwe_encoder"]
        logger.info(f"Preprocessor loaded from {path}")
