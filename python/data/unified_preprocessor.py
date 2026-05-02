"""
Unified Dynamic Preprocessor
=============================
Combines dynamic label building and text preprocessing into a single
pipeline that eliminates all hardcoded rules.

This replaces the old preprocessor.py with a fully data-driven approach.
"""

import logging
import os
import pickle
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import Config
from data.dynamic_label_builder import DynamicLabelBuilder
from data.dynamic_text_preprocessor import DynamicTextPreprocessor

logger = logging.getLogger(__name__)


class UnifiedDynamicPreprocessor:
    """
    Unified preprocessor that learns everything from data.
    
    No hardcoded rules, no keyword matching, no fixed thresholds.
    """

    def __init__(self, config: Config):
        self.config = config
        self.data_cfg = config.data
        self.task_cfg = config.task
        self.dynamic_cfg = config.dynamic_label

        # Dynamic components (always enabled)
        self.label_builder = DynamicLabelBuilder(
            cwe_coverage_threshold=self.dynamic_cfg.cwe_coverage_threshold,
            min_cwe_samples=self.dynamic_cfg.min_cwe_samples,
            vuln_type_clusters=self.dynamic_cfg.vuln_type_clusters,
        )

        self.text_preprocessor = DynamicTextPreprocessor(
            max_vocab_size=self.data_cfg.max_vocab_size,
            min_token_freq=2,
            learn_patterns=True,
        )

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing pipeline: learn from data and apply labels.
        
        This is called during training to build all mappings from scratch.
        """
        logger.info("Starting dynamic preprocessing...")
        
        df = df.copy()
        df = df.dropna(subset=["description"]).reset_index(drop=True)

        # Step 1: Learn text preprocessing patterns
        logger.info("Learning text preprocessing patterns...")
        self.text_preprocessor.learn_from_corpus(df["description"].tolist())
        
        # Step 2: Clean all descriptions
        logger.info("Cleaning text...")
        df["cleaned_text"] = df["description"].apply(
            self.text_preprocessor.clean_text
        )
        
        # Step 3: Build dynamic labels
        logger.info("Building dynamic labels...")
        df = self.label_builder.build_from_dataframe(df)

        # Log final statistics
        logger.info("Preprocessing complete:")
        logger.info(f"  Samples: {len(df)}")
        logger.info(f"  Vocabulary size: {self.text_preprocessor.vocab_size}")
        logger.info(f"  CWE classes: {len(self.label_builder.cwe_classes)}")
        logger.info(f"  Vuln type classes: {len(self.label_builder.vuln_type_classes)}")
        logger.info(f"  Severity classes: {len(self.label_builder.severity_classes)}")
        
        # Log class distributions
        logger.info("\nClass distributions:")
        logger.info(f"Vulnerability types:\n{df['vuln_type'].value_counts()}")
        logger.info(f"Severity:\n{df['severity_label'].value_counts()}")
        logger.info(f"Top 10 CWEs:\n{df['cwe_category'].value_counts().head(10)}")

        return df

    def compute_class_weights(
        self, labels: np.ndarray, num_classes: int
    ) -> np.ndarray:
        """
        Compute inverse-frequency class weights to handle imbalance.
        
        This is still needed for training, but the classes themselves
        are now dynamically determined.
        """
        counts = np.bincount(labels, minlength=num_classes).astype(float)
        counts = np.maximum(counts, 1.0)
        weights = len(labels) / (num_classes * counts)
        return weights

    # Expose text preprocessing methods
    def clean_text(self, text: str) -> str:
        """Clean a single text using learned patterns."""
        return self.text_preprocessor.clean_text(text)

    def tokenize(self, text: str) -> List[str]:
        """Tokenize a single text."""
        return self.text_preprocessor.tokenize(text)

    def encode_text(self, text: str, max_len: Optional[int] = None) -> List[int]:
        """Encode text to token IDs."""
        max_len = max_len or self.data_cfg.max_seq_length
        return self.text_preprocessor.encode_text(text, max_len)

    # Expose label mapping methods
    def get_cwe_label(self, cwe_id: str) -> str:
        """Map a CWE ID to its class label."""
        if cwe_id in self.label_builder.cwe_to_idx:
            return cwe_id
        return "CWE-Other"

    def get_vuln_type_label(self, cwe_id: str) -> str:
        """Get vulnerability type from CWE."""
        cwe_label = self.get_cwe_label(cwe_id)
        return self.label_builder.cwe_to_vuln_type.get(cwe_label, "Type-Other")

    # Properties for compatibility with old code
    @property
    def vocab_size(self) -> int:
        return self.text_preprocessor.vocab_size

    @property
    def word2idx(self) -> Dict[str, int]:
        return self.text_preprocessor.word2idx

    @property
    def idx2word(self) -> Dict[int, str]:
        return self.text_preprocessor.idx2word

    @property
    def vuln_type_encoder(self) -> Dict[str, int]:
        return self.label_builder.vuln_type_to_idx

    @property
    def severity_encoder(self) -> Dict[str, int]:
        return self.label_builder.severity_to_idx

    @property
    def cwe_encoder(self) -> Dict[str, int]:
        return self.label_builder.cwe_to_idx

    def save(self, path: Optional[str] = None) -> None:
        """Save the complete preprocessor state."""
        path = path or os.path.join(
            self.data_cfg.processed_data_dir, "unified_preprocessor.pkl"
        )
        os.makedirs(os.path.dirname(path), exist_ok=True)

        state = {
            "label_builder": self.label_builder,
            "text_preprocessor": self.text_preprocessor,
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)

        logger.info(f"Unified preprocessor saved to {path}")

    def load(self, path: Optional[str] = None) -> None:
        """Load a previously saved preprocessor state."""
        path = path or os.path.join(
            self.data_cfg.processed_data_dir, "unified_preprocessor.pkl"
        )

        with open(path, "rb") as f:
            state = pickle.load(f)

        self.label_builder = state["label_builder"]
        self.text_preprocessor = state["text_preprocessor"]

        logger.info(f"Unified preprocessor loaded from {path}")
        logger.info(f"  Vocabulary: {self.vocab_size} tokens")
        logger.info(f"  CWE classes: {len(self.label_builder.cwe_classes)}")
        logger.info(f"  Vuln types: {len(self.label_builder.vuln_type_classes)}")
