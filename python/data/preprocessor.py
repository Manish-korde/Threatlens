"""
Text preprocessing pipeline for vulnerability descriptions.

Handles text cleaning, tokenization, label encoding, CVSS severity
binning, CWE category mapping, and vocabulary building.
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
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.vocab_size: int = 0
        self.vuln_type_encoder: Dict[str, int] = {}
        self.severity_encoder: Dict[str, int] = {}
        self.cwe_encoder: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    #  Text cleaning
    # ------------------------------------------------------------------ #

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalise a vulnerability description."""
        if not isinstance(text, str):
            return ""
        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)
        # Normalise CVE/CWE references inside the text
        text = re.sub(r"CVE-\d{4}-\d+", "CVE_REF", text)
        text = re.sub(r"CWE-\d+", "CWE_REF", text)
        # Normalise version numbers
        text = re.sub(r"\bv?\d+(\.\d+)+[a-z]?\b", "VERSION_NUM", text)
        # Normalise URLs
        text = re.sub(r"https?://\S+", "URL_REF", text)
        # Remove special characters but keep essential punctuation
        text = re.sub(r"[^a-zA-Z0-9\s_\-.]", " ", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text.lower()

    # ------------------------------------------------------------------ #
    #  Tokenisation (word-level, for LSTM / CNN)
    # ------------------------------------------------------------------ #

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Simple whitespace + punctuation tokenizer."""
        tokens = re.findall(r"\b\w+\b", text)
        return tokens

    def build_vocabulary(self, texts: List[str]) -> None:
        """Build word-to-index vocabulary from a corpus."""
        counter: Counter = Counter()
        for text in texts:
            tokens = self.tokenize(self.clean_text(text))
            counter.update(tokens)

        # Reserve 0 = PAD, 1 = UNK
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        for idx, (word, _) in enumerate(
            counter.most_common(self.data_cfg.max_vocab_size - 2), start=2
        ):
            self.word2idx[word] = idx
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)
        logger.info(f"Vocabulary built: {self.vocab_size} tokens")

    def encode_text(self, text: str, max_len: Optional[int] = None) -> List[int]:
        """Convert text to list of token indices, with padding/truncation."""
        max_len = max_len or self.data_cfg.max_seq_length
        tokens = self.tokenize(self.clean_text(text))
        indices = [self.word2idx.get(t, 1) for t in tokens]  # 1 = UNK
        # Truncate / pad
        if len(indices) > max_len:
            indices = indices[:max_len]
        else:
            indices += [0] * (max_len - len(indices))
        return indices

    # ------------------------------------------------------------------ #
    #  Label encoding
    # ------------------------------------------------------------------ #

    def _build_label_encoders(self) -> None:
        """Create label-to-index mappings for the three tasks."""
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
        """Bin a CVSS base score into a severity category."""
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
        """Rule-based initial classification of vulnerability type."""
        desc = description.lower()
        rules = [
            ("buffer overflow", "Buffer Overflow"),
            ("heap overflow", "Buffer Overflow"),
            ("stack overflow", "Buffer Overflow"),
            ("out-of-bounds write", "Buffer Overflow"),
            ("out-of-bounds read", "Buffer Overflow"),
            ("sql injection", "SQL Injection"),
            ("cross-site scripting", "Cross-Site Scripting"),
            ("xss", "Cross-Site Scripting"),
            ("remote code execution", "Code Execution"),
            ("code execution", "Code Execution"),
            ("command injection", "Code Execution"),
            ("arbitrary code", "Code Execution"),
            ("denial of service", "Denial of Service"),
            ("denial-of-service", "Denial of Service"),
            ("crash", "Denial of Service"),
            ("null pointer", "Denial of Service"),
            ("information disclosure", "Information Disclosure"),
            ("information leak", "Information Disclosure"),
            ("sensitive information", "Information Disclosure"),
            ("privilege escalation", "Privilege Escalation"),
            ("gain privileges", "Privilege Escalation"),
            ("gain root", "Privilege Escalation"),
            ("elevat", "Privilege Escalation"),
            ("authentication bypass", "Authentication Bypass"),
            ("bypass authentication", "Authentication Bypass"),
            ("improper authentication", "Authentication Bypass"),
            ("path traversal", "Path Traversal"),
            ("directory traversal", "Path Traversal"),
            ("../", "Path Traversal"),
        ]
        for keyword, label in rules:
            if keyword in desc:
                return label
        return "Other"

    def map_cwe_category(self, cwe_id: str) -> str:
        """Map a CWE ID to one of the top-level categories."""
        if cwe_id in self.cwe_encoder:
            return cwe_id
        return "Other"

    # ------------------------------------------------------------------ #
    #  Full pipeline
    # ------------------------------------------------------------------ #

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full preprocessing pipeline on a raw NVD DataFrame.

        Adds columns: cleaned_text, vuln_type, severity_label, cwe_category,
        vuln_type_id, severity_id, cwe_id.
        """
        self._build_label_encoders()

        df = df.copy()
        df = df.dropna(subset=["description"]).reset_index(drop=True)

        # Clean text
        df["cleaned_text"] = df["description"].apply(self.clean_text)

        # Derive labels
        df["severity_label"] = df["cvss_score"].apply(self.classify_severity)
        # If severity already provided, prefer it
        if "cvss_severity" in df.columns:
            mask = df["cvss_severity"].notna() & (df["cvss_severity"] != "")
            df.loc[mask, "severity_label"] = df.loc[mask, "cvss_severity"].str.upper()

        df["vuln_type"] = df["description"].apply(self.classify_vuln_type)

        df["cwe_category"] = (
            df["primary_cwe"].fillna("Other").apply(self.map_cwe_category)
        )

        # Encode labels to integers
        df["vuln_type_id"] = df["vuln_type"].map(self.vuln_type_encoder).fillna(
            self.vuln_type_encoder.get("Other", 0)
        ).astype(int)
        df["severity_id"] = df["severity_label"].map(self.severity_encoder).fillna(
            self.severity_encoder.get("MEDIUM", 1)
        ).astype(int)
        df["cwe_id"] = df["cwe_category"].map(self.cwe_encoder).fillna(
            self.cwe_encoder.get("Other", 0)
        ).astype(int)

        logger.info(f"Processed DataFrame: {len(df)} rows")
        logger.info(f"Vuln-type distribution:\n{df['vuln_type'].value_counts()}")
        logger.info(f"Severity distribution:\n{df['severity_label'].value_counts()}")
        return df

    def compute_class_weights(
        self, labels: np.ndarray, num_classes: int
    ) -> np.ndarray:
        """Compute inverse-frequency class weights."""
        counts = np.bincount(labels, minlength=num_classes).astype(float)
        counts = np.maximum(counts, 1.0)  # avoid division by zero
        weights = len(labels) / (num_classes * counts)
        return weights

    # ------------------------------------------------------------------ #
    #  Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: Optional[str] = None) -> None:
        """Persist preprocessor state (vocab + encoders)."""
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
        """Load preprocessor state from disk."""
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
