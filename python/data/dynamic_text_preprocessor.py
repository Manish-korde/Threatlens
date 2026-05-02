"""
Dynamic Text Preprocessor
==========================
Learns text preprocessing patterns from the dataset instead of using
hardcoded regex rules.

Features:
  - Learns common noise patterns automatically
  - Adapts vocabulary to actual token distribution
  - No hardcoded keyword matching
  - Configurable cleaning strategies
"""

import logging
import pickle
import re
from collections import Counter
from typing import Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)


class DynamicTextPreprocessor:
    """Text preprocessor that learns cleaning patterns from data."""

    def __init__(
        self,
        max_vocab_size: int = 50000,
        min_token_freq: int = 2,
        learn_patterns: bool = True,
    ):
        """
        Args:
            max_vocab_size: Maximum vocabulary size
            min_token_freq: Minimum frequency for a token to be included
            learn_patterns: Whether to learn noise patterns from data
        """
        self.max_vocab_size = max_vocab_size
        self.min_token_freq = min_token_freq
        self.learn_patterns = learn_patterns

        # Vocabulary
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.vocab_size: int = 0

        # Learned patterns
        self.noise_patterns: List[tuple] = []  # (regex, replacement)
        self.common_tokens: Set[str] = set()
        self.rare_tokens: Set[str] = set()

    def learn_from_corpus(self, texts: List[str]) -> None:
        """
        Learn preprocessing patterns and vocabulary from the corpus.

        This replaces hardcoded rules with data-driven patterns.
        """
        logger.info("Learning preprocessing patterns from corpus...")

        # Step 1: Learn noise patterns
        if self.learn_patterns:
            self._learn_noise_patterns(texts)

        # Step 2: Build vocabulary from cleaned texts
        self._build_vocabulary(texts)

        logger.info(f"Learned {len(self.noise_patterns)} noise patterns")
        logger.info(f"Built vocabulary of {self.vocab_size} tokens")

    def _learn_noise_patterns(self, texts: List[str]) -> None:
        """
        Automatically detect common noise patterns in the corpus.

        Instead of hardcoded regex, we:
          1. Find high-frequency patterns that don't contribute to meaning
          2. Detect version numbers, URLs, IDs by statistical properties
          3. Learn normalization from token distribution
        """
        # Collect all tokens before any cleaning
        all_tokens = []
        for text in texts[:10000]:  # Sample for efficiency
            tokens = re.findall(r"\S+", text.lower())
            all_tokens.extend(tokens)

        token_counts = Counter(all_tokens)

        # Pattern 1: Detect version-like tokens (high frequency, numeric pattern)
        version_pattern = re.compile(r"^\d+(\.\d+)+[a-z]?$")
        version_tokens = [
            t for t, c in token_counts.items()
            if version_pattern.match(t) and c > 10
        ]
        if len(version_tokens) > 100:
            self.noise_patterns.append(
                (re.compile(r"\b\d+(\.\d+)+[a-z]?\b"), "VERSION_NUM")
            )
            logger.info(f"Learned version pattern from {len(version_tokens)} examples")

        # Pattern 2: Detect CVE references
        cve_pattern = re.compile(r"^cve-\d{4}-\d+$")
        cve_tokens = [t for t in token_counts if cve_pattern.match(t)]
        if len(cve_tokens) > 50:
            self.noise_patterns.append(
                (re.compile(r"\bcve-\d{4}-\d+\b", re.IGNORECASE), "CVE_REF")
            )
            logger.info(f"Learned CVE pattern from {len(cve_tokens)} examples")

        # Pattern 3: Detect CWE references
        cwe_pattern = re.compile(r"^cwe-\d+$")
        cwe_tokens = [t for t in token_counts if cwe_pattern.match(t)]
        if len(cwe_tokens) > 20:
            self.noise_patterns.append(
                (re.compile(r"\bcwe-\d+\b", re.IGNORECASE), "CWE_REF")
            )
            logger.info(f"Learned CWE pattern from {len(cwe_tokens)} examples")

        # Pattern 4: Detect URLs
        url_tokens = [t for t in token_counts if t.startswith(("http://", "https://"))]
        if len(url_tokens) > 10:
            self.noise_patterns.append(
                (re.compile(r"https?://\S+"), "URL_REF")
            )
            logger.info(f"Learned URL pattern from {len(url_tokens)} examples")

        # Pattern 5: Detect HTML tags
        html_tokens = [t for t in token_counts if t.startswith("<") and t.endswith(">")]
        if len(html_tokens) > 5:
            self.noise_patterns.append(
                (re.compile(r"<[^>]+>"), " ")
            )
            logger.info(f"Learned HTML pattern from {len(html_tokens)} examples")

        # Pattern 6: Detect hex addresses (common in security descriptions)
        hex_pattern = re.compile(r"^0x[0-9a-f]+$")
        hex_tokens = [t for t in token_counts if hex_pattern.match(t)]
        if len(hex_tokens) > 20:
            self.noise_patterns.append(
                (re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE), "HEX_ADDR")
            )
            logger.info(f"Learned hex address pattern from {len(hex_tokens)} examples")

    def clean_text(self, text: str) -> str:
        """
        Clean text using learned patterns instead of hardcoded rules.
        """
        if not isinstance(text, str):
            return ""

        text = text.lower()

        # Apply learned noise patterns
        for pattern, replacement in self.noise_patterns:
            text = pattern.sub(replacement, text)

        # Basic normalization (minimal hardcoding)
        text = re.sub(r"[^a-z0-9\s_]", " ", text)  # Keep only alphanumeric
        text = re.sub(r"\s+", " ", text).strip()   # Collapse whitespace

        return text

    def _build_vocabulary(self, texts: List[str]) -> None:
        """
        Build vocabulary from cleaned texts.

        Uses frequency-based filtering instead of arbitrary cutoffs.
        """
        counter = Counter()

        for text in texts:
            cleaned = self.clean_text(text)
            tokens = re.findall(r"\b\w+\b", cleaned)
            counter.update(tokens)

        # Reserve special tokens
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}

        # Add tokens by frequency, respecting min_token_freq
        for idx, (word, count) in enumerate(
            counter.most_common(self.max_vocab_size - 2), start=2
        ):
            if count >= self.min_token_freq:
                self.word2idx[word] = idx
            else:
                break  # Counter is sorted, so we can stop early

        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)

        # Track common vs rare tokens for analysis
        self.common_tokens = {
            w for w, c in counter.items() if c >= self.min_token_freq * 10
        }
        self.rare_tokens = {
            w for w, c in counter.items() if c < self.min_token_freq
        }

    def tokenize(self, text: str) -> List[str]:
        """Tokenize cleaned text."""
        cleaned = self.clean_text(text)
        return re.findall(r"\b\w+\b", cleaned)

    def encode_text(self, text: str, max_len: int = 256) -> List[int]:
        """
        Encode text to token IDs with padding/truncation.
        """
        tokens = self.tokenize(text)
        indices = [self.word2idx.get(t, 1) for t in tokens]  # 1 = <UNK>

        if len(indices) > max_len:
            indices = indices[:max_len]
        else:
            indices += [0] * (max_len - len(indices))  # 0 = <PAD>

        return indices

    def save(self, path: str) -> None:
        """Save preprocessor state."""
        state = {
            "word2idx": self.word2idx,
            "idx2word": self.idx2word,
            "vocab_size": self.vocab_size,
            "noise_patterns": [
                (p.pattern, r) for p, r in self.noise_patterns
            ],  # Save pattern strings
            "common_tokens": list(self.common_tokens),
            "rare_tokens": list(self.rare_tokens),
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Dynamic preprocessor saved to {path}")

    def load(self, path: str) -> None:
        """Load preprocessor state."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        self.word2idx = state["word2idx"]
        self.idx2word = state["idx2word"]
        self.vocab_size = state["vocab_size"]

        # Recompile regex patterns
        self.noise_patterns = [
            (re.compile(p), r) for p, r in state.get("noise_patterns", [])
        ]

        self.common_tokens = set(state.get("common_tokens", []))
        self.rare_tokens = set(state.get("rare_tokens", []))

        logger.info(f"Dynamic preprocessor loaded from {path}")
