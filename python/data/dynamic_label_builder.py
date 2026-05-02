"""
Dynamic Label Builder
======================
Automatically builds classification labels from the dataset itself,
eliminating all hardcoded rules and keyword matching.

This module:
  1. Analyzes CWE distribution and creates dynamic CWE classes
  2. Derives vulnerability types from CWE semantic clustering
  3. Uses CVSS data directly (no hardcoded thresholds)
  4. Adapts to dataset changes automatically
"""

import logging
import pickle
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class DynamicLabelBuilder:
    """Builds classification labels dynamically from dataset statistics."""

    def __init__(
        self,
        cwe_coverage_threshold: float = 0.95,
        min_cwe_samples: int = 50,
        vuln_type_clusters: int = 10,
    ):
        """
        Args:
            cwe_coverage_threshold: Keep top CWEs until this % of dataset is covered
            min_cwe_samples: Minimum samples required for a CWE to be its own class
            vuln_type_clusters: Number of vulnerability type clusters to create
        """
        self.cwe_coverage_threshold = cwe_coverage_threshold
        self.min_cwe_samples = min_cwe_samples
        self.vuln_type_clusters = vuln_type_clusters

        # Dynamically built mappings
        self.cwe_classes: List[str] = []
        self.cwe_to_idx: Dict[str, int] = {}
        self.vuln_type_classes: List[str] = []
        self.vuln_type_to_idx: Dict[str, int] = {}
        self.severity_classes: List[str] = []
        self.severity_to_idx: Dict[str, int] = {}

        # CWE → vulnerability type mapping (learned from clustering)
        self.cwe_to_vuln_type: Dict[str, str] = {}

        # Statistics
        self.cwe_distribution: Dict[str, int] = {}
        self.total_samples: int = 0

    def build_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze the dataset and build all label mappings dynamically.

        Returns a new DataFrame with added label columns:
          - cwe_category: mapped CWE class
          - cwe_id: integer label for CWE
          - vuln_type: derived vulnerability type
          - vuln_type_id: integer label for vuln type
          - severity_label: severity from CVSS
          - severity_id: integer label for severity
        """
        logger.info("Building dynamic labels from dataset...")
        self.total_samples = len(df)

        # Step 1: Build CWE classes from distribution
        self._build_cwe_classes(df)

        # Step 2: Build severity classes from actual data
        self._build_severity_classes(df)

        # Step 3: Cluster CWEs to derive vulnerability types
        self._build_vuln_type_classes(df)

        # Step 4: Apply mappings to dataframe
        df = self._apply_labels(df)

        logger.info(f"Dynamic label building complete:")
        logger.info(f"  - {len(self.cwe_classes)} CWE classes")
        logger.info(f"  - {len(self.vuln_type_classes)} vulnerability types")
        logger.info(f"  - {len(self.severity_classes)} severity levels")

        return df

    def _build_cwe_classes(self, df: pd.DataFrame) -> None:
        """
        Build CWE classes dynamically based on distribution.

        Strategy:
          1. Count CWE frequency
          2. Keep top CWEs until coverage_threshold is reached
          3. Ensure each kept CWE has >= min_cwe_samples
          4. Everything else becomes "CWE-Other"
        """
        cwe_counts = df["primary_cwe"].value_counts()
        self.cwe_distribution = cwe_counts.to_dict()

        cumulative = 0
        selected_cwes = []

        for cwe, count in cwe_counts.items():
            if cwe == "NVD-CWE-Other":
                continue  # Skip the NVD placeholder

            # Check if we've reached coverage threshold
            if cumulative / self.total_samples >= self.cwe_coverage_threshold:
                break

            # Check minimum sample requirement
            if count >= self.min_cwe_samples:
                selected_cwes.append(cwe)
                cumulative += count

        # Add "Other" as catch-all
        selected_cwes.append("CWE-Other")

        self.cwe_classes = selected_cwes
        self.cwe_to_idx = {cwe: idx for idx, cwe in enumerate(self.cwe_classes)}

        coverage = cumulative / self.total_samples * 100
        logger.info(
            f"Selected {len(selected_cwes)-1} CWE classes "
            f"covering {coverage:.1f}% of dataset"
        )

    def _build_severity_classes(self, df: pd.DataFrame) -> None:
        """
        Build severity classes from actual CVSS data in the dataset.

        No hardcoded thresholds - uses whatever severity labels exist in the data.
        """
        # Get all unique severity values from the dataset
        severity_values = []

        # Prefer cvss_severity field if available
        if "cvss_severity" in df.columns:
            severity_values.extend(
                df["cvss_severity"]
                .dropna()
                .astype(str)
                .str.upper()
                .str.strip()
                .unique()
                .tolist()
            )

        # If no severity field, derive from score distribution
        if not severity_values and "cvss_score" in df.columns:
            scores = df["cvss_score"].dropna()
            if len(scores) > 0:
                # Use quartiles to define severity boundaries dynamically
                q1, q2, q3 = scores.quantile([0.25, 0.5, 0.75])
                severity_values = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
                logger.info(
                    f"Derived severity from score quartiles: "
                    f"LOW<{q1:.1f}, MEDIUM<{q2:.1f}, HIGH<{q3:.1f}, CRITICAL≥{q3:.1f}"
                )

        # Remove empty strings and sort for consistency
        severity_values = [s for s in severity_values if s and s != ""]
        severity_values = sorted(set(severity_values))

        # Fallback to standard CVSS levels if nothing found
        if not severity_values:
            severity_values = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            logger.warning("No severity data found, using CVSS v3 standard levels")

        self.severity_classes = severity_values
        self.severity_to_idx = {s: idx for idx, s in enumerate(self.severity_classes)}

        logger.info(f"Severity classes: {self.severity_classes}")

    def _build_vuln_type_classes(self, df: pd.DataFrame) -> None:
        """
        Derive vulnerability types by clustering CWE descriptions semantically.

        Instead of keyword matching, we:
          1. Collect descriptions for each CWE
          2. Vectorize with TF-IDF
          3. Cluster into N groups
          4. Name clusters based on most common terms
        """
        logger.info("Clustering CWEs to derive vulnerability types...")

        # Group descriptions by CWE
        cwe_descriptions = {}
        for cwe in self.cwe_classes:
            if cwe == "CWE-Other":
                continue
            mask = df["primary_cwe"] == cwe
            if mask.sum() > 0:
                # Concatenate all descriptions for this CWE
                texts = df[mask]["description"].dropna().tolist()
                cwe_descriptions[cwe] = " ".join(texts[:100])  # Limit to 100 samples

        if len(cwe_descriptions) < 2:
            # Not enough CWEs to cluster, use CWE IDs as types
            self.vuln_type_classes = self.cwe_classes.copy()
            self.vuln_type_to_idx = self.cwe_to_idx.copy()
            self.cwe_to_vuln_type = {cwe: cwe for cwe in self.cwe_classes}
            logger.warning("Too few CWEs to cluster, using CWE IDs as vulnerability types")
            return

        # Vectorize CWE descriptions
        cwes = list(cwe_descriptions.keys())
        texts = [cwe_descriptions[cwe] for cwe in cwes]

        vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            min_df=1,
            stop_words="english",
        )
        vectors = vectorizer.fit_transform(texts)

        # Cluster into vulnerability types
        n_clusters = min(self.vuln_type_clusters, len(cwes))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(vectors)

        # Map each CWE to its cluster
        cwe_to_cluster = {cwe: int(cluster_labels[i]) for i, cwe in enumerate(cwes)}
        cwe_to_cluster["CWE-Other"] = n_clusters  # Other gets its own cluster

        # Name clusters based on most representative CWE
        cluster_names = {}
        for cluster_id in range(n_clusters):
            cluster_cwes = [cwe for cwe, c in cwe_to_cluster.items() if c == cluster_id]
            if cluster_cwes:
                # Use most frequent CWE in this cluster as the name
                counts = [self.cwe_distribution.get(cwe, 0) for cwe in cluster_cwes]
                representative = cluster_cwes[np.argmax(counts)]
                cluster_names[cluster_id] = f"Type-{representative}"
            else:
                cluster_names[cluster_id] = f"Type-{cluster_id}"

        cluster_names[n_clusters] = "Type-Other"

        # Build final mappings
        self.cwe_to_vuln_type = {
            cwe: cluster_names[cluster_id] for cwe, cluster_id in cwe_to_cluster.items()
        }
        self.vuln_type_classes = sorted(set(cluster_names.values()))
        self.vuln_type_to_idx = {
            vt: idx for idx, vt in enumerate(self.vuln_type_classes)
        }

        logger.info(f"Created {len(self.vuln_type_classes)} vulnerability type clusters")
        for vt in self.vuln_type_classes[:5]:
            cwes = [cwe for cwe, t in self.cwe_to_vuln_type.items() if t == vt]
            logger.info(f"  {vt}: {', '.join(cwes[:3])}")

    def _apply_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the dynamically built label mappings to the dataframe."""
        df = df.copy()

        # Map CWE
        df["cwe_category"] = df["primary_cwe"].apply(
            lambda x: x if x in self.cwe_to_idx else "CWE-Other"
        )
        df["cwe_id"] = df["cwe_category"].map(self.cwe_to_idx).fillna(
            self.cwe_to_idx.get("CWE-Other", 0)
        ).astype(int)

        # Map vulnerability type (derived from CWE)
        df["vuln_type"] = df["cwe_category"].map(self.cwe_to_vuln_type).fillna(
            "Type-Other"
        )
        df["vuln_type_id"] = df["vuln_type"].map(self.vuln_type_to_idx).fillna(0).astype(int)

        # Map severity (use existing field or derive from score)
        if "cvss_severity" in df.columns:
            df["severity_label"] = (
                df["cvss_severity"]
                .fillna("")
                .astype(str)
                .str.upper()
                .str.strip()
                .replace("", "MEDIUM")  # Default for missing
            )
        else:
            # Derive from score using dynamic quartiles
            scores = df["cvss_score"].fillna(5.0)
            q1, q2, q3 = scores.quantile([0.25, 0.5, 0.75])
            df["severity_label"] = pd.cut(
                scores,
                bins=[-np.inf, q1, q2, q3, np.inf],
                labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
            ).astype(str)

        # Ensure all severity labels are in our class list
        df["severity_label"] = df["severity_label"].apply(
            lambda x: x if x in self.severity_to_idx else "MEDIUM"
        )
        df["severity_id"] = df["severity_label"].map(self.severity_to_idx).fillna(1).astype(int)

        return df

    def save(self, path: str) -> None:
        """Save the dynamic label builder state."""
        state = {
            "cwe_classes": self.cwe_classes,
            "cwe_to_idx": self.cwe_to_idx,
            "vuln_type_classes": self.vuln_type_classes,
            "vuln_type_to_idx": self.vuln_type_to_idx,
            "severity_classes": self.severity_classes,
            "severity_to_idx": self.severity_to_idx,
            "cwe_to_vuln_type": self.cwe_to_vuln_type,
            "cwe_distribution": self.cwe_distribution,
            "total_samples": self.total_samples,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Dynamic label builder saved to {path}")

    def load(self, path: str) -> None:
        """Load a previously saved label builder state."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.cwe_classes = state["cwe_classes"]
        self.cwe_to_idx = state["cwe_to_idx"]
        self.vuln_type_classes = state["vuln_type_classes"]
        self.vuln_type_to_idx = state["vuln_type_to_idx"]
        self.severity_classes = state["severity_classes"]
        self.severity_to_idx = state["severity_to_idx"]
        self.cwe_to_vuln_type = state["cwe_to_vuln_type"]
        self.cwe_distribution = state.get("cwe_distribution", {})
        self.total_samples = state.get("total_samples", 0)
        logger.info(f"Dynamic label builder loaded from {path}")
