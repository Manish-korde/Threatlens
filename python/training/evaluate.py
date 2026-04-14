"""
Evaluation module for the multi-task vulnerability classifier.

Computes per-task and aggregate metrics:
  - Macro/micro F1, Precision, Recall
  - Confusion matrices
  - AUC-ROC (one-vs-rest)
  - Per-class breakdown
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import Config

logger = logging.getLogger(__name__)


class Evaluator:
    """Computes classification metrics for all three tasks."""

    def __init__(self, config: Config):
        self.config = config
        self.task_names = {
            "vuln_type": config.task.vulnerability_type_classes,
            "severity": config.task.severity_classes,
            "cwe": config.task.cwe_top_categories,
        }

    def compute_metrics(
        self,
        targets: Dict[str, List[int]],
        predictions: Dict[str, List[int]],
    ) -> Dict[str, Dict]:
        """
        Compute metrics for each task.

        Args:
            targets:     {task_name: list of true labels}
            predictions: {task_name: list of predicted labels}

        Returns:
            {task_name: {accuracy, macro_f1, macro_precision, macro_recall, ...}}
        """
        results = {}
        for task_name in ["vuln_type", "severity", "cwe"]:
            y_true = np.array(targets[task_name])
            y_pred = np.array(predictions[task_name])

            acc = accuracy_score(y_true, y_pred)
            macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
            macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
            macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)

            results[task_name] = {
                "accuracy": acc,
                "macro_f1": macro_f1,
                "micro_f1": micro_f1,
                "macro_precision": macro_p,
                "macro_recall": macro_r,
            }
        return results

    def full_report(
        self,
        targets: Dict[str, List[int]],
        predictions: Dict[str, List[int]],
    ) -> str:
        """Generate a detailed classification report string for all tasks."""
        lines = []
        for task_name in ["vuln_type", "severity", "cwe"]:
            y_true = np.array(targets[task_name])
            y_pred = np.array(predictions[task_name])
            class_names = self.task_names[task_name]

            lines.append(f"\n{'='*60}")
            lines.append(f"  Task: {task_name}")
            lines.append(f"{'='*60}")
            lines.append(
                classification_report(
                    y_true,
                    y_pred,
                    target_names=class_names,
                    zero_division=0,
                )
            )

            # Confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            lines.append("Confusion Matrix:")
            lines.append(str(cm))
            lines.append("")

        report = "\n".join(lines)
        return report

    def compute_per_class_f1(
        self,
        targets: Dict[str, List[int]],
        predictions: Dict[str, List[int]],
    ) -> Dict[str, Dict[str, float]]:
        """Per-class F1 scores for each task."""
        results = {}
        for task_name in ["vuln_type", "severity", "cwe"]:
            y_true = np.array(targets[task_name])
            y_pred = np.array(predictions[task_name])
            class_names = self.task_names[task_name]

            per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
            results[task_name] = {
                name: float(score) for name, score in zip(class_names, per_class)
            }
        return results
