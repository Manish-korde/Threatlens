"""
Training pipeline for the multi-task vulnerability classifier.

Handles:
  - Optimiser setup (Adam + weight decay, discriminative LR for BERT)
  - Learning rate scheduling (linear warmup + decay)
  - Gradient clipping
  - Early stopping on validation macro-F1
  - Model checkpointing
"""

import logging
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from config import Config
from models.multitask import MultiTaskModel
from training.evaluate import Evaluator

logger = logging.getLogger(__name__)


class Trainer:
    """Trains a MultiTaskModel and manages checkpoints."""

    def __init__(
        self,
        model: MultiTaskModel,
        config: Config,
        device: torch.device,
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        checkpoint_name: str = "best_model.pt",
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.class_weights = class_weights
        self.checkpoint_name = checkpoint_name
        self.evaluator = Evaluator(config)

        # Build optimiser
        self.optimizer = self._build_optimizer()
        self.scheduler = None  # set during fit()

        # Early stopping state
        self.best_val_f1 = 0.0
        self.patience_counter = 0

        os.makedirs(config.training.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Optimiser
    # ------------------------------------------------------------------ #

    def _build_optimizer(self) -> AdamW:
        """Build AdamW optimiser with optional discriminative LR for BERT."""
        cfg = self.config.training

        if self.model.encoder_type == "bert":
            bert_lr = self.config.bert.learning_rate
            groups = self.model.encoder.get_layer_groups()
            param_groups = []
            for g in groups:
                param_groups.append({
                    "params": g["params"],
                    "lr": bert_lr * g["lr_scale"],
                })
            # Task heads at full LR
            for head in [
                self.model.vuln_type_head,
                self.model.severity_head,
                self.model.cwe_head,
            ]:
                param_groups.append({
                    "params": list(head.parameters()),
                    "lr": bert_lr * 10,  # heads get higher LR
                })
            return AdamW(param_groups, weight_decay=cfg.weight_decay)
        else:
            return AdamW(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )

    # ------------------------------------------------------------------ #
    #  Single epoch
    # ------------------------------------------------------------------ #

    def _train_epoch(self, loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """Run one training epoch. Returns (avg_loss, task_losses)."""
        self.model.train()
        total_loss = 0.0
        task_losses_sum = {"vuln_type": 0.0, "severity": 0.0, "cwe": 0.0}
        n_batches = 0

        for batch in loader:
            # Move to device
            input_ids = batch["input_ids"].to(self.device)
            targets = {
                "vuln_type": batch["vuln_type"].to(self.device),
                "severity": batch["severity"].to(self.device),
                "cwe": batch["cwe"].to(self.device),
            }
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            # Forward
            logits = self.model(input_ids, attention_mask)
            loss, task_loss_dict = self.model.compute_loss(
                logits, targets, self.class_weights
            )

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.training.gradient_clip
            )
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.item()
            for k in task_losses_sum:
                task_losses_sum[k] += task_loss_dict[k]
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        avg_tasks = {k: v / max(n_batches, 1) for k, v in task_losses_sum.items()}
        return avg_loss, avg_tasks

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Tuple[float, Dict[str, float], Dict]:
        """Run validation. Returns (avg_loss, task_losses, metrics_dict)."""
        self.model.eval()
        total_loss = 0.0
        task_losses_sum = {"vuln_type": 0.0, "severity": 0.0, "cwe": 0.0}
        n_batches = 0

        all_preds = {"vuln_type": [], "severity": [], "cwe": []}
        all_targets = {"vuln_type": [], "severity": [], "cwe": []}

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            targets = {
                "vuln_type": batch["vuln_type"].to(self.device),
                "severity": batch["severity"].to(self.device),
                "cwe": batch["cwe"].to(self.device),
            }
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            logits = self.model(input_ids, attention_mask)
            loss, task_loss_dict = self.model.compute_loss(
                logits, targets, self.class_weights
            )

            total_loss += loss.item()
            for k in task_losses_sum:
                task_losses_sum[k] += task_loss_dict[k]
            n_batches += 1

            for task_name in all_preds:
                preds = logits[task_name].argmax(dim=1).cpu().numpy()
                all_preds[task_name].extend(preds)
                all_targets[task_name].extend(targets[task_name].cpu().numpy())

        avg_loss = total_loss / max(n_batches, 1)
        avg_tasks = {k: v / max(n_batches, 1) for k, v in task_losses_sum.items()}

        # Compute metrics
        metrics = self.evaluator.compute_metrics(all_targets, all_preds)
        return avg_loss, avg_tasks, metrics

    # ------------------------------------------------------------------ #
    #  Full training loop
    # ------------------------------------------------------------------ #

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict:
        """
        Train the model for up to `epochs` epochs with early stopping.

        Returns:
            Dictionary of training history.
        """
        cfg = self.config.training
        total_steps = len(train_loader) * cfg.epochs

        # Learning rate scheduler
        base_lr = (
            self.config.bert.learning_rate
            if self.model.encoder_type == "bert"
            else cfg.learning_rate
        )
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=base_lr * 2,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="linear",
        )

        history = {
            "train_loss": [], "val_loss": [],
            "val_vuln_f1": [], "val_sev_f1": [], "val_cwe_f1": [],
            "val_avg_f1": [],
        }

        logger.info(f"Starting training for {cfg.epochs} epochs on {self.device}")
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()

            train_loss, train_tasks = self._train_epoch(train_loader)
            val_loss, val_tasks, metrics = self._validate(val_loader)

            avg_f1 = np.mean([
                metrics["vuln_type"]["macro_f1"],
                metrics["severity"]["macro_f1"],
                metrics["cwe"]["macro_f1"],
            ])

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_vuln_f1"].append(metrics["vuln_type"]["macro_f1"])
            history["val_sev_f1"].append(metrics["severity"]["macro_f1"])
            history["val_cwe_f1"].append(metrics["cwe"]["macro_f1"])
            history["val_avg_f1"].append(avg_f1)

            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch}/{cfg.epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"vuln_f1={metrics['vuln_type']['macro_f1']:.4f}  "
                f"sev_f1={metrics['severity']['macro_f1']:.4f}  "
                f"cwe_f1={metrics['cwe']['macro_f1']:.4f}  "
                f"avg_f1={avg_f1:.4f}  "
                f"({elapsed:.1f}s)"
            )

            # Checkpoint & early stopping
            if avg_f1 > self.best_val_f1:
                self.best_val_f1 = avg_f1
                self.patience_counter = 0
                self._save_checkpoint(self.checkpoint_name)
                logger.info(f"  -> New best model (avg_f1={avg_f1:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= cfg.patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        # Save final model
        final_name = self.checkpoint_name.replace("best_", "final_") if "best_" in self.checkpoint_name else "final_model.pt"
        self._save_checkpoint(final_name)
        return history

    # ------------------------------------------------------------------ #
    #  Checkpoint
    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, filename: str) -> None:
        path = os.path.join(self.config.training.checkpoint_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "encoder_type": self.model.encoder_type,
            "config": self.config,
            "best_val_f1": self.best_val_f1,
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, filename: str = "best_model.pt") -> None:
        path = os.path.join(self.config.training.checkpoint_dir, filename)
        # weights_only=False: our checkpoint embeds the Config dataclass,
        # which PyTorch 2.6's safe loader refuses by default. These files
        # are written by this same trainer, so full unpickling is safe.
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.best_val_f1 = checkpoint.get("best_val_f1", 0.0)
        logger.info(f"Checkpoint loaded: {path}")
