"""
Trainer
=======
Runs the training loop for the MultiTaskModel.

What it does each epoch:
  1. _train_epoch  — forward pass → compute loss → backprop → update weights
  2. _validate     — forward pass on val set → compute F1 (no weight updates)
  3. Checkpoint    — save model if val avg_F1 improved
  4. Early stop    — stop if no improvement for `patience` epochs

Optimiser: AdamW
  - CNN/LSTM: single learning rate for all parameters
  - BERT: discriminative LR — lower layers get smaller LR (see bert_model.py)

Scheduler: OneCycleLR
  - Linearly warms up LR for the first 10% of steps, then decays
  - Helps the model converge faster and more stably than a fixed LR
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
        self.class_weights = class_weights   # per-task tensors for weighted cross-entropy
        self.checkpoint_name = checkpoint_name
        self.evaluator = Evaluator(config)

        self.optimizer = self._build_optimizer()
        self.scheduler = None  # created in fit() once we know total_steps

        # Early stopping state
        self.best_val_f1 = 0.0
        self.patience_counter = 0

        os.makedirs(config.training.checkpoint_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Optimiser setup
    # ------------------------------------------------------------------ #

    def _build_optimizer(self) -> AdamW:
        """
        Build AdamW optimiser.

        For BERT: discriminative learning rates — each layer group gets a
        different LR (lower layers = smaller LR). Task heads get 10× the
        BERT base LR so they adapt quickly to our specific classes.

        For CNN/LSTM: single LR for all parameters.
        """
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
            # Task heads (3 classification heads) get a higher LR than the encoder
            for head in [
                self.model.vuln_type_head,
                self.model.severity_head,
                self.model.cwe_head,
            ]:
                param_groups.append({
                    "params": list(head.parameters()),
                    "lr": bert_lr * 10,
                })
            return AdamW(param_groups, weight_decay=cfg.weight_decay)
        else:
            return AdamW(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )

    # ------------------------------------------------------------------ #
    #  Single training epoch
    # ------------------------------------------------------------------ #

    def _train_epoch(self, loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """
        One full pass through the training data.

        For each batch:
          1. Move input_ids and labels to GPU/CPU
          2. Forward pass through encoder + 3 heads → logits
          3. Compute weighted multi-task loss (sum of 3 cross-entropies)
          4. Backprop: compute gradients
          5. Clip gradients (prevents exploding gradients in LSTM)
          6. Update weights with AdamW
          7. Step the LR scheduler

        Returns average loss across all batches.
        """
        self.model.train()
        total_loss = 0.0
        task_losses_sum = {"vuln_type": 0.0, "severity": 0.0, "cwe": 0.0}
        n_batches = 0

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            targets = {
                "vuln_type": batch["vuln_type"].to(self.device),
                "severity":  batch["severity"].to(self.device),
                "cwe":       batch["cwe"].to(self.device),
            }
            # attention_mask only present for BERT batches
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            # Forward: encoder → 3 heads → dict of logits
            logits = self.model(input_ids, attention_mask)

            # Loss: weighted sum of cross-entropy for each task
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

    # ------------------------------------------------------------------ #
    #  Validation
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Tuple[float, Dict[str, float], Dict]:
        """
        Evaluate on the validation set.

        Same forward pass as training but:
          - model.eval() disables dropout
          - torch.no_grad() skips gradient computation (faster, less memory)
          - We collect all predictions and compute macro-F1 per task

        The average of the 3 macro-F1 scores is used for early stopping.
        """
        self.model.eval()
        total_loss = 0.0
        task_losses_sum = {"vuln_type": 0.0, "severity": 0.0, "cwe": 0.0}
        n_batches = 0

        all_preds   = {"vuln_type": [], "severity": [], "cwe": []}
        all_targets = {"vuln_type": [], "severity": [], "cwe": []}

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            targets = {
                "vuln_type": batch["vuln_type"].to(self.device),
                "severity":  batch["severity"].to(self.device),
                "cwe":       batch["cwe"].to(self.device),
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

            # argmax over class dimension → predicted class id
            for task_name in all_preds:
                preds = logits[task_name].argmax(dim=1).cpu().numpy()
                all_preds[task_name].extend(preds)
                all_targets[task_name].extend(targets[task_name].cpu().numpy())

        avg_loss  = total_loss / max(n_batches, 1)
        avg_tasks = {k: v / max(n_batches, 1) for k, v in task_losses_sum.items()}
        metrics   = self.evaluator.compute_metrics(all_targets, all_preds)
        return avg_loss, avg_tasks, metrics

    # ------------------------------------------------------------------ #
    #  Main training loop
    # ------------------------------------------------------------------ #

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        """
        Train for up to `epochs` epochs with early stopping.

        Early stopping: if val avg_F1 doesn't improve for `patience` epochs,
        training stops. The best checkpoint is already saved on disk.

        After training finishes (early stop or max epochs), a final_*.pt
        checkpoint is also saved so we can distinguish "last trained" from
        "best validation" if needed.
        """
        cfg = self.config.training
        total_steps = len(train_loader) * cfg.epochs

        # OneCycleLR: warm up for 10% of steps, then linearly decay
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

            train_loss, _ = self._train_epoch(train_loader)
            val_loss, _, metrics = self._validate(val_loader)

            # Average macro-F1 across all 3 tasks — our single early-stopping metric
            avg_f1 = float(np.mean([
                metrics["vuln_type"]["macro_f1"],
                metrics["severity"]["macro_f1"],
                metrics["cwe"]["macro_f1"],
            ]))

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
                f"avg_f1={avg_f1:.4f}  ({elapsed:.1f}s)"
            )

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

        # Save a final snapshot (separate from the best checkpoint)
        final_name = (
            self.checkpoint_name.replace("best_", "final_")
            if "best_" in self.checkpoint_name
            else "final_model.pt"
        )
        self._save_checkpoint(final_name)
        return history

    # ------------------------------------------------------------------ #
    #  Checkpoint helpers
    # ------------------------------------------------------------------ #

    def _save_checkpoint(self, filename: str) -> None:
        """
        Save model weights + metadata to checkpoints/<filename>.

        The checkpoint dict contains:
          model_state_dict — all learnable weights
          encoder_type     — "cnn" / "lstm" / "bert" (needed to rebuild the model)
          config           — full Config so the API can reconstruct the model
          best_val_f1      — for reference / resuming
        """
        path = os.path.join(self.config.training.checkpoint_dir, filename)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "encoder_type":     self.model.encoder_type,
            "config":           self.config,
            "best_val_f1":      self.best_val_f1,
        }, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, filename: str = "best_model.pt") -> None:
        """
        Load weights from a checkpoint file back into self.model.
        Called after training to evaluate on the test set using the best weights.

        weights_only=False: our checkpoint embeds the Config dataclass which
        PyTorch 2.6's safe loader refuses. These files are written by this
        same trainer so full unpickling is safe.
        """
        path = os.path.join(self.config.training.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.best_val_f1 = checkpoint.get("best_val_f1", 0.0)
        logger.info(f"Checkpoint loaded: {path}")
