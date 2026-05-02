"""
Base Trainer
============
Abstract base class containing common training logic shared by all models.

All model-specific trainers (CNNTrainer, LSTMTrainer, etc.) inherit from this
and only override the parts that differ (optimizer setup, learning rate scheduling).

This design follows the DRY (Don't Repeat Yourself) principle and makes the
codebase easier to maintain.
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import Config
from models.multitask import MultiTaskModel
from training.evaluate import Evaluator

logger = logging.getLogger(__name__)


class BaseTrainer(ABC):
    """
    Abstract base trainer with common training loop logic.
    
    Subclasses must implement:
        - _build_optimizer() — model-specific optimizer setup
        - _build_scheduler() — model-specific LR scheduling
    """

    def __init__(
        self,
        model: MultiTaskModel,
        config: Config,
        device: torch.device,
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        checkpoint_name: str = "best_model.pt",
    ):
        """
        Initialize base trainer.
        
        Args:
            model (MultiTaskModel): The multi-task model to train.
                                   Contains encoder + 3 classification heads.
                                   
            config (Config): Global configuration object with all hyperparameters.
            
            device (torch.device): Device to train on (cuda or cpu).
            
            class_weights (Dict[str, torch.Tensor], optional): Per-task class weights.
                                                               Used to handle class imbalance.
                                                               Format: {"vuln_type": tensor, ...}
                                                               
            checkpoint_name (str): Filename for saving best model.
                                  Example: "best_cnn.pt", "best_lstm.pt"
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.class_weights = class_weights
        self.checkpoint_name = checkpoint_name
        self.evaluator = Evaluator(config)

        # Will be set by subclasses
        self.optimizer = None
        self.scheduler = None

        # Early stopping state
        self.best_val_f1 = 0.0
        self.patience_counter = 0

        os.makedirs(config.training.checkpoint_dir, exist_ok=True)

    @abstractmethod
    def _build_optimizer(self):
        """
        Build optimizer for this specific model type.
        
        Must be implemented by subclasses.
        Different models need different optimizers:
            - CNN/LSTM/GRU: Simple AdamW with single LR
            - BERT/SecureBERT: Discriminative LR (different rates per layer)
        """
        pass

    @abstractmethod
    def _build_scheduler(self, total_steps: int):
        """
        Build learning rate scheduler.
        
        Must be implemented by subclasses.
        
        Args:
            total_steps (int): Total number of training steps.
                              = len(train_loader) * num_epochs
        """
        pass

    def _train_epoch(self, loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """
        One full pass through the training data.
        
        For each batch:
          1. Move data to device (GPU/CPU)
          2. Forward pass → logits
          3. Compute multi-task loss
          4. Backprop → gradients
          5. Clip gradients (prevent explosion)
          6. Update weights
          7. Step LR scheduler
        
        Args:
            loader (DataLoader): Training data loader.
        
        Returns:
            Tuple[float, Dict[str, float]]:
                - Average total loss across all batches
                - Per-task loss breakdown {"vuln_type": loss, ...}
        """
        self.model.train()
        total_loss = 0.0
        task_losses_sum = {"vuln_type": 0.0, "severity": 0.0, "cwe": 0.0}
        n_batches = 0

        for batch in loader:
            # Move data to device
            input_ids = batch["input_ids"].to(self.device)
            targets = {
                "vuln_type": batch["vuln_type"].to(self.device),
                "severity":  batch["severity"].to(self.device),
                "cwe":       batch["cwe"].to(self.device),
            }
            
            # Attention mask only for BERT/SecureBERT
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            # Forward pass
            logits = self.model(input_ids, attention_mask)

            # Compute loss
            loss, task_loss_dict = self.model.compute_loss(
                logits, targets, self.class_weights
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.training.gradient_clip
            )
            
            # Update weights
            self.optimizer.step()
            
            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()

            # Accumulate losses for logging
            total_loss += loss.item()
            for k in task_losses_sum:
                task_losses_sum[k] += task_loss_dict[k]
            n_batches += 1

        # Compute averages
        avg_loss = total_loss / max(n_batches, 1)
        avg_tasks = {k: v / max(n_batches, 1) for k, v in task_losses_sum.items()}
        return avg_loss, avg_tasks

    @torch.no_grad()
    def _validate(self, loader: DataLoader) -> Tuple[float, Dict[str, float], Dict]:
        """
        Evaluate on validation set.
        
        Same as training but:
            - model.eval() disables dropout
            - torch.no_grad() skips gradient computation
            - Collect predictions for F1 computation
        
        Args:
            loader (DataLoader): Validation data loader.
        
        Returns:
            Tuple[float, Dict[str, float], Dict]:
                - Average validation loss
                - Per-task loss breakdown
                - Metrics dict with accuracy, F1, precision, recall per task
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

            # Collect predictions
            for task_name in all_preds:
                preds = logits[task_name].argmax(dim=1).cpu().numpy()
                all_preds[task_name].extend(preds)
                all_targets[task_name].extend(targets[task_name].cpu().numpy())

        avg_loss  = total_loss / max(n_batches, 1)
        avg_tasks = {k: v / max(n_batches, 1) for k, v in task_losses_sum.items()}
        metrics   = self.evaluator.compute_metrics(all_targets, all_preds)
        return avg_loss, avg_tasks, metrics

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict:
        """
        Main training loop with early stopping.
        
        Process:
            1. Build optimizer and scheduler
            2. For each epoch:
                - Train on training set
                - Validate on validation set
                - Save checkpoint if validation improved
                - Early stop if no improvement for patience epochs
            3. Save final checkpoint
        
        Args:
            train_loader (DataLoader): Training data.
            val_loader (DataLoader): Validation data.
        
        Returns:
            Dict: Training history with losses and metrics per epoch.
        """
        cfg = self.config.training
        total_steps = len(train_loader) * cfg.epochs

        # Build optimizer and scheduler (model-specific)
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler(total_steps)

        history = {
            "train_loss": [], "val_loss": [],
            "val_vuln_f1": [], "val_sev_f1": [], "val_cwe_f1": [],
            "val_avg_f1": [],
        }

        logger.info(f"Starting training for {cfg.epochs} epochs on {self.device}")
        
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()

            # Train and validate
            train_loss, _ = self._train_epoch(train_loader)
            val_loss, _, metrics = self._validate(val_loader)

            # Compute average F1 across all 3 tasks (early stopping metric)
            avg_f1 = float(np.mean([
                metrics["vuln_type"]["macro_f1"],
                metrics["severity"]["macro_f1"],
                metrics["cwe"]["macro_f1"],
            ]))

            # Record history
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

            # Checkpoint if improved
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

        # Save final checkpoint
        final_name = (
            self.checkpoint_name.replace("best_", "final_")
            if "best_" in self.checkpoint_name
            else "final_model.pt"
        )
        self._save_checkpoint(final_name)
        return history

    def _save_checkpoint(self, filename: str) -> None:
        """
        Save model checkpoint to disk.
        
        Args:
            filename (str): Checkpoint filename (e.g., "best_cnn.pt").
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
        Load model weights from checkpoint.
        
        Args:
            filename (str): Checkpoint filename to load.
        """
        path = os.path.join(self.config.training.checkpoint_dir, filename)
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.best_val_f1 = checkpoint.get("best_val_f1", 0.0)
        logger.info(f"Checkpoint loaded: {path}")
