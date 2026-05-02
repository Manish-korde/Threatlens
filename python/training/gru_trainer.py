"""
GRU Trainer
===========
Trainer specifically for GRU models.

GRU training is identical to LSTM:
    - Single learning rate
    - OneCycleLR scheduler
    - AdamW optimizer
    
GRU is faster than LSTM but uses the same optimization strategy.
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class GRUTrainer(BaseTrainer):
    """Trainer for GRU models."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer for GRU.
        
        Same as LSTM optimizer.
        
        Returns:
            AdamW optimizer
        """
        cfg = self.config.training
        return AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

    def _build_scheduler(self, total_steps: int):
        """
        Build OneCycleLR scheduler for GRU.
        
        Same as LSTM scheduler.
        
        Args:
            total_steps (int): Total training steps.
        
        Returns:
            OneCycleLR scheduler
        """
        cfg = self.config.training
        return OneCycleLR(
            self.optimizer,
            max_lr=cfg.learning_rate * 2,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="linear",
        )
