"""
RCNN Trainer
============
Trainer specifically for RCNN (Recurrent CNN) models.

RCNN combines LSTM and CNN, but uses the same optimization as CNN/LSTM:
    - Single learning rate for all parameters
    - OneCycleLR scheduler
    - AdamW optimizer
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class RCNNTrainer(BaseTrainer):
    """Trainer for RCNN models."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer for RCNN.
        
        RCNN has both LSTM and CNN components, but we use
        a single learning rate for all parameters.
        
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
        Build OneCycleLR scheduler for RCNN.
        
        Same scheduler as CNN/LSTM.
        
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
