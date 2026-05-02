"""
TextGCN Trainer
===============
Trainer specifically for TextGCN (Graph Convolutional Network) models.

TextGCN uses graph convolutions but the optimization is standard:
    - Single learning rate
    - OneCycleLR scheduler
    - AdamW optimizer
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class TextGCNTrainer(BaseTrainer):
    """Trainer for TextGCN models."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer for TextGCN.
        
        TextGCN uses graph convolutions, but optimization is standard.
        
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
        Build OneCycleLR scheduler for TextGCN.
        
        Same scheduler as other models.
        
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
