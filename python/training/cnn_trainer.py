"""
CNN Trainer
===========
Trainer specifically for CNN models.

CNN training is straightforward:
    - Single learning rate for all parameters
    - OneCycleLR scheduler with warmup
    - AdamW optimizer with weight decay
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class CNNTrainer(BaseTrainer):
    """Trainer for CNN models."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer for CNN.
        
        CNN uses a single learning rate for all parameters.
        No special layer-wise learning rates needed.
        
        Returns:
            AdamW optimizer
        """
        cfg = self.config.training
        return AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,        # Default: 1e-3
            weight_decay=cfg.weight_decay,  # L2 regularization
        )

    def _build_scheduler(self, total_steps: int):
        """
        Build OneCycleLR scheduler for CNN.
        
        OneCycleLR:
            - Warms up LR for first 10% of training
            - Peaks at 2× base LR
            - Linearly decays to near-zero
        
        This helps CNN converge faster and more stably.
        
        Args:
            total_steps (int): Total training steps (batches × epochs).
        
        Returns:
            OneCycleLR scheduler
        """
        cfg = self.config.training
        return OneCycleLR(
            self.optimizer,
            max_lr=cfg.learning_rate * 2,  # Peak at 2× base LR
            total_steps=total_steps,
            pct_start=0.1,                 # Warmup for 10% of steps
            anneal_strategy="linear",      # Linear decay after peak
        )
