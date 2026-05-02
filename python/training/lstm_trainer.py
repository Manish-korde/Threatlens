"""
LSTM Trainer
============
Trainer specifically for LSTM models.

LSTM training is similar to CNN:
    - Single learning rate for all parameters
    - OneCycleLR scheduler with warmup
    - AdamW optimizer with weight decay
    
The main difference from CNN is that LSTM is slower to train
due to sequential processing, but the optimization strategy is the same.
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class LSTMTrainer(BaseTrainer):
    """Trainer for LSTM models."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer for LSTM.
        
        LSTM uses a single learning rate for all parameters.
        Same as CNN optimizer.
        
        Returns:
            AdamW optimizer
        """
        cfg = self.config.training
        return AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,        # Default: 1e-3
            weight_decay=cfg.weight_decay,
        )

    def _build_scheduler(self, total_steps: int):
        """
        Build OneCycleLR scheduler for LSTM.
        
        Same scheduler as CNN.
        OneCycleLR helps LSTM converge despite sequential bottleneck.
        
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
