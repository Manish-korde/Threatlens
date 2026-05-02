"""
BERT Trainer
============
Trainer specifically for BERT models.

BERT requires special optimization:
    - Discriminative learning rates (different LR per layer)
    - Lower layers get smaller LR (preserve pretrained knowledge)
    - Task heads get higher LR (adapt quickly to our task)
    - OneCycleLR scheduler
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class BERTTrainer(BaseTrainer):
    """Trainer for BERT models with discriminative learning rates."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer with discriminative learning rates for BERT.
        
        BERT has 12 layers. We use different learning rates:
            - Bottom layers (0-3): 0.5× base LR (preserve pretrained features)
            - Middle layers (4-7): 0.75× base LR
            - Top layers (8-11): 1.0× base LR
            - Task heads: 10× base LR (learn task-specific features quickly)
        
        This is called "discriminative fine-tuning" and prevents
        catastrophic forgetting of pretrained knowledge.
        
        Returns:
            AdamW optimizer with layer-wise learning rates
        """
        bert_lr = self.config.bert.learning_rate  # Default: 2e-5
        cfg = self.config.training

        # Get layer groups from BERT encoder
        groups = self.model.encoder.get_layer_groups()
        
        # Build parameter groups with different LRs
        param_groups = []
        for g in groups:
            param_groups.append({
                "params": g["params"],
                "lr": bert_lr * g["lr_scale"],  # lr_scale varies by layer depth
            })
        
        # Task heads get much higher LR
        for head in [
            self.model.vuln_type_head,
            self.model.severity_head,
            self.model.cwe_head,
        ]:
            param_groups.append({
                "params": list(head.parameters()),
                "lr": bert_lr * 10,  # 10× base LR for heads
            })
        
        return AdamW(param_groups, weight_decay=cfg.weight_decay)

    def _build_scheduler(self, total_steps: int):
        """
        Build OneCycleLR scheduler for BERT.
        
        BERT uses a smaller max_lr multiplier (1.5× instead of 2×)
        because BERT is already pretrained and needs gentler fine-tuning.
        
        Args:
            total_steps (int): Total training steps.
        
        Returns:
            OneCycleLR scheduler
        """
        bert_lr = self.config.bert.learning_rate
        return OneCycleLR(
            self.optimizer,
            max_lr=bert_lr * 1.5,  # Gentler peak for pretrained model
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="linear",
        )
