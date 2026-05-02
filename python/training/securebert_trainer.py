"""
SecureBERT Trainer
==================
Trainer specifically for SecureBERT models.

SecureBERT uses the same optimization strategy as BERT:
    - Discriminative learning rates
    - Lower layers preserve security-domain knowledge
    - Task heads adapt quickly
    - OneCycleLR scheduler
"""

from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from training.base_trainer import BaseTrainer


class SecureBERTTrainer(BaseTrainer):
    """Trainer for SecureBERT models with discriminative learning rates."""

    def _build_optimizer(self):
        """
        Build AdamW optimizer with discriminative learning rates for SecureBERT.
        
        Same strategy as BERT:
            - Bottom layers: smaller LR (preserve security-domain pretraining)
            - Top layers: higher LR
            - Task heads: 10× base LR
        
        Returns:
            AdamW optimizer with layer-wise learning rates
        """
        securebert_lr = self.config.securebert.learning_rate  # Default: 2e-5
        cfg = self.config.training

        # Get layer groups from SecureBERT encoder
        groups = self.model.encoder.get_layer_groups()
        
        # Build parameter groups
        param_groups = []
        for g in groups:
            param_groups.append({
                "params": g["params"],
                "lr": securebert_lr * g["lr_scale"],
            })
        
        # Task heads get higher LR
        for head in [
            self.model.vuln_type_head,
            self.model.severity_head,
            self.model.cwe_head,
        ]:
            param_groups.append({
                "params": list(head.parameters()),
                "lr": securebert_lr * 10,
            })
        
        return AdamW(param_groups, weight_decay=cfg.weight_decay)

    def _build_scheduler(self, total_steps: int):
        """
        Build OneCycleLR scheduler for SecureBERT.
        
        Same as BERT: gentler peak for pretrained model.
        
        Args:
            total_steps (int): Total training steps.
        
        Returns:
            OneCycleLR scheduler
        """
        securebert_lr = self.config.securebert.learning_rate
        return OneCycleLR(
            self.optimizer,
            max_lr=securebert_lr * 1.5,
            total_steps=total_steps,
            pct_start=0.1,
            anneal_strategy="linear",
        )
