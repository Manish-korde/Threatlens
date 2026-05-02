"""
Trainer Factory
===============
Factory function to create the appropriate trainer for each model type.

This simplifies main.py — instead of if/else logic to pick trainers,
just call get_trainer(model_type) and get the right one.
"""

from typing import Dict, Optional

import torch

from config import Config
from models.multitask import MultiTaskModel
from training.base_trainer import BaseTrainer
from training.cnn_trainer import CNNTrainer
from training.lstm_trainer import LSTMTrainer
from training.gru_trainer import GRUTrainer
from training.bert_trainer import BERTTrainer
from training.securebert_trainer import SecureBERTTrainer
from training.rcnn_trainer import RCNNTrainer
from training.textgcn_trainer import TextGCNTrainer


def get_trainer(
    model: MultiTaskModel,
    config: Config,
    device: torch.device,
    class_weights: Optional[Dict[str, torch.Tensor]] = None,
    checkpoint_name: str = "best_model.pt",
) -> BaseTrainer:
    """
    Factory function to create the appropriate trainer for a model.
    
    Args:
        model (MultiTaskModel): The model to train.
        config (Config): Global configuration.
        device (torch.device): Training device (cuda/cpu).
        class_weights (Dict, optional): Per-task class weights.
        checkpoint_name (str): Checkpoint filename.
    
    Returns:
        BaseTrainer: The appropriate trainer instance for this model type.
    
    Raises:
        ValueError: If model type is unknown.
    
    Example:
        model = MultiTaskModel(config, "cnn", vocab_size)
        trainer = get_trainer(model, config, device)
        trainer.fit(train_loader, val_loader)
    """
    model_type = model.encoder_type.lower()
    
    # Map model types to trainer classes
    trainer_map = {
        "cnn": CNNTrainer,
        "lstm": LSTMTrainer,
        "gru": GRUTrainer,
        "bert": BERTTrainer,
        "securebert": SecureBERTTrainer,
        "rcnn": RCNNTrainer,
        "textgcn": TextGCNTrainer,
    }
    
    if model_type not in trainer_map:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported: {list(trainer_map.keys())}"
        )
    
    # Instantiate the appropriate trainer
    trainer_class = trainer_map[model_type]
    return trainer_class(
        model=model,
        config=config,
        device=device,
        class_weights=class_weights,
        checkpoint_name=checkpoint_name,
    )
