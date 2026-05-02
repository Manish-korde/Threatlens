"""
Tokenizer Utilities
===================
Helper functions for loading model-specific tokenizers.

Different models use different tokenizers:
    - CNN, LSTM, GRU, RCNN, TextGCN: Use custom vocabulary (no tokenizer needed)
    - BERT: Uses BertTokenizer from HuggingFace
    - SecureBERT: Uses SecureBERT tokenizer from HuggingFace

This module centralizes tokenizer loading to avoid duplication across
main.py, api/app.py, and other files.
"""

from typing import Optional
from config import Config


def get_tokenizer(model_type: str, config: Config):
    """
    Get the appropriate tokenizer for a model type.
    
    Args:
        model_type (str): Model type identifier.
                         Options: "cnn", "lstm", "gru", "bert", "securebert", "rcnn", "textgcn"
                         
        config (Config): Global configuration object containing model-specific settings.
    
    Returns:
        Tokenizer instance for transformer models (BERT, SecureBERT).
        None for non-transformer models (CNN, LSTM, GRU, RCNN, TextGCN).
    
    Examples:
        # For BERT
        tokenizer = get_tokenizer("bert", config)
        encoding = tokenizer("SQL injection", max_length=128, padding="max_length")
        
        # For CNN (returns None)
        tokenizer = get_tokenizer("cnn", config)
        # tokenizer is None, use preprocessor.encode_text() instead
    
    Notes:
        - Transformer models (BERT, SecureBERT) need tokenizers for WordPiece encoding
        - Non-transformer models use the custom vocabulary from TextPreprocessor
        - This function lazy-loads transformers library only when needed
    """
    model_type = model_type.lower()
    
    if model_type == "bert":
        # BERT uses standard HuggingFace BertTokenizer
        from transformers import BertTokenizer
        return BertTokenizer.from_pretrained(config.bert.model_name)
    
    elif model_type == "securebert":
        # SecureBERT uses its own tokenizer (security-domain vocabulary)
        from models.securebert_model import get_securebert_tokenizer
        return get_securebert_tokenizer(config.securebert.model_name)
    
    # CNN, LSTM, GRU, RCNN, TextGCN don't use HuggingFace tokenizers
    # They use the custom vocabulary from TextPreprocessor
    return None


def needs_tokenizer(model_type: str) -> bool:
    """
    Check if a model type requires a HuggingFace tokenizer.
    
    Args:
        model_type (str): Model type identifier.
    
    Returns:
        bool: True if model needs a tokenizer, False otherwise.
    
    Example:
        if needs_tokenizer("bert"):
            tokenizer = get_tokenizer("bert", config)
        else:
            # Use preprocessor instead
            pass
    """
    return model_type.lower() in ("bert", "securebert")
