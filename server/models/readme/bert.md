# BERT (Bidirectional Encoder Representations from Transformers)

## Concept

BERT is a pretrained transformer model that understands language by reading text bidirectionally. It's been trained on massive amounts of text (Wikipedia + BookCorpus) and learns deep contextual representations.

## How It Works

1. **Tokenization**: Use WordPiece tokenizer (handles subwords)
2. **BERT Encoder**: 12 transformer layers (base) or 24 (large)
   - Self-attention: Every word attends to every other word
   - Feed-forward: Process attended representations
3. **[CLS] Token**: Special token whose representation captures the whole sequence
4. **Fine-tuning**: Add classification heads and train on CVE data

## Mathematical Intuition

Self-attention (core of transformers):
```
Q = W_q · X  # queries
K = W_k · X  # keys
V = W_v · X  # values

Attention(Q,K,V) = softmax(QK^T / √d_k) · V
```

Each word can attend to all other words simultaneously, capturing complex dependencies.

## Why It Works for Text

- **Pretrained knowledge**: Already understands language structure
- **Bidirectional context**: Sees full context, not just left-to-right
- **Subword tokenization**: Handles rare words and typos
- **Transfer learning**: Fine-tune on small datasets with good results
- **State-of-the-art**: Best performance on most NLP tasks

## When to Use

- **Maximum accuracy**: When performance is critical
- **Have GPU**: BERT is slow on CPU
- **Transfer learning**: Limited labeled data but want strong baseline
- **Production system**: Worth the compute for best results

## Performance Characteristics

- **Speed**: ⭐ (very slow on CPU, fast on GPU)
- **Accuracy**: ⭐⭐⭐⭐⭐ (best performance)
- **Memory**: ⭐⭐ (110M parameters)
- **Interpretability**: ⭐⭐⭐ (attention visualizations)

## Typical Results on CVE Data

- Vulnerability Type: ~82-87% accuracy
- Severity: ~90-94% accuracy
- CWE: ~72-78% accuracy

## BERT Variants

- **bert-base-uncased**: 110M params, 12 layers, good default
- **bert-large-uncased**: 340M params, 24 layers, best accuracy
- **SecureBERT**: Pretrained on security texts, better for CVEs

## Training Considerations

**CPU Training:**
- Reduce max_seq_length to 128 (from 512)
- Use smaller batch size (8-16)
- Expect 45-90 min per epoch
- Consider freezing early layers

**GPU Training:**
- Can use full 512 sequence length
- Batch size 16-32
- 2-5 min per epoch
- Fine-tune all layers

## Fine-tuning Strategy

1. **Freeze embeddings**: Train only top layers first
2. **Gradual unfreezing**: Unfreeze layers from top to bottom
3. **Low learning rate**: 2e-5 to 5e-5 (BERT is sensitive)
4. **Few epochs**: 3-5 epochs usually enough

## References

- Devlin, J., et al. (2018). "BERT: Pre-training of Deep Bidirectional Transformers"
- Liu, Y., et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach"
- Vaswani, A., et al. (2017). "Attention Is All You Need"
