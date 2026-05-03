# RCNN (Recurrent Convolutional Neural Network)

## Concept

RCNN combines the best of both worlds: RNNs capture sequential context, then CNNs extract the most important features. It's a hybrid that tries to get RNN's understanding with CNN's speed.

## How It Works

1. **Embedding**: Convert words to vectors
2. **BiLSTM**: Get contextual representations
   - Each word now has context from surrounding words
3. **CNN**: Apply convolution on contextual representations
   - Extract important patterns from the enriched representations
4. **Max Pooling**: Get the most salient features
5. **Output**: Classify based on extracted features

## Mathematical Intuition

First, enrich word representations with context:
```
h_t = BiLSTM(x_t)  # contextual representation
```

Then apply CNN:
```
conv_out = ReLU(W * h + b)
feature = max_pool(conv_out)
```

The key insight: CNN operates on contextual embeddings, not raw embeddings.

## Why It Works for Text

- **Contextual n-grams**: CNN captures phrases that are context-aware
- **Best of both**: Sequential understanding + pattern extraction
- **Richer features**: Convolution on LSTM outputs is more informative
- **Balanced speed**: Faster than pure LSTM, smarter than pure CNN

## When to Use

- **Medium-length texts**: Sweet spot between CNN and LSTM
- **Complex patterns**: When simple n-grams aren't enough
- **Hybrid approach**: Want to try combining architectures
- **Experimental**: Testing if combination beats individual models

## Performance Characteristics

- **Speed**: ⭐⭐⭐ (between CNN and LSTM)
- **Accuracy**: ⭐⭐⭐⭐ (often beats both CNN and LSTM)
- **Memory**: ⭐⭐⭐ (moderate)
- **Interpretability**: ⭐⭐ (harder to interpret than pure models)

## Typical Results on CVE Data

- Vulnerability Type: ~79-84% accuracy
- Severity: ~88-92% accuracy
- CWE: ~69-74% accuracy

## Architecture Comparison

```
CNN:     Embedding → Conv → Pool → Classify
LSTM:    Embedding → LSTM → Attention → Classify
RCNN:    Embedding → LSTM → Conv → Pool → Classify
```

## Trade-offs

**Pros:**
- Often outperforms pure CNN or LSTM
- Captures both local and sequential patterns
- Good balance of speed and accuracy

**Cons:**
- More complex architecture
- Harder to tune (two components to optimize)
- May overfit on small datasets

## When RCNN Shines

- Documents with important phrases in varying contexts
- When you need better than CNN but faster than LSTM
- Ensemble member (combines well with other models)

## References

- Lai, S., et al. (2015). "Recurrent Convolutional Neural Networks for Text Classification"
- Wang, P., et al. (2016). "Semantic Clustering and Convolutional Neural Network for Short Text Categorization"
