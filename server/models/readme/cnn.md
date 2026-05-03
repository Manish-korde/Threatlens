# CNN for Text Classification

## Concept

Convolutional Neural Networks (CNNs) were originally designed for images, but they work surprisingly well for text. Instead of sliding filters over pixels, we slide them over word embeddings to capture local patterns (n-grams).

## How It Works

1. **Embedding Layer**: Convert each word to a dense vector (e.g., 128 dimensions)
2. **Convolution**: Apply multiple filters of different sizes (2-gram, 3-gram, 4-gram)
   - A 3-gram filter captures patterns like "buffer overflow vulnerability"
   - Different filter sizes capture different phrase lengths
3. **Max Pooling**: Take the maximum activation from each filter
   - This extracts the most important feature regardless of position
4. **Concatenate**: Combine all filter outputs into a single vector

## Mathematical Intuition

For a filter of size `k`:
```
conv_output[i] = ReLU(W * embedding[i:i+k] + b)
```

Max pooling:
```
feature = max(conv_output)
```

This creates a fixed-size representation regardless of input length.

## Why It Works for Text

- **Local patterns matter**: Phrases like "SQL injection" or "remote code execution" are strong signals
- **Position invariant**: Max pooling means we detect patterns anywhere in the text
- **Fast**: Convolutions are highly parallelizable, much faster than RNNs
- **No sequential dependency**: Can process all positions simultaneously

## When to Use

- **Fast training needed**: CNN trains 5-10x faster than LSTM on CPU
- **Short to medium texts**: Works best when key phrases are important
- **Limited compute**: Fewer parameters than LSTM/BERT
- **Baseline model**: Good starting point before trying complex models

## Performance Characteristics

- **Speed**: ⭐⭐⭐⭐⭐ (fastest)
- **Accuracy**: ⭐⭐⭐ (good for most tasks)
- **Memory**: ⭐⭐⭐⭐ (efficient)
- **Interpretability**: ⭐⭐⭐ (can visualize filter activations)

## Typical Results on CVE Data

- Vulnerability Type: ~75-80% accuracy
- Severity: ~85-90% accuracy
- CWE: ~65-70% accuracy

## References

- Kim, Y. (2014). "Convolutional Neural Networks for Sentence Classification"
- Zhang, Y., & Wallace, B. (2015). "A Sensitivity Analysis of CNNs for Sentence Classification"
