# GRU (Gated Recurrent Unit)

## Concept

GRU is a simplified version of LSTM. It has fewer parameters and trains faster while maintaining similar performance. Think of it as "LSTM-lite" — same idea, less complexity.

## How It Works

1. **Embedding**: Word to vector conversion
2. **BiGRU**: Bidirectional processing with simpler gating
   - Update gate: decides how much to update hidden state
   - Reset gate: decides how much past info to forget
   - No separate cell state (unlike LSTM)
3. **Attention**: Focus on important positions
4. **Output**: Classification from attended representation

## Mathematical Intuition

GRU update (simpler than LSTM):
```
z_t = σ(W_z · [h_{t-1}, x_t])  # update gate
r_t = σ(W_r · [h_{t-1}, x_t])  # reset gate
h̃_t = tanh(W · [r_t * h_{t-1}, x_t])
h_t = (1 - z_t) * h_{t-1} + z_t * h̃_t
```

Only 2 gates vs LSTM's 3, and no separate cell state.

## Why It Works for Text

- **Efficient gating**: Captures dependencies with fewer parameters
- **Faster training**: ~20-30% faster than LSTM
- **Similar performance**: Often matches LSTM accuracy
- **Less overfitting**: Fewer parameters = better generalization on small datasets

## When to Use

- **Limited data**: Better than LSTM when training data is scarce
- **Faster iteration**: Want LSTM-like performance but quicker experiments
- **Resource constrained**: Less memory and compute than LSTM
- **Good default**: Often the best RNN choice

## Performance Characteristics

- **Speed**: ⭐⭐⭐ (faster than LSTM)
- **Accuracy**: ⭐⭐⭐⭐ (comparable to LSTM)
- **Memory**: ⭐⭐⭐⭐ (more efficient than LSTM)
- **Interpretability**: ⭐⭐⭐⭐ (attention weights)

## Typical Results on CVE Data

- Vulnerability Type: ~77-82% accuracy
- Severity: ~87-91% accuracy
- CWE: ~67-72% accuracy

## GRU vs LSTM

| Aspect | GRU | LSTM |
|--------|-----|------|
| Parameters | Fewer | More |
| Training Speed | Faster | Slower |
| Accuracy | Similar | Similar |
| Memory | Less | More |
| Complexity | Simpler | More complex |

**Rule of thumb**: Try GRU first. If it doesn't work well, then try LSTM.

## References

- Cho, K., et al. (2014). "Learning Phrase Representations using RNN Encoder-Decoder"
- Chung, J., et al. (2014). "Empirical Evaluation of Gated Recurrent Neural Networks"
- Jozefowicz, R., et al. (2015). "An Empirical Exploration of Recurrent Network Architectures"
