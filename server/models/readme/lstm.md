# LSTM with Attention

## Concept

Long Short-Term Memory (LSTM) networks process text sequentially, maintaining a "memory" of what they've seen. The bidirectional variant reads text both forward and backward, and attention lets the model focus on the most relevant parts.

## How It Works

1. **Embedding**: Convert words to vectors
2. **BiLSTM**: Process sequence in both directions
   - Forward LSTM reads left-to-right
   - Backward LSTM reads right-to-left
   - Outputs are concatenated
3. **Attention**: Learn which words are most important
   - Compute attention weights for each position
   - Create weighted sum of LSTM outputs
4. **Output**: Use attended representation for classification

## Mathematical Intuition

LSTM cell update:
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)  # forget gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)  # input gate
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)  # output gate
c_t = f_t * c_{t-1} + i_t * tanh(W_c · [h_{t-1}, x_t] + b_c)
h_t = o_t * tanh(c_t)
```

Attention:
```
α_t = softmax(W_a · h_t)
context = Σ(α_t * h_t)
```

## Why It Works for Text

- **Sequential understanding**: Captures word order and dependencies
- **Long-range context**: Can remember information from earlier in the text
- **Bidirectional**: Sees both past and future context
- **Attention**: Automatically identifies important words/phrases

## When to Use

- **Long documents**: Better than CNN for texts >200 words
- **Context matters**: When word order and dependencies are crucial
- **Complex patterns**: Can learn intricate relationships
- **Baseline RNN**: Standard choice before trying transformers

## Performance Characteristics

- **Speed**: ⭐⭐ (slow on CPU, 25-50 min/epoch)
- **Accuracy**: ⭐⭐⭐⭐ (strong performance)
- **Memory**: ⭐⭐⭐ (moderate)
- **Interpretability**: ⭐⭐⭐⭐ (attention weights show focus)

## Typical Results on CVE Data

- Vulnerability Type: ~78-83% accuracy
- Severity: ~88-92% accuracy
- CWE: ~68-73% accuracy

## Trade-offs

**Pros:**
- Captures sequential dependencies
- Attention provides interpretability
- Proven architecture

**Cons:**
- Slow training (sequential processing)
- More parameters than CNN
- Can be overkill for short texts

## References

- Hochreiter, S., & Schmidhuber, J. (1997). "Long Short-Term Memory"
- Bahdanau, D., et al. (2014). "Neural Machine Translation by Jointly Learning to Align and Translate"
- Zhou, P., et al. (2016). "Attention-Based Bidirectional LSTM for Text Classification"
