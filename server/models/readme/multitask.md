# Multi-Task Learning

## Concept

Instead of training three separate models (one for type, one for severity, one for CWE), we train **one model with three heads**. The encoder learns a shared representation that's useful for all three tasks.

## Architecture

```
                    ┌─────────────────┐
                    │  CVE Description │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │     Encoder      │
                    │  (CNN/LSTM/BERT) │
                    └────────┬─────────┘
                             │
                    Shared Representation
                             │
              ┌──────────────┼──────────────┐
              │              │              │
         ┌────▼────┐    ┌────▼────┐   ┌────▼────┐
         │  Type   │    │Severity │   │   CWE   │
         │  Head   │    │  Head   │   │  Head   │
         └────┬────┘    └────┬────┘   └────┬────┘
              │              │              │
         Type Pred      Severity Pred   CWE Pred
```

## How It Works

1. **Shared Encoder**: One encoder processes the text
2. **Task-Specific Heads**: Three small networks, one per task
3. **Joint Training**: All tasks trained simultaneously
4. **Combined Loss**: Sum of three cross-entropy losses

## Mathematical Intuition

```
h = Encoder(text)                    # shared representation

logits_type = Head_type(h)           # task-specific predictions
logits_severity = Head_severity(h)
logits_cwe = Head_cwe(h)

loss = loss_type + loss_severity + loss_cwe  # combined loss
```

Gradients from all three tasks flow back to the encoder.

## Why Multi-Task Learning Works

**1. Shared Representations**
- Type and severity are related (buffer overflows are often high severity)
- Learning one task helps learn the others
- Encoder learns more general features

**2. Regularization Effect**
- Training on multiple tasks prevents overfitting
- Model can't memorize task-specific noise
- Better generalization

**3. Efficiency**
- One model instead of three
- Shared computation (encoder runs once)
- Faster inference

**4. Data Efficiency**
- Tasks with more data help tasks with less data
- Shared encoder benefits from all labels

## When Multi-Task Helps

- **Related tasks**: Tasks share underlying structure
- **Limited data**: Some tasks have fewer examples
- **Shared features**: Same input features predict all tasks
- **Efficiency needed**: Want one model for multiple predictions

## When It Might Not Help

- **Unrelated tasks**: Tasks need very different features
- **Conflicting objectives**: One task hurts another
- **Imbalanced tasks**: One task dominates the loss

## Training Considerations

**Loss Weighting**:
```python
loss = w1 * loss_type + w2 * loss_severity + w3 * loss_cwe
```

We use equal weights (1, 1, 1) but could tune these.

**Task Difficulty**:
- Severity is easiest (4 classes, clear signal)
- Type is medium (10 classes, keyword-based)
- CWE is hardest (150 classes, fine-grained)

**Gradient Conflicts**:
- Sometimes tasks want different encoder updates
- Usually not a problem in practice
- Can use gradient surgery if needed

## Performance Impact

**Compared to Single-Task Models**:
- Type: +1-2% accuracy (benefits from severity signal)
- Severity: +0-1% (already easy, less benefit)
- CWE: +2-3% (benefits most from shared learning)

**Efficiency**:
- 3x faster inference (one forward pass)
- 2x faster training (shared encoder)
- 1/3 the model storage

## Implementation Details

Each head is a small network:
```python
head = nn.Sequential(
    nn.Linear(hidden_dim, hidden_dim // 2),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(hidden_dim // 2, num_classes)
)
```

Simple but effective. Could use more complex heads if needed.

## References

- Caruana, R. (1997). "Multitask Learning"
- Ruder, S. (2017). "An Overview of Multi-Task Learning in Deep Neural Networks"
- Liu, P., et al. (2019). "Multi-Task Deep Neural Networks for Natural Language Understanding"
