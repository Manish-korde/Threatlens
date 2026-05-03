# TextGCN (Text Graph Convolutional Network)

## Concept

TextGCN treats text classification as a graph problem. It builds a graph where nodes are words and documents, edges represent co-occurrence or containment, then applies graph convolutions to learn representations.

## How It Works

1. **Build Graph**:
   - Nodes: All unique words + all documents
   - Edges: Word-word (co-occurrence), word-document (containment)
2. **Graph Convolution**:
   - Each node aggregates information from neighbors
   - Multiple layers spread information across the graph
3. **Classification**:
   - Document node representations used for prediction

## Mathematical Intuition

Graph convolution layer:
```
H^(l+1) = σ(D^(-1/2) A D^(-1/2) H^(l) W^(l))
```

Where:
- A: adjacency matrix (who's connected to whom)
- D: degree matrix (how many connections)
- H: node features
- W: learnable weights

Each layer lets nodes "talk" to their neighbors.

## Why It Works for Text

- **Global structure**: Captures document-level patterns
- **Word relationships**: Models co-occurrence explicitly
- **Transductive learning**: Can leverage unlabeled data
- **Different perspective**: Graph view vs sequential view

## When to Use

- **Experimental**: Want to try graph-based approach
- **Small labeled data**: Can use unlabeled docs in graph
- **Research**: Exploring alternative architectures
- **Ensemble member**: Different inductive bias from CNN/LSTM

## Performance Characteristics

- **Speed**: ⭐⭐⭐ (moderate)
- **Accuracy**: ⭐⭐⭐ (competitive but not best)
- **Memory**: ⭐⭐⭐ (depends on graph size)
- **Interpretability**: ⭐⭐ (graph structure is complex)

## Typical Results on CVE Data

- Vulnerability Type: ~74-79% accuracy
- Severity: ~84-88% accuracy
- CWE: ~64-69% accuracy

## Simplified Implementation

Full TextGCN requires building a large graph (all words + all docs). Our implementation simplifies:

- Use word embeddings
- Aggregate with graph-like operations (mean pooling)
- Apply GCN layers on aggregated representations

This captures the spirit without the full complexity.

## TextGCN vs Traditional Models

| Aspect | TextGCN | CNN/LSTM |
|--------|---------|----------|
| View | Graph | Sequential |
| Inductive Bias | Co-occurrence | Local/Sequential |
| Complexity | Higher | Lower |
| Accuracy | Competitive | Often better |

## When TextGCN Shines

- Large corpus with shared vocabulary
- Can leverage document relationships
- Want to incorporate external knowledge (word graphs)

## Limitations

- More complex to implement
- Harder to scale to very large datasets
- Often doesn't beat simpler models
- Less mature tooling

## Full vs Simplified

**Full TextGCN**:
- Build explicit graph with all words and documents
- Requires sparse matrix operations
- Transductive (needs all docs at training time)

**Our Simplified Version**:
- Use embeddings + aggregation
- Inductive (can handle new docs)
- Easier to implement and understand

## References

- Yao, L., et al. (2019). "Graph Convolutional Networks for Text Classification"
- Kipf, T., & Welling, M. (2016). "Semi-Supervised Classification with Graph Convolutional Networks"
