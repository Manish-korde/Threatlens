# CNN Encoder for Vulnerability Classification

**File:** [`../cnn_model.py`](../cnn_model.py)
**Architecture family:** Multi-kernel 1-D convolutional network for text, in the lineage of Kim (2014).
**Role in this project:** Shared encoder that compresses a CVE description into a fixed-size vector, consumed by three multi-task classification heads (vulnerability type, CVSS severity, CWE category).

---

## 1. Intuition — why convolutions on CVE text?

A 1-D convolution over word embeddings is a **learnable n-gram detector that generalises across semantics, not just strings**. A filter of width `k` slides across `k` contiguous word vectors and fires strongly whenever the local phrase *resembles* whatever the filter has learned to look for — even if the exact words differ.

Applied to CVE descriptions, filters naturally converge on reusable security patterns like `"buffer … overflow"`, `"unsanitized … input"`, or `"remote unauthenticated attacker"`. No rules are written by hand; filter weights drift to these shapes because gradient descent rewards filters that correlate with the correct labels.

Why the CNN remains relevant in 2025: recent empirical studies of deep-learning models for vulnerability tasks (Steenhoek et al., ICSE 2023; Thapa et al., ACSAC 2022) show that while Transformer models dominate when large pre-trained checkpoints are available, **Kim-style CNNs remain the strongest from-scratch baseline on short-text classification** because their inductive bias matches the problem: short inputs, local n-gram signal, imbalanced classes, and modest training budgets.

---

## 2. Architecture at a glance

```
 input_ids:  (B, L)           # token indices, L ≤ 256
      │
      ▼
 Embedding(50 000, 300)       # (B, L, 300)
      │   transpose ↓
 (B, 300, L)                  # Conv1d expects (B, C_in, L)
      │
      ├── Conv1d(300, 128, k=2) → ReLU → MaxPool1d → (B, 128)
      ├── Conv1d(300, 128, k=3) → ReLU → MaxPool1d → (B, 128)
      └── Conv1d(300, 128, k=4) → ReLU → MaxPool1d → (B, 128)
                                       ↓ concat
                                  (B, 384)
                                       │
                              Dropout(0.5)
                                       │
                             Linear(384 → 256) → ReLU
                                       │
                              Dropout(0.5)
                                       ▼
                      representation  (B, 256)
```

**Configured values** (from [`config/config.py`](../../config/config.py)):
- `embedding_dim = 300`
- `filter_sizes = [2, 3, 4]`
- `num_filters = 128` per filter size → 384 total
- `fc_hidden_dim = 256`
- `dropout = 0.5`

**Parameter count:** ~15.6M, dominated by the embedding table (50 000 × 300 = 15M).

---

## 3. Forward pass, step by step

### 3.1 Embedding layer

```python
self.embedding = nn.Embedding(
    num_embeddings=vocab_size,   # 50000
    embedding_dim=cfg.embedding_dim,  # 300
    padding_idx=0,
)
```
[cnn_model.py:27-31](../cnn_model.py#L27-L31)

A `(50 000, 300)` look-up table. Each row is one learned word vector. `padding_idx=0` keeps the `[PAD]` token's vector at zero with no gradient, so padded positions cannot contaminate the sentence representation.

Result shape after `self.embedding(input_ids)`: `(B, L, 300)` — each word position carries a 300-D dense vector. Weights start from PyTorch's default `N(0, 1)` and adapt during training.

### 3.2 Transpose for Conv1d

```python
embedded = embedded.transpose(1, 2)  # (B, 300, L)
```
[cnn_model.py:57](../cnn_model.py#L57)

`nn.Conv1d` expects `(batch, in_channels, length)`. We use the **embedding dimension as channels** (300 channels) and the sequence position as the spatial axis we convolve over.

### 3.3 Parallel convolutions

```python
self.convs = nn.ModuleList([
    nn.Conv1d(
        in_channels=cfg.embedding_dim,
        out_channels=cfg.num_filters,
        kernel_size=ks,
    )
    for ks in cfg.filter_sizes
])
```
[cnn_model.py:34-41](../cnn_model.py#L34-L41)

Three branches are constructed, one per kernel width in `[2, 3, 4]`, with 128 output channels each. Internally each branch holds a weight tensor of shape `(128, 300, k)`.

Interpretation: **each filter is a learned template of `k` consecutive word vectors**. When that template matches what appears at some sentence position, the dot product lights up. Three different widths capture bigrams, trigrams and 4-grams simultaneously — useful in CVE text where short technical phrases (`"use after free"`, `"null deref"`, `"double free"`) and 4-grams (`"unauthenticated remote code execution"`) are both informative.

### 3.4 ReLU + max-over-time pooling

```python
for conv in self.convs:
    c = F.relu(conv(embedded))                  # (B, 128, L − k + 1)
    c = F.max_pool1d(c, c.size(2)).squeeze(2)   # (B, 128)
    conv_outs.append(c)
```
[cnn_model.py:59-63](../cnn_model.py#L59-L63)

`conv(embedded)` produces one activation per sliding-window position per filter. `F.relu` zero-clips negative responses (adds a non-linearity and sparsifies activations). **Max-over-time pooling** reduces `L − k + 1` positions to a single scalar per filter: *the strongest match anywhere in the document*.

Two consequences:

- The representation is **length-invariant** — a 20-word or a 200-word description produces the same shape.
- **Position is discarded** — the model knows *what* patterns were found, not *where*. For CVE text this is almost always tolerable.

### 3.5 Concatenation, FC, dropout

```python
concatenated = torch.cat(conv_outs, dim=1)       # (B, 384)
dropped = self.dropout(concatenated)
representation = F.relu(self.fc(dropped))        # (B, 256)
return self.dropout(representation)
```
[cnn_model.py:65-68](../cnn_model.py#L65-L68)

A single fully-connected layer mixes the 384 detection scores into a 256-D shared representation for the downstream heads. Dropout is applied twice (on the pooled vector and on the FC output), which is the standard Kim-2014 regulariser — still the default in modern TextCNN implementations.

---

## 4. The math in one equation

For a filter `w ∈ ℝ^(k × d)` of width `k` on embeddings of dimension `d = 300`:

$$
c_i = \text{ReLU}\!\left(\sum_{j=1}^{k}\sum_{m=1}^{d} w_{j,m} \cdot e_{i+j-1,m} + b\right),
\qquad i = 1, \ldots, L - k + 1
$$

Then max-over-time pooling:

$$
\hat c = \max_{i} c_i
$$

For 128 filters × 3 widths this yields a 384-D vector, which a linear layer projects to 256-D. Downstream, each task head applies its own cross-entropy on its own logits; see [`multitask.md`](multitask.md).

---

## 5. Why this fits CVE text (vs LSTM / BERT)

| Property of CVE text                        | What the CNN exploits                                    |
|---------------------------------------------|----------------------------------------------------------|
| Short-to-medium length (10–200 words)       | Max-pooling makes it length-agnostic                     |
| Strong *local* n-gram signals               | Conv filters directly encode local phrase patterns       |
| Class signal often a *single salient phrase*| Global max picks up the phrase wherever it appears       |
| Large vocabulary with many rare tokens      | Dense embeddings + conv generalise across synonyms       |
| Small training budget, many training runs  | ~2–3× faster than BiLSTM, ~10–20× faster than BERT on CPU|

Empirical comparisons from the 2022+ literature:

- **Steenhoek et al. (ICSE 2023)** benchmark CNN/LSTM/Transformer variants on function-level vulnerability detection and find that while CodeBERT-class Transformers are strongest, **simple CNNs remain competitive within 2–4 points of macro-F1** when training budgets are tight — and are an order of magnitude cheaper to run.
- **Thapa et al. (ACSAC 2022)** compare Transformer LMs vs BiLSTM/TextCNN for source-code vulnerability detection and explicitly note TextCNN's strong data-efficiency regime.
- **Fu & Tantithamthavorn (MSR 2022, LineVul)** position their Transformer approach against TextCNN baselines, which remain the canonical reference point in the vulnerability-ML literature.

---

## 6. Known limitations

1. **Positional blindness.** "X is vulnerable to Y" and "Y is vulnerable to X" become identical after max-pooling. CVE descriptions rarely invert subject/object in label-flipping ways, but it's worth checking during error analysis.
2. **Fixed receptive field.** A width-4 filter cannot directly see a dependency between tokens 10 apart. The FC layer can combine far-apart filter activations, but it cannot model true long-range structure.
3. **No contextualisation.** The embedding of `"java"` is identical regardless of whether it means the language or the island. Transformer-based models (see [`bert_model.md`](bert_model.md)) disambiguate via context; here we rely on surrounding n-gram detectors.
4. **Cold-start embeddings.** The vocabulary is trained from scratch on ~90 k sentences; rare tokens receive under-trained vectors. Modern practice is to swap the initial embedding table for a *pre-trained* one (e.g. fastText, or even BERT's input embeddings) — a cheap upgrade for future work.

---

## 7. Research references

**Foundational (pre-2022, used sparingly for background):**

- **Kim, Y. (2014).** *Convolutional Neural Networks for Sentence Classification.* EMNLP 2014. [arxiv.org/abs/1408.5882](https://arxiv.org/abs/1408.5882) — the canonical TextCNN; our architecture is a direct descendant of the `CNN-rand` variant.
- **Zhang, Y. & Wallace, B. (2015).** *A Sensitivity Analysis of (and Practitioners' Guide to) Convolutional Neural Networks for Sentence Classification.* [arxiv.org/abs/1510.03820](https://arxiv.org/abs/1510.03820) — empirical study of filter widths, number of filters, and pooling; still the standard hyperparameter reference.

**Primary literature (2022+):**

- **Fu, M. & Tantithamthavorn, C. (2022).** *LineVul: A Transformer-based Line-Level Vulnerability Prediction.* MSR 2022. [doi.org/10.1145/3524842.3528452](https://doi.org/10.1145/3524842.3528452) — benchmarks Transformer predictors against CNN/LSTM baselines on real-world vulnerability datasets; useful as a reference comparator for our CNN results.
- **Hanif, H. & Maffeis, S. (2022).** *VulBERTa: Simplified Source Code Pre-Training for Vulnerability Detection.* IJCNN 2022. [arxiv.org/abs/2205.12424](https://arxiv.org/abs/2205.12424) — reports CNN and BiLSTM baselines alongside their BERT variant; one of the clearest recent head-to-head comparisons.
- **Thapa, C., Jang, S., Ahmed, M., Camtepe, S., Pieprzyk, J., Nepal, S. (2022).** *Transformer-Based Language Models for Software Vulnerability Detection.* ACSAC 2022. [doi.org/10.1145/3564625.3567985](https://doi.org/10.1145/3564625.3567985) — comparative study placing TextCNN and BiLSTM next to pre-trained Transformers.
- **Steenhoek, B., Rahman, M. M., Jiles, R., Le, W. (2023).** *An Empirical Study of Deep Learning Models for Vulnerability Detection.* ICSE 2023. [arxiv.org/abs/2212.08109](https://arxiv.org/abs/2212.08109) — large empirical benchmark of 9 models including CNN/LSTM/Transformer variants; good citation for why CNN baselines still matter.
- **Li, Y., Yadav, N., et al. (2023).** *A Survey on Deep Learning for Software Vulnerability Detection.* ACM Computing Surveys. — catalogues which architectures are used where; places TextCNN in the "strong baseline" bucket.
- **Ding, Y., Fu, Y., Ibrahim, O., et al. (2024).** *Vulnerability Detection with Code Language Models: How Far Are We?* PrimeVul benchmark paper. [arxiv.org/abs/2403.18624](https://arxiv.org/abs/2403.18624) — shows that even modern LLMs struggle with real-world vulnerability labels, re-validating simpler baselines like TextCNN as honest comparators.

---

## 8. What a training run produces

- **Weights** stored in `checkpoints/best_cnn.pt` under key `model_state_dict`. Inspect with [`checkpoints/test.py`](../../checkpoints/test.py).
- **Representation dimension:** `self.output_dim = 256`.
- **Metrics logged** to `logs/train_cnn_<YYYY-MM-DD_HH-MM-SS>.txt`: per-epoch `train_loss`, `val_loss`, per-task macro-F1, best-checkpoint marker, a full classification report, confusion matrices, and per-class F1 — everything you need for the paper's results section.

For interpretability, the canonical experiment is still **top-activating n-grams per filter**: for each of the 384 filters, scan the training set and record the token windows that produce the highest activations. It is a few dozen lines of code and gives a concrete, visual picture of what the CNN learned — worth including in the paper's qualitative analysis.
