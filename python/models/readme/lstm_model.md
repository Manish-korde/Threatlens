# BiLSTM-with-Attention Encoder for Vulnerability Classification

**File:** [`../lstm_model.py`](../lstm_model.py)
**Architecture family:** Bidirectional Long Short-Term Memory (Hochreiter & Schmidhuber, 1997) with additive attention (Bahdanau et al., 2015).
**Role in this project:** Shared encoder producing a fixed-size vector from a variable-length CVE description, feeding the three multi-task classification heads.

---

## 1. Intuition — why a BiLSTM for CVE text?

Convolutions answer *"is this pattern anywhere in the text?"* — powerful, but they ignore order. Recurrent networks answer a stronger question:

> *"Given everything I've read so far (and, for a bidirectional model, everything I will read later), what does the current word mean in context?"*

This matters when the label depends on **how pieces of the description combine** rather than on a single salient phrase. Concrete NVD examples:

- `"authenticated attackers with admin privileges"` vs `"unauthenticated remote attackers"` — the same word *attackers* maps to very different severity depending on what precedes it.
- Long clauses (`"via a crafted HTTP request containing a specially-prepared header field"`) where the trigger word is far from the target.

The LSTM's gating mechanism lets it **selectively retain or forget** information across many time steps, overcoming the vanishing-gradient problem of vanilla RNNs. The bidirectional variant runs two LSTMs in parallel — one left-to-right, one right-to-left — so each word's representation is informed by both past and future. Additive **attention** then replaces naive pooling (last hidden state or mean) with a **learned weighted sum** over all positions; the network decides which words should dominate the final representation.

Why is a BiLSTM still worth including in a 2025 paper, given that Transformers dominate most leaderboards? Three reasons, all supported by the recent literature:

1. **Baseline strength.** Empirical benchmarks in software-engineering security (Steenhoek et al., ICSE 2023; Thapa et al., ACSAC 2022) still show BiLSTM variants coming within a few macro-F1 points of Transformer baselines on short security text, at a fraction of the parameters.
2. **Interpretability.** The attention vector `α ∈ ℝ^L` gives a per-word importance score you can visualise for free — a much more digestible explanation than aggregating 144 Transformer attention heads.
3. **Renewed interest in RNNs.** 2023–2024 saw several efficient recurrent architectures (RWKV, Mamba, xLSTM) published explicitly as lower-cost alternatives to the Transformer, validating that recurrent sequence modelling is still a live research area.

---

## 2. Architecture at a glance

```
 input_ids:  (B, L)
      │
      ▼
 Embedding(50 000, 300)          # (B, L, 300)
      │
      ▼
 Dropout(0.3)
      │
      ▼
 ┌──────────────────────────────┐
 │  2-layer BiLSTM              │
 │   hidden_size = 256           │
 │   bidirectional = True        │
 │   inter-layer dropout = 0.3   │
 └──────────────────────────────┘
      │ lstm_out (B, L, 512)
      ▼
 ┌──────────────────────────────┐
 │  Additive Attention          │
 │   energy = tanh(W h_t)        │
 │   score  = v · energy          │
 │   α      = softmax(score)     │
 │   context = Σ α_t h_t          │
 └──────────────────────────────┘
      │  context (B, 512)
      ▼
 Dropout(0.3)
      ▼
 representation  (B, 512)
```

**Configured values** (from [`config/config.py`](../../config/config.py)):
- `embedding_dim = 300`
- `hidden_dim = 256` per direction → 512 after concatenation
- `num_layers = 2`
- `bidirectional = True`
- `dropout = 0.3`
- `use_attention = True`

**Parameter count:** ~18–20M — embedding ~15M + LSTM ~3–5M + attention ~260k.

---

## 3. Forward pass, step by step

### 3.1 Embedding + input dropout

```python
self.embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=cfg.embedding_dim,
    padding_idx=0,
)
...
embedded = self.dropout(self.embedding(input_ids))  # (B, L, E)
```
[lstm_model.py:50-54, 79](../lstm_model.py#L50-L54)

Same 50 000 × 300 table as the CNN. The dropout applied on top of the embeddings acts as an input-level regulariser.

### 3.2 The LSTM stack

```python
self.lstm = nn.LSTM(
    input_size=cfg.embedding_dim,      # 300
    hidden_size=cfg.hidden_dim,        # 256
    num_layers=cfg.num_layers,         # 2
    batch_first=True,
    bidirectional=cfg.bidirectional,   # True
    dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
)
```
[lstm_model.py:55-62](../lstm_model.py#L55-L62)

At each time step `t`, an LSTM cell computes four gated transformations:

$$
\begin{aligned}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f)    & \text{forget gate}\\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i)    & \text{input gate}\\
\tilde c_t &= \tanh(W_c [h_{t-1}, x_t] + b_c) & \text{candidate memory}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde c_t & \text{cell state update}\\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o)    & \text{output gate}\\
h_t &= o_t \odot \tanh(c_t)                 & \text{hidden output}
\end{aligned}
$$

The crucial feature is the **additive cell-state update**: `c_t = f_t · c_{t-1} + ...`. Unlike a vanilla RNN's multiplicative recurrence, the additive path lets gradients flow backwards through many time steps without vanishing. The forget gate decides *when* the cell should reset.

**Bidirectional.** Two LSTMs scan the sentence in opposite directions; their per-position outputs are concatenated → `(B, L, 512)`. Bidirectionality is essentially free at classification time (you process the whole sentence anyway) and consistently lifts short-text accuracy.

**2 layers.** The second layer's input is the first layer's output; `nn.LSTM` applies dropout between layers when `num_layers > 1`.

Output: `lstm_out[:, t, :]` is a 512-D contextualised vector for the `t`-th word that incorporates information from the entire sentence in both directions.

### 3.3 Additive attention

```python
class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, hidden_dim)
        self.context = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, lstm_output: torch.Tensor) -> torch.Tensor:
        energy = torch.tanh(self.attn(lstm_output))         # (B, L, H)
        scores = self.context(energy).squeeze(-1)           # (B, L)
        weights = F.softmax(scores, dim=1)                  # (B, L)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (B, H)
        return context
```
[lstm_model.py:17-36](../lstm_model.py#L17-L36)

Bahdanau-style additive self-attention. For each position `t`:

$$
s_t = v^\top \tanh(W h_t), \qquad
\alpha_t = \frac{\exp(s_t)}{\sum_{t'} \exp(s_{t'})}, \qquad
\text{context} = \sum_{t=1}^{L} \alpha_t \, h_t
$$

Key properties:

- `Σ α_t = 1`. The representation is a convex combination of hidden states.
- Weights are **data-dependent** — different inputs get different focus patterns.
- Unlike max-pooling or last-state pooling, attention preserves information from **many positions simultaneously**, proportional to their relevance.
- The weights are **directly inspectable**: plotting `α_t` on top of the tokens gives a human-readable explanation for why the model classified a particular CVE the way it did — a cheap interpretability win that is worth a figure in the paper.

### 3.4 Output dropout

```python
return self.dropout(representation)
```

One last dropout before the vector leaves the encoder.

If `use_attention=False`, the code falls back to the last hidden state (`lstm_out[:, -1, :]`) — a common baseline but strictly weaker than attention for classification. We always keep attention on.

---

## 4. The math in three equations

LSTM cell:

$$
\begin{aligned}
[f_t, i_t, o_t] &= \sigma(W \cdot [h_{t-1}, x_t])\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tanh(W_c \cdot [h_{t-1}, x_t])\\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

Bidirectional concat:

$$
h_t = [\overrightarrow{h_t}\,;\,\overleftarrow{h_t}] \in \mathbb{R}^{512}
$$

Attention pooling:

$$
\alpha_t = \operatorname{softmax}_t\!\big(v^\top \tanh(W h_t)\big), \qquad
\text{representation} = \sum_{t=1}^{L} \alpha_t h_t
$$

---

## 5. Where BiLSTM wins (and where it doesn't)

| Scenario                                            | BiLSTM+attn  | CNN (Kim)  |
|-----------------------------------------------------|--------------|------------|
| Label depends on a single salient phrase            | ✓            | **✓ ✓**    |
| Label depends on combinations of distant tokens     | **✓ ✓**      | ✓          |
| Word order matters (`"X exploits Y"` vs `"Y exploits X"`) | **✓ ✓**  | ✗       |
| Training speed (CPU)                                | Slow (~2–3× CNN) | **Fast** |
| Interpretability artefacts                          | Attention weights `α_t` | Top-activating n-grams |

Recent evidence on CVE-style text: the benchmark in Steenhoek et al. (ICSE 2023) reports BiLSTM-with-attention models trailing Transformer baselines by ~2–4 macro-F1 points on function-level vulnerability detection while being an order of magnitude smaller. Our multi-task setting adds one more consideration — BiLSTMs have been shown to transfer well across closely-related auxiliary tasks (see the MTL discussion in [`multitask.md`](multitask.md)).

---

## 6. Known limitations

1. **Sequential computation.** LSTMs cannot parallelise across time steps; a sentence of length `L` requires `L` sequential cell evaluations. This is the core motivation for Transformers (Vaswani et al., 2017) and for the recent linear-time recurrent models (RWKV, 2023; Mamba, 2023; xLSTM, 2024).
2. **Still forgets on very long inputs.** Despite gating, LSTMs can lose information over sequences of many hundreds of tokens. CVE descriptions are short (`max_seq_length = 256`), so this is not a real issue here.
3. **Single-head soft attention.** Our attention has one head and attends to individual positions, not pairs. It cannot model the kind of pairwise structure that multi-head self-attention can.
4. **No pre-training.** Embeddings and LSTM weights are trained from scratch on ~88 k examples. BERT's advantage is largely that it has already seen billions of tokens.

---

## 7. Research references

**Foundational (pre-2022, used sparingly for background):**

- **Hochreiter, S. & Schmidhuber, J. (1997).** *Long Short-Term Memory.* Neural Computation 9(8), 1735–1780. — original LSTM paper; the cell-state and gating mechanism we still use today.
- **Bahdanau, D., Cho, K., Bengio, Y. (2015).** *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015. [arxiv.org/abs/1409.0473](https://arxiv.org/abs/1409.0473) — introduces the additive attention mechanism instantiated in our `Attention` class.

**Primary literature (2022+):**

- **Thapa, C., Jang, S., Ahmed, M., Camtepe, S., Pieprzyk, J., Nepal, S. (2022).** *Transformer-Based Language Models for Software Vulnerability Detection.* ACSAC 2022. [doi.org/10.1145/3564625.3567985](https://doi.org/10.1145/3564625.3567985) — places BiLSTM and TextCNN baselines alongside Transformer LMs on vulnerability text; our BiLSTM configuration is consistent with the strong baseline they report.
- **Hanif, H. & Maffeis, S. (2022).** *VulBERTa: Simplified Source Code Pre-Training for Vulnerability Detection.* IJCNN 2022. [arxiv.org/abs/2205.12424](https://arxiv.org/abs/2205.12424) — reports BiLSTM alongside BERT variants in a unified experimental protocol.
- **Steenhoek, B., Rahman, M. M., Jiles, R., Le, W. (2023).** *An Empirical Study of Deep Learning Models for Vulnerability Detection.* ICSE 2023. [arxiv.org/abs/2212.08109](https://arxiv.org/abs/2212.08109) — 9-model comparison including BiLSTM; useful baseline reference.
- **Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., Hochreiter, S. (2024).** *xLSTM: Extended Long Short-Term Memory.* NeurIPS 2024. [arxiv.org/abs/2405.04517](https://arxiv.org/abs/2405.04517) — from Hochreiter's own group; a modernised LSTM variant that is directly relevant "future work" for our BiLSTM baseline.
- **Peng, B. et al. (2023).** *RWKV: Reinventing RNNs for the Transformer Era.* EMNLP Findings 2023. [arxiv.org/abs/2305.13048](https://arxiv.org/abs/2305.13048) — linear-time recurrent architecture positioned against Transformers; evidence that the "RNN vs Transformer" question is still open.
- **Gu, A. & Dao, T. (2023).** *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* [arxiv.org/abs/2312.00752](https://arxiv.org/abs/2312.00752) — state-space models as a modern alternative to the BiLSTM; worth citing as recent context.
- **Li, Y., Yadav, N., et al. (2023).** *A Survey on Deep Learning for Software Vulnerability Detection.* ACM Computing Surveys. — positions BiLSTM as one of the three standard baselines alongside CNN and BERT.

---

## 8. What a training run produces

- **Weights** stored in `checkpoints/best_lstm.pt` under `model_state_dict` — embedding table, all LSTM parameters, attention linear layers.
- **Representation dimension:** `self.output_dim = hidden_dim × 2 = 512`.
- **CPU training time** is roughly 2–3× the CNN per epoch because recurrence cannot be parallelised across positions.
- **Interpretability artefacts.** Extracting the attention weights `α_t` for any CVE description takes ~30 lines of code. For the paper, a 2-column figure showing the same CVE description scored by the CNN (filter activations) and the BiLSTM (attention heatmap) is a strong visualisation of what each model "looks at".
