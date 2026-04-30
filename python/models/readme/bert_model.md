# BERT Encoder for Vulnerability Classification

**File:** [`../bert_model.py`](../bert_model.py)
**Architecture family:** Bidirectional Encoder Representations from Transformers (Devlin et al., 2019), fine-tuned with **discriminative layer-wise learning rates**.
**Role in this project:** Shared pre-trained encoder, fine-tuned on the CVE corpus, producing a fixed-size `[CLS]` representation for the multi-task heads.

---

## 1. Intuition — why BERT?

The CNN and BiLSTM encoders start from random weights and learn their word representations entirely from ~88 k CVE descriptions. That is *tiny* by modern NLP standards: rare tokens (`"sanitise"`, `"deserialisation"`, `"unauthenticated"`) have no prior context, and their meaning has to be reverse-engineered from the classification signal alone.

BERT inverts this:

1. **Pre-train once on a massive corpus.** `bert-base-uncased` was trained on ~3.3 B tokens of English (BookCorpus + Wikipedia) with two self-supervised objectives — Masked Language Modelling and Next-Sentence Prediction. No labels are needed.
2. **Fine-tune on the target task.** Attach a small head to the pre-trained weights, keep the learning rate small, and continue training on the labelled task data. The model adapts from "general English" to "CVE descriptions" without forgetting.

This transfer-learning recipe gives you **contextualised embeddings for free**: a word like `"java"` gets different vectors depending on whether the surrounding tokens describe a compiler or an exploit chain. CNN/LSTM embedding tables cannot do this — they have one vector per word token regardless of context.

The 2022+ literature is very consistent: for CVE-text tasks where a pre-trained checkpoint is available, **BERT-class models are the default winners**. Fu & Tantithamthavorn (MSR 2022, *LineVul*), Hanif & Maffeis (IJCNN 2022, *VulBERTa*), and Thapa et al. (ACSAC 2022) all show Transformer baselines beating BiLSTM and CNN by meaningful margins on vulnerability classification and detection. Ding et al. (2024, *PrimeVul*) go further and show that even modern LLMs improve on BERT — though at much higher inference cost.

---

## 2. Architecture at a glance

```
 input_ids:       (B, L≤128)     ─┐
 attention_mask:  (B, L≤128)     ─┤
                                  ▼
 ┌─────────────────────────────────────┐
 │  bert-base-uncased                  │
 │    12 Transformer encoder layers    │
 │    12 attention heads / layer        │
 │    hidden size = 768                 │
 │    ~110M parameters                  │
 └─────────────────────────────────────┘
                                  │
                                  ▼
             last_hidden_state (B, L, 768)
                                  │
                                  ▼
                 [CLS] slice  (B, 768)
                                  │
                                  ▼
                        Dropout(0.1)
                                  ▼
                  representation (B, 768)
```

**Configured values** (from [`config/config.py`](../../config/config.py)):
- `model_name = "bert-base-uncased"` (all-lowercase English BERT: 12 layers, 768 hidden, 12 heads)
- `hidden_dim = 768`
- `dropout = 0.1`
- `freeze_layers = 0` — full fine-tuning
- `learning_rate = 2e-5` — small, the standard Transformer fine-tuning value

**Parameter count:** ~110M. Full fine-tuning is expensive; the layer-wise learning-rate trick (§4) keeps it stable.

**Sequence limit:** BERT's hard architectural maximum is 512 tokens, but this project uses `bert_max_seq_length = 128` (lowered from 512 for CPU tractability — attention is O(n²), so 512 → 128 is a ~16× speedup on the attention blocks alone). CVE descriptions rarely need more than 128 WordPiece tokens anyway; anything longer is truncated.

---

## 3. Forward pass, step by step

### 3.1 Loading pre-trained weights

```python
self.bert = BertModel.from_pretrained(cfg.model_name)
self.dropout = nn.Dropout(cfg.dropout)
self.output_dim = self.bert.config.hidden_size  # 768
```
[bert_model.py:25-27](../bert_model.py#L25-L27)

`BertModel.from_pretrained("bert-base-uncased")` loads the Hugging Face snapshot from the local cache (or downloads it on first call). On this machine the snapshot is already at `~/.cache/huggingface/hub/models--bert-base-uncased/`, so training runs are fully offline.

Crucially, the encoder is **not** randomly initialised: fine-tuning starts from whatever BERT already learned from ~3.3 B tokens.

### 3.2 Optional freezing

```python
if cfg.freeze_layers > 0:
    for param in self.bert.embeddings.parameters():
        param.requires_grad = False
    for i in range(cfg.freeze_layers):
        for param in self.bert.encoder.layer[i].parameters():
            param.requires_grad = False
```
[bert_model.py:30-35](../bert_model.py#L30-L35)

Freezing the lowest `k` layers is a cheap way to cut compute at a small accuracy cost. With `freeze_layers = 0` we run **full fine-tuning** — the standard setting in recent vulnerability-detection literature (Hanif & Maffeis, 2022; Thapa et al., 2022) — and rely on the discriminative learning rate below to stay stable.

A modern parameter-efficient alternative is **LoRA** (Hu et al., 2021; updated practice 2022+), which keeps the backbone frozen and only trains low-rank adaptation matrices — drastically reducing optimiser memory. We do not use LoRA here because our backbone is `bert-base` (not a 7 B-parameter LLM), but it is worth naming as future work.

### 3.3 The forward call

```python
outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
return self.dropout(cls_output)
```
[bert_model.py:49-51](../bert_model.py#L49-L51)

A single `self.bert(...)` call runs the entire 12-layer Transformer stack. Each layer mixes information across all positions via multi-head self-attention, so the representation of any token at the top of the stack depends on every other token in the input.

- `outputs.last_hidden_state` has shape `(B, L, 768)` — a contextual vector for every position at the **top** layer.
- `last_hidden_state[:, 0, :]` selects position 0, the `[CLS]` token that the tokenizer prepended. During pre-training, `[CLS]` was trained (via the Next-Sentence-Prediction objective) to serve as an aggregate sentence-level representation. For downstream classification it is the canonical "one vector per sentence" slot.

### 3.4 The attention mask

BERT is fixed-length within a batch: every example must be padded to the same length. `attention_mask ∈ {0, 1}^(B, L)` marks real vs padded positions. Inside each attention layer, BERT adds `−∞` to the attention logits at padded positions so softmax assigns them zero weight — padded tokens cannot influence the `[CLS]` representation. Hugging Face handles this transparently; you only need to pass the mask through.

### 3.5 Dropout

A single 0.1 dropout on the `[CLS]` vector before it leaves the encoder, matching BERT's internal `hidden_dropout_prob = 0.1`.

---

## 4. Discriminative fine-tuning — `get_layer_groups`

```python
def get_layer_groups(self):
    groups = []
    groups.append({
        "params": list(self.bert.embeddings.parameters()),
        "lr_scale": 0.1,
    })
    num_layers = len(self.bert.encoder.layer)
    for i, layer in enumerate(self.bert.encoder.layer):
        scale = 0.1 + 0.9 * (i / max(num_layers - 1, 1))
        groups.append({
            "params": list(layer.parameters()),
            "lr_scale": scale,
        })
    if self.bert.pooler is not None:
        groups.append({
            "params": list(self.bert.pooler.parameters()),
            "lr_scale": 1.0,
        })
    return groups
```
[bert_model.py:53-80](../bert_model.py#L53-L80)

The single most important trick for stable BERT fine-tuning. The intuition:

- **Lower layers** encode general English (syntax, morphology) and should barely change → tiny learning rate.
- **Upper layers** encode task-specific semantics and should adapt the most → full learning rate.
- **Task heads** (built in [`multitask.py`](../multitask.py)) are randomly initialised and move fastest — the trainer gives them an additional ×10 multiplier.

The scale formula linearly interpolates from `0.1` at layer 0 to `1.0` at layer 11:

$$
\text{lr\_scale}(i) = 0.1 + 0.9 \cdot \frac{i}{\text{num\_layers} - 1}
$$

Combined with `config.bert.learning_rate = 2e-5`, layer 0 trains at `2e-6`, layer 11 at `2e-5`, and the randomly-initialised heads at `2e-4`.

Why this matters: full-batch training at a flat `2e-5` on 110M parameters with only ~90 k training examples is prone to **catastrophic forgetting** — the network overwrites pre-trained knowledge and converges to something worse than a random-init baseline. Discriminative LR + small global LR + short training (3–5 epochs, per common practice since Devlin et al.) avoids this.

---

## 5. The math — what a single Transformer block does

Multi-head self-attention — the core operation that BERT stacks 12 times — is:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

where `Q, K, V ∈ ℝ^(L × d_k)` are **queries, keys and values** obtained by three learned linear projections of the layer input. The softmax produces per-position weights; each output position is a weighted sum of every input position's value vector.

BERT-base does this with **12 heads in parallel** per layer, each operating on a 64-D slice (`768 / 12 = 64`), and stacks the per-head outputs:

$$
\text{MultiHead}(X) = W^O [\text{head}_1; \ldots; \text{head}_{12}]
$$

Every attention block is followed by a feed-forward block with a 3072-D intermediate (4× the hidden size), both wrapped in residual connections and layer normalisation.

**The critical advantage over RNNs:** self-attention is **parallelisable across positions** — every output position is computed in a single matrix multiplication — which is why Transformers dominate on GPUs. For a full derivation see Vaswani et al. (2017), *Attention Is All You Need*.

---

## 6. Known limitations and training cost

1. **Fixed 128-token limit (configured).** Long CVEs are truncated. Not usually a problem for NVD data (most descriptions fit easily), but worth checking the length distribution in the data-loader stats. Raise `bert_max_seq_length` in [`config/config.py`](../../config/config.py) back up to 256 or 512 if you're on a GPU and want the full context window.
2. **Memory.** 110M parameters + activations + optimizer state (AdamW stores two moments per parameter) use ~1.5–2 GB of GPU memory at `batch_size = 16, seq_len = 128`, or ~4–6 GB at `seq_len = 512`. A 6 GB RTX 4050 is comfortable at the default 128 and borderline at 512.
3. **CPU training time.** Transformer attention scales quadratically with sequence length; at the old `seq_len = 512` default a forward+backward pass was ~10–20 s per batch of 16, translating to 12–30 hours per epoch on CPU (impractical). At the current `seq_len = 128` setting the same machine runs roughly 45 min – 1.5 hr per epoch — still slow, but tractable for a 3–5 epoch fine-tune overnight.
4. **Catastrophic forgetting.** Mitigated by the discriminative LR described above and by early-stopping on validation macro-F1.
5. **No domain pre-training.** A security-domain-adapted BERT (e.g. SecureBERT, CyBERT) would plausibly outperform `bert-base-uncased` on this task. Using vanilla BERT is a principled baseline; the domain-adapted variants are explicit future work.

---

## 7. Research references

**Foundational (pre-2022, used sparingly for background):**

- **Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019).** *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL-HLT 2019. [arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805) — the original BERT paper; introduces Masked Language Modelling and the `[CLS]` classification recipe we follow.
- **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A., Kaiser, Ł., Polosukhin, I. (2017).** *Attention Is All You Need.* NeurIPS 2017. [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762) — the Transformer architecture BERT is built from.

**Primary literature (2022+):**

- **Hanif, H. & Maffeis, S. (2022).** *VulBERTa: Simplified Source Code Pre-Training for Vulnerability Detection.* IJCNN 2022. [arxiv.org/abs/2205.12424](https://arxiv.org/abs/2205.12424) — a simplified BERT recipe tailored for source-code vulnerability detection; good direct comparator for our fine-tuning approach.
- **Fu, M. & Tantithamthavorn, C. (2022).** *LineVul: A Transformer-based Line-Level Vulnerability Prediction.* MSR 2022. [doi.org/10.1145/3524842.3528452](https://doi.org/10.1145/3524842.3528452) — shows Transformers outperform CNN/LSTM on real-world vulnerability datasets at the line level.
- **Thapa, C., Jang, S., Ahmed, M., Camtepe, S., Pieprzyk, J., Nepal, S. (2022).** *Transformer-Based Language Models for Software Vulnerability Detection.* ACSAC 2022. [doi.org/10.1145/3564625.3567985](https://doi.org/10.1145/3564625.3567985) — comparative study of BERT-class models against TextCNN/BiLSTM baselines on vulnerability text.
- **Aghaei, E., Niu, X., Shadid, W., Al-Shaer, E. (2022).** *SecureBERT: A Domain-Specific Language Model for Cybersecurity.* SecureComm 2022. [arxiv.org/abs/2204.02685](https://arxiv.org/abs/2204.02685) — a BERT variant pre-trained on cybersecurity text; strong candidate for a domain-adapted replacement of `bert-base-uncased` in future work.
- **Steenhoek, B., Rahman, M. M., Jiles, R., Le, W. (2023).** *An Empirical Study of Deep Learning Models for Vulnerability Detection.* ICSE 2023. [arxiv.org/abs/2212.08109](https://arxiv.org/abs/2212.08109) — large cross-model benchmark that includes BERT variants alongside CNN/LSTM baselines.
- **Ding, Y., Fu, Y., Ibrahim, O., et al. (2024).** *Vulnerability Detection with Code Language Models: How Far Are We?* PrimeVul benchmark. [arxiv.org/abs/2403.18624](https://arxiv.org/abs/2403.18624) — shows even modern LLMs fail on real-world vulnerability labels, re-validating fine-tuned BERT as an honest baseline.
- **Dettmers, T., Pagnoni, A., Holtzman, A., Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023. [arxiv.org/abs/2305.14314](https://arxiv.org/abs/2305.14314) — parameter-efficient fine-tuning; worth citing as the modern alternative to full fine-tuning when scaling up.
- **Liu, Y., Sun, Y., et al. (2023).** *Prompt Tuning in Code Intelligence: An Experimental Evaluation.* IEEE TSE. — recent empirical study comparing prompt-tuning, fine-tuning and adapters on code/security tasks.

**Supporting (pre-2022, used only for technical citation):**

- **Howard, J. & Ruder, S. (2018).** *Universal Language Model Fine-tuning for Text Classification.* ACL 2018. [arxiv.org/abs/1801.06146](https://arxiv.org/abs/1801.06146) — introduces discriminative layer-wise learning rates that our `get_layer_groups` method instantiates directly.

---

## 8. What a training run produces

- **Weights** in `checkpoints/best_bert.pt` under `model_state_dict` (~450 MB file — the whole 110M parameters).
- **Representation dimension:** `self.output_dim = 768`.
- **Tokenizer.** Inference needs the same `BertTokenizer.from_pretrained("bert-base-uncased")`. Handled in [`main.py`](../../main.py) and [`api/app.py`](../../api/app.py).
- **Interpretability artefacts.** Transformer attention is noisy across 144 heads (12 layers × 12 heads). Tools like BertViz or attribution methods (Integrated Gradients, SHAP, attention rollout) are the usual route. This is harder to visualise than the BiLSTM's single attention vector, so the paper's qualitative analysis is more convincing when anchored on the CNN filter maps and the BiLSTM attention heatmap.
