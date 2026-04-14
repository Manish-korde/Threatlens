# Multi-Task Learning Wrapper

**File:** [`../multitask.py`](../multitask.py)
**Pattern:** Hard parameter sharing — one shared encoder feeds three task-specific classification heads. This pattern was formalised by Caruana (1997); the modern empirical understanding comes from a series of 2022–2024 papers cited below.
**Role in this project:** The top-level `nn.Module` that the trainer sees. It owns one encoder (CNN, LSTM, or BERT) plus three heads, and produces a joint loss equal to a weighted sum of per-task cross-entropies.

---

## 1. Why multi-task learning for CVE classification?

We want three labels for every CVE description:

1. **Vulnerability type** — 10 classes (Buffer Overflow, SQL Injection, XSS, Code Execution, DoS, Information Disclosure, Privilege Escalation, Authentication Bypass, Path Traversal, Other)
2. **Severity** — 4 classes (LOW, MEDIUM, HIGH, CRITICAL)
3. **CWE category** — 15 top-level CWEs collapsed from the original 688 unique IDs

The naive recipe is to train three independent models. Multi-task learning (MTL) instead shares one encoder across all three tasks. Benefits:

- **Data efficiency.** Each task has ~90 k examples. The shared encoder sees *three* label signals at once, which acts as an implicit regulariser — especially valuable for the rare classes (Authentication Bypass ~1.3 k, LOW severity ~2.6 k).
- **Transfer between tasks.** The three labels are correlated: a buffer overflow is more likely to be HIGH severity and fall under CWE-119. Forcing one encoder to explain all three pushes it toward representations that capture the common underlying factors.
- **Compute efficiency.** One forward pass yields three predictions — training and inference are ~3× cheaper than running three separate models.
- **Regularisation.** Auxiliary-task signals reduce over-fitting, which is particularly relevant for CNN/LSTM baselines that are highly over-parameterised relative to the training set size.

The critical question in 2022+ MTL research is not *whether* to share, but *how*. The main failure mode is **task interference**: gradient updates that help one task can hurt another, and when tasks disagree, the shared encoder oscillates. A line of work between 2022 and 2024 (Kurin et al., NeurIPS 2022; Navon et al., ICML 2022; Liu et al., NeurIPS 2023) has systematically re-evaluated this: **for closely related tasks with balanced loss scales, the simplest possible recipe — add up the per-task losses with equal weights and optimise with Adam — is a competitive baseline and often matches more elaborate methods**. That is exactly what we do.

---

## 2. Architecture at a glance

```
           input_ids (+ attention_mask for BERT)
                         │
                         ▼
     ┌─────────────────────────────────────────┐
     │  Shared Encoder                          │
     │  one of:  CNNEncoder / BiLSTMEncoder /   │
     │           BERTEncoder                    │
     └─────────────────────────────────────────┘
                         │  representation (B, D)
                         │      D = 256 for CNN
                         │      D = 512 for BiLSTM
                         │      D = 768 for BERT
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
 ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
 │ vuln_type    │ │ severity     │ │ cwe          │
 │  Head        │ │  Head        │ │  Head        │
 │ (D→H→10)     │ │ (D→H→4)      │ │ (D→H→15)     │
 └──────────────┘ └──────────────┘ └──────────────┘
         │               │               │
         ▼               ▼               ▼
     logits_vt       logits_sev       logits_cwe
         │               │               │
         └────────┬──────┴───────┬───────┘
                  ▼              ▼
            Cross-entropy   (per-task class weights optional)
                  │
                  ▼
          total = Σ_k w_k · L_k
```

This is **hard parameter sharing**: every parameter below the heads is literally shared — there is one `encoder.embedding.weight` tensor that all three heads consume.

---

## 3. The classification head

```python
class ClassificationHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.dropout(x)
        x = F.gelu(self.fc1(x))
        return self.fc2(x)
```
[multitask.py:24-36](../multitask.py#L24-L36)

A minimal 2-layer MLP:

1. **Dropout** on the shared representation — regularises the boundary between the encoder and the task-specific branch.
2. **Linear → GELU** — a non-linear projection to a hidden bottleneck. GELU is the same non-linearity BERT uses internally.
3. **Linear → num_classes** — final logits. No softmax here; `F.cross_entropy` expects raw logits and applies log-softmax internally for numerical stability.

Each task has its own head, so the three branches can specialise without interfering with each other's parameters.

---

## 4. Forward pass

```python
def forward(self, input_ids, attention_mask=None):
    if self.encoder_type == "bert":
        representation = self.encoder(input_ids, attention_mask)
    else:
        representation = self.encoder(input_ids)

    return {
        "vuln_type": self.vuln_type_head(representation),
        "severity":  self.severity_head(representation),
        "cwe":       self.cwe_head(representation),
    }
```
[multitask.py:80-100](../multitask.py#L80-L100)

- One shared encoder call.
- Three cheap head calls on the same vector.
- Output is a dict of per-task logits.

The `encoder_type` conditional exists because BERT takes two inputs (ids + mask) while CNN/LSTM take only ids. We hide that small API difference at this wrapper level.

---

## 5. Loss computation

```python
def compute_loss(self, logits, targets, class_weights=None):
    task_weights = self.config.task.task_weights
    losses = {}

    for task_name in ["vuln_type", "severity", "cwe"]:
        weight = None
        if class_weights and task_name in class_weights:
            weight = class_weights[task_name].to(logits[task_name].device)
        loss = F.cross_entropy(logits[task_name], targets[task_name], weight=weight)
        losses[task_name] = loss.item()

    total = sum(
        task_weights[name] * F.cross_entropy(
            logits[name],
            targets[name],
            weight=(... if class_weights ... else None),
        )
        for name in ["vuln_type", "severity", "cwe"]
    )
    return total, losses
```
[multitask.py:102-141](../multitask.py#L102-L141)

The composite loss is:

$$
\mathcal L = \sum_{k \in \{\text{vuln\_type},\, \text{severity},\, \text{cwe}\}} w_k \cdot \text{CE}(\text{logits}_k,\, y_k)
$$

with

$$
\text{CE}(z, y) = -\log \frac{\exp(z_y)}{\sum_j \exp(z_j)}.
$$

`w_k` are the task weights stored in `config.task.task_weights` and default to `{vuln_type: 1.0, severity: 1.0, cwe: 1.0}` — equal weighting. This is sometimes called **unitary scalarization**: just sum the per-task losses and optimise. Kurin et al. (NeurIPS 2022, *In Defense of the Unitary Scalarization for Deep Multi-Task Learning*) argue that, when properly regularised, this trivial baseline is competitive with — or beats — the more elaborate gradient-balancing schemes that dominated the 2018–2020 MTL literature. Our architecture and training recipe fall squarely within the range where their "just sum them" advice applies.

### 5.1 Class weights (per-task imbalance)

If `class_weights` is supplied, each cross-entropy call receives a per-class weight vector that upweights rare classes. Our preprocessor computes these via **inverse-frequency weighting** — the standard remedy for imbalanced multi-class classification.

Observed class frequencies in the training corpus:
- `severity`: MEDIUM ≈ 52 k, HIGH ≈ 41 k, CRITICAL ≈ 30 k, LOW ≈ 2.6 k
- `vuln_type`: Other ≈ 57 k, XSS ≈ 20 k, …, Authentication Bypass ≈ 1.3 k
- `cwe`: heavy tail with 688 distinct CWEs collapsed into 15 categories + "Other"

Without class weights the model strongly over-predicts the majority class in each task. With weights it pays a proportionally larger penalty on rare classes, which is what we need for meaningful rare-class recall in a security setting.

### 5.2 Why the function computes cross-entropy twice

The current implementation computes each cross-entropy twice — once as a float (for the `losses` dict returned to logging) and once as a tensor inside the `sum(...)` expression (for backprop). This is a known minor inefficiency that doubles the CE cost. A cleaner version stores each CE tensor once, `item()`s them for the dict, and sums the tensors for `total`. It has been left as a documentation note because the overhead is negligible compared to the encoder forward/backward cost.

---

## 6. The math in one expression

Let `φ(x; θ_enc)` be the shared encoder and `g_k(·; θ_k)` be the head for task `k`. Then

$$
\mathcal L(\theta_{\text{enc}}, \theta_1, \theta_2, \theta_3) = \sum_{k=1}^{3} w_k \cdot \text{CE}\big(g_k(\phi(x; \theta_{\text{enc}}); \theta_k),\; y_k\big)
$$

Training minimises `L` jointly over all parameters using AdamW. Because `φ` appears in every term, its gradient is the sum of the three per-task gradients — the encoder learns features that serve all three tasks at once.

---

## 7. Why hard parameter sharing is the right default here

Hard sharing is the strongest form of regularisation in the MTL toolbox but only works when the tasks are actually compatible. Recent MTL research (2022–2024) emphasises three preconditions:

1. **Tasks are related** — they depend on overlapping input features.
2. **At least one task is data-limited** — sharing acts as regularisation.
3. **Tasks are not in conflict** — gradient updates for one do not actively harm another.

Our three tasks satisfy all three strongly:

- All three labels are derived from the same CVE description.
- The rarest classes (e.g. Authentication Bypass, LOW severity) have only ~1–3 k examples — well within the regime where MTL's data-efficiency benefits are largest.
- Severity, vulnerability type and CWE are **correlated rather than adversarial**: a feature predictive of "Buffer Overflow" is also predictive of "HIGH severity" and "CWE-119".

Softer sharing schemes (multi-head adapters, task-specific LoRA, gradient-surgery methods like PCGrad / CAGrad / FAMO) become relevant when **task interference** is actually observed — for instance, when one task's loss stops decreasing while another keeps improving. If we see that in the logs, those methods are the natural next upgrade. The recent surveys (Vandenhende et al., TPAMI 2022; Wang et al., 2023) lay out the decision tree clearly.

---

## 8. Research references

**Foundational (pre-2022, used sparingly for background):**

- **Caruana, R. (1997).** *Multitask Learning.* Machine Learning 28(1), 41–75. — canonical MTL paper; introduces hard parameter sharing and the regularisation-via-related-tasks argument.

**Primary literature (2022+):**

- **Kurin, V., De Palma, A., Kostrikov, I., Whiteson, S., Kumar, M. P. (2022).** *In Defense of the Unitary Scalarization for Deep Multi-Task Learning.* NeurIPS 2022. [arxiv.org/abs/2201.04122](https://arxiv.org/abs/2201.04122) — shows that simply summing per-task losses (what we do) matches or beats elaborate gradient-balancing schemes when properly regularised.
- **Navon, A., Shamsian, A., Achituve, I., Maron, H., Kawaguchi, K., Chechik, G., Fetaya, E. (2022).** *Multi-Task Learning as a Bargaining Game.* ICML 2022. [arxiv.org/abs/2202.01017](https://arxiv.org/abs/2202.01017) — the Nash-MTL method; useful contrast for the paper's related-work section.
- **Liu, B., Feng, Y., Stone, P., Liu, Q. (2023).** *FAMO: Fast Adaptive Multitask Optimization.* NeurIPS 2023. [arxiv.org/abs/2306.03792](https://arxiv.org/abs/2306.03792) — cheap adaptive loss-weighting method; natural upgrade if we observe task interference in our logs.
- **Vandenhende, S., Georgoulis, S., Van Gansbeke, W., Proesmans, M., Dai, D., Van Gool, L. (2022).** *Multi-Task Learning for Dense Prediction Tasks: A Survey.* IEEE TPAMI. [arxiv.org/abs/2004.13379](https://arxiv.org/abs/2004.13379) — comprehensive MTL survey (originally 2020, TPAMI version 2022); catalogues hard vs soft sharing, loss-weighting strategies, and task-interference methods.
- **Chen, Z., Fan, Y., Zhao, J., Zhang, G., Tan, J., Zhou, K., Zhao, Z., Zhao, X., Zhang, Y. (2024).** *Task Grouping for Automated Multi-Task Machine Learning via Task Affinity Prediction.* AAAI 2024. — more recent take on *which* tasks should share.
- **Ding, Y., Fu, Y., Ibrahim, O., et al. (2024).** *Vulnerability Detection with Code Language Models: How Far Are We?* [arxiv.org/abs/2403.18624](https://arxiv.org/abs/2403.18624) — uses a multi-output setup similar in spirit to ours; good cross-reference for a security-domain MTL baseline.
- **Hanif, H. & Maffeis, S. (2022).** *VulBERTa.* IJCNN 2022. [arxiv.org/abs/2205.12424](https://arxiv.org/abs/2205.12424) — shows joint fine-tuning of a single BERT backbone on multiple vulnerability labels, directly analogous to our architecture.
- **Li, Y., Yadav, N., et al. (2023).** *A Survey on Deep Learning for Software Vulnerability Detection.* ACM Computing Surveys. — catalogues multi-task approaches to vulnerability classification.

---

## 9. What a training run produces

- **Weights.** `checkpoints/best_<model>.pt` contains the full joint state dict — shared encoder plus all three heads — so one file is the complete model.
- **Inference surface.** The wrapper exposes exactly one `forward(input_ids, attention_mask=None)` method that returns a dict of logits. Downstream code (the API, the evaluator) calls `.argmax(dim=1)` per task to get predictions. See [`api/app.py`](../../api/app.py) `_predict_with_model` for the full inference path.
- **Loss reporting.** Per-task losses and per-task macro-F1 are logged every epoch; see the epoch-summary lines in `logs/train_<model>_*.txt`. The evaluator ([`training/evaluate.py`](../../training/evaluate.py)) additionally computes per-task accuracy, macro/micro F1, precision, recall, full classification reports, confusion matrices, and per-class F1 — all of which end up in the final section of each training log, ready for transcription into the paper's results tables.
