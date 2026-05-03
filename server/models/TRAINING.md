# Model Training Guide

## Overview

This guide explains how to train all vulnerability triage models. Each model learns to predict **3 tasks simultaneously** from CVE description text:

1. **Vulnerability Type** (e.g., CWE-79, CWE-89, Other)
2. **Severity** (LOW, MEDIUM, HIGH, CRITICAL)
3. **CWE Category** (Top 150 CWEs from data)

## Training Data

**Source:** NVD JSON 2.0 files in `data/raw/`

**Fields extracted:**
- `description` → Input text (what the model reads)
- `severity` → Target label from CVSS
- `cwe` → Target label from NVD
- `cvss_score` → Used to derive severity

**Data split:**
- Training: 2023-2025 (~85% train, 15% validation)
- Test: 2026 (held-out year)

**Example record:**
```json
{
  "description": "SQL injection vulnerability in login.php allows remote attackers to execute arbitrary SQL commands via the username parameter",
  "severity": "HIGH",
  "cwe": "CWE-89",
  "cvss_score": 8.5
}
```

## What Models Learn

**Input:** CVE description text only

**Output:** 3 predictions
1. Type (discovered from data - frequent CWEs become types)
2. Severity (4 classes: LOW/MEDIUM/HIGH/CRITICAL)
3. CWE (150 classes: top CWEs + "OTHER")

**Multi-task learning:** One encoder, three heads. All tasks trained together.

## Training Process

### Step 1: Test Data Pipeline

```bash
cd server
python training/test_data.py
```

This verifies:
- Data loads correctly
- Vocabulary builds
- Labels encode properly
- No missing fields

### Step 2: Train Models

**Quick test (3 epochs, ~5-10 min):**
```bash
python training/train_model.py --model cnn --epochs 3
```

**Full training:**

```bash
# CNN - Fastest (10-20 min on CPU)
python training/train_model.py --model cnn --epochs 10

# GRU - Fast RNN (20-40 min on CPU)
python training/train_model.py --model gru --epochs 10

# LSTM - Slower but accurate (40-80 min on CPU)
python training/train_model.py --model lstm --epochs 10

# RCNN - Hybrid (30-60 min on CPU)
python training/train_model.py --model rcnn --epochs 10

# TextGCN - Graph-based (15-30 min on CPU)
python training/train_model.py --model textgcn --epochs 10

# Train all models
python training/train_model.py --model all --epochs 10
```

**Custom data split:**
```bash
python training/train_model.py --model cnn --epochs 10 \
  --train-start 2024 --train-end 2025 --test-year 2026
```

### Step 3: Monitor Training

**Console output:**
```
Epoch 1/10 - Train Loss: 2.4531, Val Loss: 2.1234, 
Acc: Type=0.654, Severity=0.823, CWE=0.512, 
F1: Type=0.621, Severity=0.801, CWE=0.489
```

**Logs saved to:** `logs/{model}_{timestamp}.json`

**Example log:**
```json
[
  {
    "epoch": 1,
    "train_loss": 2.4531,
    "val_loss": 2.1234,
    "accuracy_type": 0.654,
    "accuracy_severity": 0.823,
    "accuracy_cwe": 0.512,
    "f1_type": 0.621,
    "f1_severity": 0.801,
    "f1_cwe": 0.489,
    "avg_accuracy": 0.663
  }
]
```

### Step 4: Checkpoints

**Saved to:** `checkpoints/{model}_best.pt`

**Also saved:**
- `checkpoints/preprocessor.pkl` - Vocabulary and tokenizer
- `checkpoints/labels.pkl` - Label encoders

**What's in a checkpoint:**
- Model weights (encoder + 3 heads)
- Optimizer state
- Best validation metrics

## Model Comparison

| Model | Speed | Accuracy | Memory | Best For |
|-------|-------|----------|--------|----------|
| **CNN** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | Low | Fast baseline, production |
| **GRU** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | Low | Best speed/accuracy trade-off |
| **LSTM** | ⭐⭐⭐ | ⭐⭐⭐⭐ | Medium | Sequential understanding |
| **RCNN** | ⭐⭐⭐ | ⭐⭐⭐⭐ | Medium | Hybrid approach |
| **TextGCN** | ⭐⭐⭐ | ⭐⭐⭐ | Medium | Graph-based experiments |
| **BERT** | ⭐ | ⭐⭐⭐⭐⭐ | High | Maximum accuracy (GPU) |
| **SecureBERT** | ⭐ | ⭐⭐⭐⭐⭐ | High | Security domain (GPU) |

## Expected Results

**Typical accuracy on 2026 test set:**

| Task | CNN | GRU | LSTM | RCNN |
|------|-----|-----|------|------|
| Type | 65-70% | 68-73% | 70-75% | 72-77% |
| Severity | 85-88% | 87-90% | 88-91% | 89-92% |
| CWE | 55-60% | 58-63% | 60-65% | 62-67% |

**Why severity is easiest:**
- Only 4 classes
- Strong signal from CVSS score
- Clear patterns in descriptions

**Why CWE is hardest:**
- 150 classes (fine-grained)
- Imbalanced distribution
- Similar descriptions for different CWEs

## Training Configuration

All hyperparameters in `config.py`:

```python
# Data
MAX_VOCAB_SIZE = 50000      # Top N tokens
MAX_SEQ_LENGTH = 256        # Truncate/pad to this length
TOP_CWE_COUNT = 150         # Number of CWE classes
MIN_TYPE_SAMPLES = 100      # Min samples for a type

# Training
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 10
TRAIN_VAL_SPLIT = 0.85

# Model architecture
EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_FILTERS = 128
DROPOUT = 0.3
```

## Troubleshooting

**Out of memory:**
- Reduce `BATCH_SIZE` in `config.py`
- Use CNN instead of LSTM
- Reduce `MAX_SEQ_LENGTH`

**Training too slow:**
- Use CNN (fastest)
- Reduce `EPOCHS`
- Train on subset: `--train-start 2025 --train-end 2025`

**Poor accuracy:**
- Train longer (more epochs)
- Try different model (LSTM/GRU)
- Check data quality with `test_data.py`

**Model not saving:**
- Check `checkpoints/` directory exists
- Verify disk space
- Check file permissions

## Visualize Training

Generate plots from logs:

```bash
python utils/analytics.py logs/cnn_20240101_120000.json analytics/cnn/
```

Creates:
- `analytics/cnn/loss.png` - Training/validation loss
- `analytics/cnn/accuracy.png` - Task-wise accuracy

## Using Trained Models

**Load in Python:**
```python
import torch
from models.cnn import CNNEncoder
from models.multitask import MultiTaskModel

# Load checkpoint
encoder = CNNEncoder(vocab_size=50000)
model = MultiTaskModel(encoder, num_types=20, num_severities=4, num_cwes=151)
model.load_state_dict(torch.load('checkpoints/cnn_best.pt'))
model.eval()

# Predict
with torch.no_grad():
    type_logits, severity_logits, cwe_logits = model(input_tensor)
```

**Via API:**
```bash
# Start server (auto-loads all checkpoints)
python main.py

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"description": "SQL injection in login form", "model": "cnn"}'
```

## Advanced Training

**Custom learning rate:**
Edit `config.py`:
```python
LEARNING_RATE = 0.0005  # Lower for fine-tuning
```

**Early stopping:**
Training stops automatically if validation doesn't improve (built-in).

**Resume training:**
Currently not supported - training starts fresh each time.

**Ensemble:**
Train multiple models, then use ensemble mode in API:
```bash
curl -X POST http://localhost:8000/predict \
  -d '{"description": "...", "model": "ensemble"}'
```

## Next Steps

1. Train CNN first (fastest feedback)
2. If accuracy is good, train GRU/LSTM
3. Generate analytics plots
4. Start API server
5. Test predictions via `/predict` endpoint

## Questions?

- Check model architecture: `models/readme/{model}.md`
- Review training logs: `logs/`
- Test data pipeline: `python training/test_data.py`
