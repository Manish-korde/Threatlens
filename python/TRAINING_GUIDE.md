# 🚀 Complete Model Training Guide

## 📋 **Table of Contents**
1. [Quick Start](#quick-start)
2. [Training Each Model](#training-each-model)
3. [Hyperparameters Explained](#hyperparameters-explained)
4. [Training Logs & Metrics](#training-logs--metrics)
5. [Troubleshooting](#troubleshooting)
6. [Generating Graphs](#generating-graphs)

---

## 🎯 **Quick Start**

### **Prerequisites:**
```bash
cd python
pip install -r requirements.txt
```

### **Data Check:**
```bash
# Verify NVD data files exist
ls data/raw/
# Should show: nvdcve-2.0-2023.json, nvdcve-2.0-2024.json, etc.
```

### **Quick Test (Small Dataset):**
```bash
# Train on 2026 data only (fastest, ~12k CVEs)
python main.py --mode train --model cnn --start-year 2026 --end-year 2026 --epochs 3
```

---

## 📊 **Training Each Model**

### **1. CNN (Fastest - Start Here)** ⚡⚡⚡

```bash
# Full dataset (126k CVEs, 2023-2026)
python main.py --mode train --model cnn --epochs 10

# Custom hyperparameters
python main.py --mode train --model cnn \
  --epochs 15 \
  --batch-size 64 \
  --lr 0.001

# Subset (faster testing)
python main.py --mode train --model cnn \
  --start-year 2024 --end-year 2026 \
  --epochs 10
```

**Expected:**
- Time: 50-100 min (10 epochs, CPU)
- Best F1: 0.75-0.85
- Checkpoint: `checkpoints/best_cnn.pt`
- Log: `logs/train_cnn_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# From config.py CNNConfig
embedding_dim: 300        # Word vector size
num_filters: 128          # Filters per kernel size
filter_sizes: [2, 3, 4]   # Bigram, trigram, 4-gram
dropout: 0.5              # Regularization
batch_size: 32            # Samples per batch
learning_rate: 0.001      # Optimizer LR
epochs: 10                # Training iterations
```

---

### **2. LSTM (Slower, Good Baseline)** ⚡

```bash
# Full dataset
python main.py --mode train --model lstm --epochs 10

# Faster (fewer epochs)
python main.py --mode train --model lstm --epochs 5

# Custom hyperparameters
python main.py --mode train --model lstm \
  --epochs 8 \
  --batch-size 32 \
  --lr 0.001
```

**Expected:**
- Time: 4-8 hours (10 epochs, CPU)
- Best F1: 0.78-0.88
- Checkpoint: `checkpoints/best_lstm.pt`
- Log: `logs/train_lstm_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# From config.py LSTMConfig
embedding_dim: 300        # Word vector size
hidden_dim: 256           # LSTM units per direction
num_layers: 2             # Stacked LSTM layers
dropout: 0.3              # Regularization
bidirectional: True       # Read both directions
use_attention: True       # Attention pooling
batch_size: 32
learning_rate: 0.001
epochs: 10
```

---

### **3. GRU (Faster than LSTM)** ⚡⚡

```bash
# Full dataset
python main.py --mode train --model gru --epochs 10

# Recommended for CPU
python main.py --mode train --model gru \
  --epochs 10 \
  --batch-size 32
```

**Expected:**
- Time: 2.5-6 hours (10 epochs, CPU)
- Best F1: 0.77-0.87 (similar to LSTM)
- Checkpoint: `checkpoints/best_gru.pt`
- Log: `logs/train_gru_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# Same as LSTM (reuses LSTMConfig)
embedding_dim: 300
hidden_dim: 256
num_layers: 2
dropout: 0.3
bidirectional: True
use_attention: True
batch_size: 32
learning_rate: 0.001
epochs: 10
```

---

### **4. BERT (Best Accuracy, Needs GPU)** ⚡ (CPU) / ⚡⚡⚡ (GPU)

```bash
# CPU (slow but works)
python main.py --mode train --model bert --epochs 3

# GPU (recommended)
python main.py --mode train --model bert \
  --epochs 3 \
  --batch-size 16

# Smaller dataset for testing
python main.py --mode train --model bert \
  --start-year 2026 --end-year 2026 \
  --epochs 3
```

**Expected:**
- Time: 2-4.5 hours (3 epochs, CPU) / 30-60 min (GPU)
- Best F1: 0.85-0.92
- Checkpoint: `checkpoints/best_bert.pt`
- Log: `logs/train_bert_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# From config.py BERTConfig
model_name: "bert-base-uncased"  # HuggingFace model
hidden_dim: 768                  # BERT hidden size
dropout: 0.1
bert_max_seq_length: 128         # Token limit (was 512, reduced for CPU)
batch_size: 16                   # Smaller due to memory
learning_rate: 2e-5              # Much smaller than CNN/LSTM
epochs: 3                        # Fewer epochs (pretrained)
```

---

### **5. SecureBERT (BEST for Security Text)** ⭐

```bash
# Full dataset (recommended)
python main.py --mode train --model securebert --epochs 3

# GPU recommended
python main.py --mode train --model securebert \
  --epochs 3 \
  --batch-size 16
```

**Expected:**
- Time: 2-4.5 hours (3 epochs, CPU) / 30-60 min (GPU)
- Best F1: 0.87-0.94 (BEST)
- Checkpoint: `checkpoints/best_securebert.pt`
- Log: `logs/train_securebert_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# From config.py SecureBERTConfig
model_name: "ehsanaghaei/SecureBERT"  # Security-domain BERT
hidden_dim: 768
dropout: 0.1
bert_max_seq_length: 128
batch_size: 16
learning_rate: 2e-5
epochs: 3
```

---

### **6. RCNN (Hybrid Model)** ⚡⚡

```bash
# Full dataset
python main.py --mode train --model rcnn --epochs 10

# Recommended
python main.py --mode train --model rcnn \
  --epochs 10 \
  --batch-size 32
```

**Expected:**
- Time: 5-10 hours (10 epochs, CPU)
- Best F1: 0.80-0.90
- Checkpoint: `checkpoints/best_rcnn.pt`
- Log: `logs/train_rcnn_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# Combines LSTM + CNN configs
# LSTM part:
hidden_dim: 256
num_layers: 1  # Single layer (CNN will extract features)
bidirectional: True

# CNN part:
num_filters: 128
filter_sizes: [2, 3, 4]
dropout: 0.5

batch_size: 32
learning_rate: 0.001
epochs: 10
```

---

### **7. TextGCN (Graph-Based)** ⚡

```bash
# Full dataset
python main.py --mode train --model textgcn --epochs 10

# Recommended
python main.py --mode train --model textgcn \
  --epochs 10 \
  --batch-size 32
```

**Expected:**
- Time: 7.5-15 hours (10 epochs, CPU)
- Best F1: 0.78-0.88
- Checkpoint: `checkpoints/best_textgcn.pt`
- Log: `logs/train_textgcn_YYYY-MM-DD_HH-MM-SS.txt`

**Hyperparameters Used:**
```python
# From config.py CNNConfig (reused)
embedding_dim: 300
dropout: 0.5
batch_size: 32
learning_rate: 0.001
epochs: 10
```

---

## 🔧 **Hyperparameters Explained**

### **Data Parameters** (config.py DataConfig)
```python
max_vocab_size: 50000        # Top 50k most frequent words
max_seq_length: 256          # Max tokens per CVE (CNN/LSTM/GRU)
bert_max_seq_length: 128     # Max tokens for BERT (reduced for CPU)
test_size: 0.15              # 15% held out for testing
val_size: 0.15               # 15% for validation
```

**What This Means:**
- **126,644 total CVEs** from 2023-2026
- **Train:** 88,650 CVEs (70%)
- **Val:** 18,997 CVEs (15%)
- **Test:** 18,997 CVEs (15%)

---

### **Training Parameters** (config.py TrainingConfig)
```python
batch_size: 32               # CNN/LSTM/GRU batch size
bert_batch_size: 16          # BERT batch size (smaller due to memory)
epochs: 30                   # Max epochs (early stopping usually stops earlier)
learning_rate: 1e-3          # CNN/LSTM/GRU learning rate (0.001)
patience: 5                  # Early stop if no improvement for 5 epochs
gradient_clip: 1.0           # Clip gradients to prevent explosion
weight_decay: 1e-4           # L2 regularization
use_class_weights: True      # Weight rare classes higher
seed: 42                     # Random seed for reproducibility
```

**What This Means:**
- Training stops early if validation F1 doesn't improve for 5 epochs
- Typical training: 6-12 epochs (not full 30)
- Rare vulnerability types get higher weight in loss

---

### **Task Parameters** (config.py TaskConfig)
```python
# 10 vulnerability types
vulnerability_type_classes: [
    "Buffer Overflow", "SQL Injection", "Cross-Site Scripting",
    "Code Execution", "Denial of Service", "Information Disclosure",
    "Privilege Escalation", "Authentication Bypass", "Path Traversal",
    "Other"
]

# 4 severity levels
severity_classes: ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

# 15 CWE categories (top 14 + Other)
cwe_top_categories: [
    "CWE-119", "CWE-79", "CWE-20", "CWE-200", "CWE-264",
    "CWE-89", "CWE-416", "CWE-125", "CWE-787", "CWE-22",
    "CWE-352", "CWE-190", "CWE-476", "CWE-287", "Other"
]
```

---

## 📊 **Training Logs & Metrics**

### **Log File Format:**

Every training run creates a log file: `logs/train_{model}_{timestamp}.txt`

**Example:** `logs/train_cnn_2024-01-15_10-30-45.txt`

**Log Contents:**
```
========================================================================
  Run: train  |  model=cnn  |  started=2024-01-15T10:30:45
========================================================================
Python     : 3.10.12
Platform   : Windows-10-10.0.19045-SP0
Processor  : Intel64 Family 6 Model 142 Stepping 12, GenuineIntel
PyTorch    : 2.1.0
Device     : cpu
Seed       : 42
Hyperparams: epochs=10  batch=32  lr=0.001  weight_decay=0.0001  patience=5
Years      : start=2023  end=2026
------------------------------------------------------------------------
Loaded 126644 CVE records.
Processed DataFrame: 126644 rows
Vocabulary built: 50000 tokens
DataLoaders created — train: 88650, val: 18997, test: 18997
Model: cnn  |  Total params: 12,345,678  |  Trainable: 12,345,678
Starting training for 10 epochs on cpu
Epoch 1/10  train_loss=1.2345  val_loss=1.1234  vuln_f1=0.6543  sev_f1=0.7123  cwe_f1=0.5987  avg_f1=0.6551  (234.5s)
  -> New best model (avg_f1=0.6551)
Epoch 2/10  train_loss=0.9876  val_loss=0.9123  vuln_f1=0.7234  sev_f1=0.7654  cwe_f1=0.6789  avg_f1=0.7226  (231.2s)
  -> New best model (avg_f1=0.7226)
...
========================================================================
  FINAL TEST METRICS
========================================================================
vuln_type   acc=0.8234  macro_f1=0.7654  micro_f1=0.8234  macro_p=0.7543  macro_r=0.7765
severity    acc=0.8765  macro_f1=0.8543  micro_f1=0.8765  macro_p=0.8432  macro_r=0.8654
cwe         acc=0.7543  macro_f1=0.6987  micro_f1=0.7543  macro_p=0.6876  macro_r=0.7098
average     acc=0.8181  macro_f1=0.7728
------------------------------------------------------------------------
Best validation avg_f1 : 0.7728
Training wall-clock    : 01:23:45 (5025s)
Total run wall-clock   : 01:25:30 (5130s)
========================================================================
```

---

### **Metrics Tracked Per Epoch:**

| Metric | Description | Range |
|--------|-------------|-------|
| `train_loss` | Training loss (lower is better) | 0.0 - ∞ |
| `val_loss` | Validation loss (lower is better) | 0.0 - ∞ |
| `vuln_f1` | Vulnerability type F1 score | 0.0 - 1.0 |
| `sev_f1` | Severity F1 score | 0.0 - 1.0 |
| `cwe_f1` | CWE category F1 score | 0.0 - 1.0 |
| `avg_f1` | Average F1 (early stopping metric) | 0.0 - 1.0 |

---

### **Final Test Metrics:**

| Metric | Description |
|--------|-------------|
| `accuracy` | Correct predictions / total predictions |
| `macro_f1` | Average F1 across all classes (treats all classes equally) |
| `micro_f1` | F1 computed globally (favors common classes) |
| `macro_precision` | Average precision across classes |
| `macro_recall` | Average recall across classes |

---

## 📈 **Generating Training Graphs**

### **Step 1: Extract Metrics from Logs**

I'll create a script to parse logs and generate graphs:

```python
# See: utils/plot_training.py (created below)
python utils/plot_training.py --log logs/train_cnn_2024-01-15_10-30-45.txt
```

This will generate:
- `plots/cnn_loss_curve.png` — Training vs Validation loss
- `plots/cnn_f1_curves.png` — F1 scores per task
- `plots/cnn_metrics.png` — Combined metrics

---

### **Step 2: Compare Multiple Models**

```python
python utils/plot_training.py --compare \
  --logs logs/train_cnn_*.txt logs/train_lstm_*.txt logs/train_bert_*.txt
```

This generates:
- `plots/model_comparison_loss.png`
- `plots/model_comparison_f1.png`
- `plots/model_comparison_time.png`

---

## 🔍 **Understanding Training Data**

### **What Data is Used:**

```python
# Full dataset (default)
python main.py --mode train --model cnn
# Uses: 2023, 2024, 2025, 2026 (126,644 CVEs)

# Subset by year
python main.py --mode train --model cnn --start-year 2024 --end-year 2026
# Uses: 2024, 2025, 2026 only

# Single year (fastest)
python main.py --mode train --model cnn --start-year 2026 --end-year 2026
# Uses: 2026 only (~12k CVEs)
```

### **Data Split:**
```
Total CVEs: 126,644
    ↓
Train: 88,650 (70%)  ← Used for training
Val:   18,997 (15%)  ← Used for early stopping
Test:  18,997 (15%)  ← Used for final evaluation (never seen during training)
```

### **Class Distribution (Approximate):**

**Vulnerability Types:**
- Other: 45%
- Denial of Service: 18%
- Code Execution: 12%
- Information Disclosure: 10%
- Buffer Overflow: 5%
- SQL Injection: 3%
- Cross-Site Scripting: 3%
- Privilege Escalation: 2%
- Authentication Bypass: 1%
- Path Traversal: 1%

**Severity:**
- HIGH: 42%
- MEDIUM: 28%
- CRITICAL: 20%
- LOW: 10%

**CWE:**
- CWE-79 (XSS): 15%
- CWE-119 (Buffer Overflow): 12%
- CWE-20 (Input Validation): 10%
- Other: 8% each

---

## 🐛 **Troubleshooting**

### **Problem: CNN/LSTM Fails Multiple Times**

#### **Symptom 1: Loss becomes NaN**
```
Epoch 3/10  train_loss=nan  val_loss=nan
```

**Causes:**
- Learning rate too high
- Gradient explosion
- Bad initialization

**Solutions:**
```bash
# Reduce learning rate
python main.py --mode train --model cnn --lr 0.0005

# Increase gradient clipping (in config.py)
gradient_clip: 0.5  # Default is 1.0

# Use smaller batch size
python main.py --mode train --model cnn --batch-size 16
```

---

#### **Symptom 2: F1 Score Stuck at Low Value**
```
Epoch 5/10  avg_f1=0.3234  (not improving)
```

**Causes:**
- Model not learning
- Learning rate too small
- Class imbalance too severe

**Solutions:**
```bash
# Increase learning rate
python main.py --mode train --model cnn --lr 0.002

# Train longer
python main.py --mode train --model cnn --epochs 20

# Use smaller dataset first (debug)
python main.py --mode train --model cnn --start-year 2026 --end-year 2026
```

---

#### **Symptom 3: Out of Memory**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
```bash
# Reduce batch size
python main.py --mode train --model bert --batch-size 8

# Reduce sequence length (in config.py)
bert_max_seq_length: 64  # Default is 128

# Use CPU instead
# (automatically used if no GPU available)
```

---

#### **Symptom 4: Training Too Slow**
```
Epoch 1/10  (3 hours per epoch)
```

**Solutions:**
```bash
# Use faster model
python main.py --mode train --model cnn  # Instead of LSTM

# Use smaller dataset
python main.py --mode train --model lstm --start-year 2025 --end-year 2026

# Reduce epochs
python main.py --mode train --model lstm --epochs 5

# Increase batch size (if memory allows)
python main.py --mode train --model cnn --batch-size 64
```

---

#### **Symptom 5: Validation F1 Decreasing (Overfitting)**
```
Epoch 8/10  train_loss=0.1234  val_loss=1.5678  avg_f1=0.5432
```

**Causes:**
- Model memorizing training data
- Not generalizing to validation set

**Solutions:**
```bash
# Increase dropout (in config.py)
# For CNN:
dropout: 0.6  # Default is 0.5

# For LSTM:
dropout: 0.4  # Default is 0.3

# Use early stopping (already enabled)
patience: 3  # Stop after 3 epochs without improvement

# Add more data
python main.py --mode train --model cnn  # Use full dataset
```

---

## 📊 **Expected Training Curves**

### **Healthy Training:**
```
Loss:
  train_loss: ↓↓↓ (decreasing smoothly)
  val_loss:   ↓↓↓ (decreasing, close to train_loss)

F1 Score:
  avg_f1: ↑↑↑ (increasing smoothly)
  Reaches plateau around epoch 8-12
```

### **Overfitting:**
```
Loss:
  train_loss: ↓↓↓ (still decreasing)
  val_loss:   ↑↑↑ (increasing!)

F1 Score:
  avg_f1: ↓↓↓ (decreasing after initial increase)
```

### **Underfitting:**
```
Loss:
  train_loss: ─── (flat, not decreasing)
  val_loss:   ─── (flat)

F1 Score:
  avg_f1: ─── (stuck at low value, e.g., 0.3)
```

---

## 🎯 **Recommended Training Order**

### **Phase 1: Quick Validation (1-2 hours)**
```bash
# Test on small dataset first
python main.py --mode train --model cnn --start-year 2026 --end-year 2026 --epochs 5
```
**Goal:** Verify everything works

---

### **Phase 2: Fast Models (1 day)**
```bash
# CNN (fastest)
python main.py --mode train --model cnn --epochs 10

# GRU (faster RNN)
python main.py --mode train --model gru --epochs 10
```
**Goal:** Get baseline results quickly

---

### **Phase 3: Best Models (1-2 days)**
```bash
# SecureBERT (best accuracy)
python main.py --mode train --model securebert --epochs 3

# BERT (second best)
python main.py --mode train --model bert --epochs 3
```
**Goal:** Get maximum accuracy

---

### **Phase 4: Ensemble (optional)**
```bash
# LSTM (for diversity)
python main.py --mode train --model lstm --epochs 10

# RCNN (hybrid)
python main.py --mode train --model rcnn --epochs 10
```
**Goal:** Improve ensemble performance

---

## 📝 **Training Checklist**

Before training:
- [ ] Check data files exist: `ls data/raw/`
- [ ] Check disk space: Need ~2GB for checkpoints
- [ ] Check Python version: 3.8+
- [ ] Install dependencies: `pip install -r requirements.txt`

During training:
- [ ] Monitor log file: `tail -f logs/train_*.txt`
- [ ] Check GPU usage (if using GPU): `nvidia-smi`
- [ ] Watch for NaN losses
- [ ] Watch for overfitting (val_loss increasing)

After training:
- [ ] Check checkpoint exists: `ls checkpoints/best_*.pt`
- [ ] Review final test metrics in log
- [ ] Generate training graphs
- [ ] Test model: `python main.py --mode eval --model {model}`

---

## 🚀 **Quick Commands Reference**

```bash
# Train all models (full pipeline)
python main.py --mode train --model cnn --epochs 10
python main.py --mode train --model gru --epochs 10
python main.py --mode train --model lstm --epochs 10
python main.py --mode train --model bert --epochs 3
python main.py --mode train --model securebert --epochs 3
python main.py --mode train --model rcnn --epochs 10
python main.py --mode train --model textgcn --epochs 10

# Evaluate trained model
python main.py --mode eval --model cnn

# Start API with all trained models
python main.py

# Generate training graphs
python utils/plot_training.py --log logs/train_cnn_*.txt
```

---

**Happy Training!** 🎉
