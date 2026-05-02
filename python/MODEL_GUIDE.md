# Model Architecture Guide — Threat Intelligence NLP

This document explains all 6 implemented models, their theoretical foundations, and why each is suitable for vulnerability classification.

---

## **Overview: What We're Solving**

**Task:** Multi-task text classification of CVE vulnerability descriptions

**Input:** Plain-English vulnerability description (e.g., "A buffer overflow in Apache HTTP Server 2.4.51 allows remote code execution...")

**Output:** Three predictions:
1. **Vulnerability Type** (10 classes): SQL Injection, Buffer Overflow, XSS, etc.
2. **Severity** (4 classes): LOW, MEDIUM, HIGH, CRITICAL
3. **CWE Category** (15 classes): CWE-79, CWE-89, CWE-119, etc.

**Architecture:** Multi-task learning with shared encoder + 3 task-specific heads

```
CVE Description Text
        ↓
   ENCODER (shared)
        ↓
   Fixed-size vector
    ↙    ↓    ↘
 Head1  Head2  Head3
 Type   Sev    CWE
```

---

## **Model 1: CNN (Convolutional Neural Network)**

### **Status:** ✅ Implemented (`models/cnn_model.py`)

### **Architecture:**
```
Embedding (300d)
    ↓
Conv1d filters: [2-gram, 3-gram, 4-gram] × 128 filters each
    ↓
Max-over-time pooling
    ↓
Concatenate → FC(256) → Dropout
```

### **How It Works:**
- Treats text as a 1D sequence of word embeddings
- Parallel convolutional filters detect local n-gram patterns:
  - 2-gram filter: "SQL injection", "buffer overflow"
  - 3-gram filter: "remote code execution"
  - 4-gram filter: "denial of service attack"
- Max-pooling extracts the strongest pattern match per filter
- Fast: no recurrence, fully parallelizable

### **Why Suitable for CVE Analysis:**
✅ **Pattern detection:** CVE descriptions contain key phrases that signal vulnerability types  
✅ **Speed:** Fastest model (~5-10 min/epoch on CPU)  
✅ **Efficiency:** ~12M parameters, low memory footprint  
✅ **Baseline:** Good starting point, easy to train  

### **Limitations:**
❌ No long-range dependencies (only sees local n-grams)  
❌ Position-invariant (doesn't care about word order beyond n-grams)  

### **Expected Performance:**
- Accuracy: ⭐⭐⭐ (Good)
- Speed: ⚡⚡⚡ (Very Fast)
- Training time: 20-40 min for 10 epochs on CPU

---

## **Model 2: LSTM (Long Short-Term Memory)**

### **Status:** ✅ Implemented (`models/lstm_model.py`)

### **Architecture:**
```
Embedding (300d)
    ↓
BiLSTM (2 layers, 256 units/direction)
    ↓
Self-attention pooling
    ↓
Dropout → Output (512d)
```

### **How It Works:**
- Recurrent network that reads text sequentially (left→right and right→left)
- LSTM cells maintain memory across timesteps via gates:
  - **Forget gate:** What to discard from memory
  - **Input gate:** What new info to store
  - **Output gate:** What to output at this timestep
- Bidirectional: combines forward and backward context
- Attention: learns which words are most important

### **Why Suitable for CVE Analysis:**
✅ **Sequential understanding:** Captures causal flow ("allows attackers to execute...")  
✅ **Long-range dependencies:** Connects "buffer overflow" at start with "code execution" at end  
✅ **Context-aware:** Word meaning depends on surrounding words  
✅ **Attention:** Focuses on vulnerability indicators  

### **Limitations:**
❌ Slow: sequential processing, can't parallelize across time  
❌ Vanishing gradients: struggles with very long sequences (>500 tokens)  

### **Expected Performance:**
- Accuracy: ⭐⭐⭐ (Good)
- Speed: ⚡ (Slow — 25-50 min/epoch on CPU)
- Training time: 3-6 hours for 10 epochs on CPU

---

## **Model 3: BERT (Bidirectional Encoder Representations from Transformers)**

### **Status:** ✅ Implemented (`models/bert_model.py`)

### **Architecture:**
```
BERT Tokenizer (WordPiece)
    ↓
BERT-base-uncased (12 layers, 768 hidden, 110M params)
    ↓
[CLS] token representation
    ↓
Dropout → FC(768) → Output
```

### **How It Works:**
- Pretrained transformer with self-attention mechanism
- Attention: every word attends to every other word (all-to-all)
- Pretrained on massive text corpus (Wikipedia + BookCorpus)
- Fine-tuned on CVE descriptions
- [CLS] token: special token whose representation summarizes the whole text

### **Why Suitable for CVE Analysis:**
✅ **State-of-the-art:** Best accuracy among all models  
✅ **Transfer learning:** Pretrained knowledge helps with limited CVE data  
✅ **Contextual embeddings:** Word meaning changes based on full context  
✅ **Attention:** Captures complex relationships between distant words  

### **Limitations:**
❌ Slow: 110M parameters, requires GPU for practical training  
❌ Memory-intensive: quadratic attention complexity  
❌ Overkill for simple patterns (CNN might be enough)  

### **Expected Performance:**
- Accuracy: ⭐⭐⭐⭐⭐ (Excellent)
- Speed: ⚡ (Slow on CPU, fast on GPU)
- Training time: 45 min – 1.5 hr/epoch on CPU, 2-4 min/epoch on GPU

---

## **Model 4: GRU (Gated Recurrent Unit)**

### **Status:** ✅ Implemented (`models/gru_model.py`)

### **Architecture:**
```
Embedding (300d)
    ↓
BiGRU (2 layers, 256 units/direction)
    ↓
Self-attention pooling
    ↓
Dropout → Output (512d)
```

### **How It Works:**
- Simplified version of LSTM with only 2 gates (vs 3 in LSTM):
  - **Reset gate:** How much past info to forget
  - **Update gate:** How much new info to add
- No separate cell state (only hidden state)
- Fewer parameters → faster training, less overfitting

### **Why Suitable for CVE Analysis:**
✅ **Faster than LSTM:** 20-30% speedup with similar accuracy  
✅ **Sequential understanding:** Same benefits as LSTM  
✅ **Less overfitting:** Simpler architecture, better for medium-sized datasets  
✅ **Ensemble diversity:** Different from CNN/BERT, adds variety  

### **Limitations:**
❌ Still sequential (can't parallelize like CNN)  
❌ Slightly less expressive than LSTM (but rarely matters in practice)  

### **Expected Performance:**
- Accuracy: ⭐⭐⭐ (Good, similar to LSTM)
- Speed: ⚡⚡ (Faster than LSTM)
- Training time: 15-35 min/epoch on CPU

---

## **Model 5: RCNN (Recurrent Convolutional Neural Network)**

### **Status:** ✅ Implemented (`models/rcnn_model.py`)

### **Architecture:**
```
Embedding (300d)
    ↓
BiLSTM (1 layer, 256 units/direction) → contextualized embeddings
    ↓
Conv1d filters: [2-gram, 3-gram, 4-gram] × 128 filters each
    ↓
Max-over-time pooling
    ↓
FC(256) → Dropout → Output
```

### **How It Works:**
- **Step 1:** BiLSTM enriches each word with context from surrounding words
- **Step 2:** CNN detects patterns in these contextualized representations
- **Hybrid:** Combines sequential understanding (LSTM) + pattern detection (CNN)

### **Why Suitable for CVE Analysis:**
✅ **Best of both worlds:** Sequential context + local patterns  
✅ **Contextual n-grams:** CNN sees "SQL injection" with context from LSTM  
✅ **Higher accuracy:** Often outperforms pure LSTM or pure CNN  
✅ **Ensemble diversity:** Unique architecture, complements other models  

### **Limitations:**
❌ Slower than pure CNN (has LSTM component)  
❌ More parameters (~25-30M)  
❌ More complex to tune  

### **Expected Performance:**
- Accuracy: ⭐⭐⭐⭐ (Very Good, between LSTM and BERT)
- Speed: ⚡⚡ (Medium)
- Training time: 30-60 min/epoch on CPU

---

## **Model 6: TextGCN (Text Graph Convolutional Network)**

### **Status:** ✅ Implemented (`models/textgcn_model.py`)

### **Architecture:**
```
Embedding (300d)
    ↓
Build word co-occurrence graph (per document)
    ↓
GCN Layer 1 (300 → 256)
    ↓
GCN Layer 2 (256 → 256)
    ↓
Mean pooling over word nodes
    ↓
FC(256) → Dropout → Output
```

### **How It Works:**
- Treats text as a graph: nodes = words, edges = co-occurrence
- Graph Convolutional Network (GCN) aggregates features from neighboring words
- Each word's representation is updated based on words it co-occurs with
- Captures global corpus structure (not just local context)

### **Why Suitable for CVE Analysis:**
✅ **Domain-specific relationships:** Learns that "SQL" + "injection" co-occur  
✅ **Corpus-level patterns:** Leverages entire NVD dataset structure  
✅ **No pretrained embeddings needed:** Learns from scratch on CVE data  
✅ **Research novelty:** Cutting-edge approach, good for experimentation  

### **Limitations:**
❌ Complex: requires graph construction  
❌ Slow: graph operations are expensive  
❌ Memory-intensive: stores full graph in memory  
❌ Less practical for production (more of a research model)  

### **Expected Performance:**
- Accuracy: ⭐⭐⭐⭐ (Very Good on domain-specific text)
- Speed: ⚡ (Slow — graph construction overhead)
- Training time: 45-90 min/epoch on CPU

---

## **Comparison Table**

| Model | Params | Speed | Accuracy | Best For | Training Time (10 epochs, CPU) |
|-------|--------|-------|----------|----------|-------------------------------|
| **CNN** | 12M | ⚡⚡⚡ | ⭐⭐⭐ | Baseline, n-gram patterns | 20-40 min |
| **LSTM** | 19M | ⚡ | ⭐⭐⭐ | Sequential dependencies | 3-6 hours |
| **GRU** | 14M | ⚡⚡ | ⭐⭐⭐ | Faster RNN alternative | 2-4 hours |
| **BERT** | 110M | ⚡ (CPU) / ⚡⚡⚡ (GPU) | ⭐⭐⭐⭐⭐ | Max accuracy | 8-15 hours (CPU) / 30-60 min (GPU) |
| **RCNN** | 25M | ⚡⚡ | ⭐⭐⭐⭐ | Hybrid features | 5-10 hours |
| **TextGCN** | 15M | ⚡ | ⭐⭐⭐⭐ | Corpus structure | 8-15 hours |

---

## **Which Model Should You Use?**

### **For Quick Experimentation:**
→ **CNN** — fastest to train, good baseline

### **For Best Accuracy:**
→ **BERT** — state-of-the-art, but needs GPU

### **For CPU Training:**
→ **GRU** or **CNN** — good balance of speed and accuracy

### **For Ensemble:**
→ **All of them** — diversity improves ensemble performance

### **For Research/Novelty:**
→ **TextGCN** or **RCNN** — unique approaches, interesting results

---

## **Training Commands**

```bash
# CNN (fastest)
python main.py --mode train --model cnn --epochs 10

# LSTM (classic RNN)
python main.py --mode train --model lstm --epochs 10

# GRU (faster RNN)
python main.py --mode train --model gru --epochs 10

# BERT (best accuracy, needs GPU)
python main.py --mode train --model bert --epochs 3

# RCNN (hybrid)
python main.py --mode train --model rcnn --epochs 10

# TextGCN (graph-based)
python main.py --mode train --model textgcn --epochs 10
```

---

## **API Usage**

After training, the API auto-loads all available models:

```bash
# Start server
python main.py

# Use specific model
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"description": "SQL injection in login form", "model": "cnn"}'

# Use ensemble (average all loaded models)
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"description": "SQL injection in login form", "model": "ensemble"}'

# Auto mode (defaults to ensemble if models loaded)
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"description": "SQL injection in login form"}'
```

---

## **Theoretical Foundations**

### **CNN for Text (Kim 2014)**
- Paper: "Convolutional Neural Networks for Sentence Classification"
- Key idea: Treat text as 1D signal, apply convolutions to detect patterns
- Used in: sentiment analysis, topic classification, spam detection

### **LSTM (Hochreiter & Schmidhuber 1997)**
- Paper: "Long Short-Term Memory"
- Key idea: Gated memory cells prevent vanishing gradients
- Used in: machine translation, speech recognition, time series

### **GRU (Cho et al. 2014)**
- Paper: "Learning Phrase Representations using RNN Encoder-Decoder"
- Key idea: Simplified LSTM with fewer gates
- Used in: same as LSTM, but faster

### **BERT (Devlin et al. 2019)**
- Paper: "BERT: Pre-training of Deep Bidirectional Transformers"
- Key idea: Pretrain on massive corpus, fine-tune on task
- Used in: question answering, NER, text classification

### **RCNN (Lai et al. 2015)**
- Paper: "Recurrent Convolutional Neural Networks for Text Classification"
- Key idea: RNN for context + CNN for patterns
- Used in: document classification, sentiment analysis

### **TextGCN (Yao et al. 2019)**
- Paper: "Graph Convolutional Networks for Text Classification"
- Key idea: Build corpus graph, apply GCN
- Used in: document classification, semi-supervised learning

---

## **Why Multi-Task Learning?**

Instead of training 3 separate models (one per task), we use **one shared encoder** with **3 task-specific heads**.

**Benefits:**
1. **Efficiency:** Train once, predict 3 things
2. **Shared representations:** Tasks help each other learn
3. **Regularization:** Multi-task acts as implicit regularization
4. **Fewer parameters:** One encoder vs three separate models

**Example:** Learning "SQL injection" helps both:
- Vulnerability type head (predicts "SQL Injection")
- CWE head (predicts "CWE-89")

---

## **Response JSON Structure**

All models return the same JSON format:

```json
{
  "input": "SQL injection vulnerability in login form",
  "timestamp": "2024-01-15T10:30:00Z",
  "summary": {
    "vulnerability_type": "SQL Injection",
    "severity": "HIGH",
    "cwe": "CWE-89",
    "confidence": 0.9234,
    "source": "hybrid",
    "model": "cnn",
    "ensemble_members": null,
    "mean_similarity": 0.7821
  },
  "model_prediction": {
    "vulnerability_type": {
      "label": "SQL Injection",
      "confidence": 0.9456,
      "all_scores": {
        "SQL Injection": 0.9456,
        "Buffer Overflow": 0.0234,
        "Cross-Site Scripting": 0.0156,
        ...
      }
    },
    "severity": {
      "label": "HIGH",
      "confidence": 0.8912,
      "all_scores": {
        "LOW": 0.0123,
        "MEDIUM": 0.0456,
        "HIGH": 0.8912,
        "CRITICAL": 0.0509
      }
    },
    "cwe": {
      "label": "CWE-89",
      "confidence": 0.9334,
      "all_scores": {
        "CWE-89": 0.9334,
        "CWE-79": 0.0234,
        ...
      }
    }
  },
  "retrieval_scores": {
    "vulnerability_type": {"SQL Injection": 0.8234, ...},
    "severity": {"HIGH": 0.7456, ...},
    "cwe": {"CWE-89": 0.8123, ...}
  },
  "similar_cves": [
    {
      "cve_id": "CVE-2023-12345",
      "similarity": 0.8923,
      "description": "SQL injection in authentication module...",
      "cvss_score": 8.5,
      "cvss_severity": "HIGH",
      "primary_cwe": "CWE-89",
      "vuln_type": "SQL Injection",
      "attack_vector": "NETWORK",
      "published": "2023-06-15"
    },
    ...
  ],
  "model_loaded": true,
  "encoder_type": "cnn",
  "available_models": ["cnn", "lstm", "gru", "bert", "rcnn", "textgcn"]
}
```

**Key fields:**
- `summary`: High-level prediction (what to show users)
- `model_prediction`: Detailed scores from neural model
- `retrieval_scores`: TF-IDF similarity-based scores
- `similar_cves`: Top-K most similar CVEs from NVD corpus
- `available_models`: Which models are loaded and can be used

---

## **Next Steps**

1. **Train all models:**
   ```bash
   python main.py --mode train --model cnn --epochs 10
   python main.py --mode train --model gru --epochs 10
   python main.py --mode train --model rcnn --epochs 10
   python main.py --mode train --model textgcn --epochs 10
   ```

2. **Start API:**
   ```bash
   python main.py
   ```

3. **Test ensemble:**
   ```bash
   curl -X POST http://localhost:8000/analyze \
     -H "Content-Type: application/json" \
     -d '{"description": "Buffer overflow allows remote code execution", "model": "ensemble"}'
   ```

4. **Compare models:**
   - Check `/models` endpoint to see which are loaded
   - Try each model individually
   - Compare accuracy on test set
   - Use ensemble for best results

---

**End of Model Architecture Guide**
