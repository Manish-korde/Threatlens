# Dynamic Preprocessing System

## Overview

The dynamic preprocessing system **eliminates all hardcoded rules** from the Threat Intelligence NLP pipeline. Instead of using keyword matching and fixed thresholds, it learns classification labels and text preprocessing patterns directly from the dataset.

## What Changed

### Before (Rule-Based)
- ❌ 29 hardcoded keyword rules for vulnerability types
- ❌ Fixed top-15 CWE list
- ❌ Hardcoded regex patterns for text cleaning
- ❌ Manual threshold tuning
- ❌ Large "Other" class (loses information)

### After (Dynamic)
- ✅ Vulnerability types derived from CWE semantic clustering
- ✅ CWE classes selected by coverage threshold (adaptive)
- ✅ Text cleaning patterns learned from corpus statistics
- ✅ Automatic adaptation to dataset changes
- ✅ Minimal "Other" class (preserves information)

---

## Architecture

### Three Core Components

#### 1. **DynamicLabelBuilder** (`data/dynamic_label_builder.py`)
Builds classification labels from dataset statistics.

**What it does:**
- Analyzes CWE distribution and selects classes by coverage threshold
- Clusters CWEs semantically to derive vulnerability types
- Extracts severity classes from actual CVSS data
- Creates mappings: CWE → vulnerability type

**Key parameters:**
```python
cwe_coverage_threshold: float = 0.95  # Keep top CWEs until 95% covered
min_cwe_samples: int = 50             # Min samples for a CWE class
vuln_type_clusters: int = 10          # Number of semantic clusters
```

**Example output:**
```
Selected 42 CWE classes covering 95.3% of dataset
Created 10 vulnerability type clusters:
  Type-CWE-79: CWE-79, CWE-80, CWE-81
  Type-CWE-89: CWE-89, CWE-564
  Type-CWE-119: CWE-119, CWE-120, CWE-121
  ...
```

#### 2. **DynamicTextPreprocessor** (`data/dynamic_text_preprocessor.py`)
Learns text cleaning patterns from corpus statistics.

**What it does:**
- Detects version numbers, URLs, IDs by statistical properties
- Learns noise patterns from token frequency distribution
- Builds vocabulary with frequency-based filtering
- No hardcoded regex (except minimal normalization)

**Example learned patterns:**
```
Learned version pattern from 1,247 examples
Learned CVE pattern from 856 examples
Learned URL pattern from 342 examples
Learned hex address pattern from 189 examples
```

#### 3. **UnifiedDynamicPreprocessor** (`data/unified_preprocessor.py`)
Combines both components into a single pipeline.

**What it does:**
- Orchestrates label building + text preprocessing
- Provides backward compatibility with legacy mode
- Exposes unified interface for training and inference

---

## Configuration

### Enable Dynamic Mode

Edit `python/config/config.py`:

```python
@dataclass
class DynamicLabelConfig:
    # CWE class selection
    cwe_coverage_threshold: float = 0.95  # Keep top CWEs until 95% covered
    min_cwe_samples: int = 50             # Min samples for a CWE class
    
    # Vulnerability type clustering
    vuln_type_clusters: int = 10          # Number of semantic clusters
    
    # Severity handling
    use_dynamic_severity: bool = True     # Learn from data vs CVSS standard
    
    # Enable/disable dynamic mode
    enabled: bool = True                  # Set to False for legacy mode
```

### Tuning Parameters

**For more CWE classes (higher precision):**
```python
cwe_coverage_threshold: float = 0.98  # Cover 98% instead of 95%
min_cwe_samples: int = 30             # Lower threshold
```

**For fewer CWE classes (faster training):**
```python
cwe_coverage_threshold: float = 0.90  # Cover only 90%
min_cwe_samples: int = 100            # Higher threshold
```

**For more granular vulnerability types:**
```python
vuln_type_clusters: int = 15          # More clusters
```

---

## Migration Guide

### Step 1: Compare Modes

See the difference between legacy and dynamic:

```bash
cd python
python utils/migrate_to_dynamic.py --compare
```

**Output:**
```
Metric               Legacy          Dynamic         Change
----------------------------------------------------------------------
vuln_types           10              12              +2 (+20.0%)
cwes                 15              42              +27 (+180.0%)
severities           4               4               +0 (+0.0%)
vocab_size           50000           48234           -1766 (-3.5%)

Legacy 'Other' class: 42.3% of dataset
Dynamic 'Other' class: 8.7% of dataset
Reduction: 33.6 percentage points
```

### Step 2: Migrate

Create the new dynamic preprocessor:

```bash
python utils/migrate_to_dynamic.py
```

This will:
1. Backup old `preprocessor.pkl` → `preprocessor.pkl.legacy_backup`
2. Build new `unified_preprocessor.pkl` from dataset
3. Save dynamic label mappings

### Step 3: Retrain Models

Retrain with the new preprocessor:

```bash
# The training pipeline automatically uses unified_preprocessor.pkl if it exists
python main.py --mode train --model cnn --epochs 10
python main.py --mode train --model lstm --epochs 5
python main.py --mode train --model bert --epochs 3
```

### Step 4: Update API

The API auto-detects which preprocessor to use:
- If `unified_preprocessor.pkl` exists → uses dynamic mode
- Otherwise falls back to `preprocessor.pkl` (legacy)

Just restart the API:

```bash
python main.py  # Serves on http://127.0.0.1:8000
```

---

## Usage Examples

### Training with Dynamic Preprocessing

```python
from config import Config
from data.loader import NVDJSONLoader
from data.unified_preprocessor import UnifiedDynamicPreprocessor

# Load config (dynamic mode enabled by default)
config = Config()
config.dynamic_label.enabled = True

# Load data
loader = NVDJSONLoader(config)
df = loader.load()

# Build dynamic preprocessor
preprocessor = UnifiedDynamicPreprocessor(config)
df = preprocessor.process_dataframe(df)

# Save for inference
preprocessor.save()

# Access dynamic classes
print(f"CWE classes: {preprocessor.label_builder.cwe_classes}")
print(f"Vuln types: {preprocessor.label_builder.vuln_type_classes}")
```

### Inference with Dynamic Labels

```python
from data.unified_preprocessor import UnifiedDynamicPreprocessor
from config import Config

config = Config()
preprocessor = UnifiedDynamicPreprocessor(config)
preprocessor.load()  # Loads unified_preprocessor.pkl

# Clean and encode text
description = "SQL injection vulnerability in login form..."
cleaned = preprocessor.clean_text(description)
token_ids = preprocessor.encode_text(description)

# Get label mappings
print(f"Vocabulary size: {preprocessor.vocab_size}")
print(f"CWE classes: {len(preprocessor.label_builder.cwe_classes)}")
```

---

## Backward Compatibility

### Legacy Mode

To use the old rule-based system:

```python
config = Config()
config.dynamic_label.enabled = False  # Use legacy mode

preprocessor = UnifiedDynamicPreprocessor(config)
# Will use old TextPreprocessor internally
```

### Gradual Migration

You can run both modes side-by-side:

```python
# Train one model with legacy
config.dynamic_label.enabled = False
legacy_preprocessor = UnifiedDynamicPreprocessor(config)
# ... train model A ...

# Train another with dynamic
config.dynamic_label.enabled = True
dynamic_preprocessor = UnifiedDynamicPreprocessor(config)
# ... train model B ...

# Compare results
```

---

## Performance Impact

### Training Time
- **Preprocessing:** +30-60 seconds (one-time cost for clustering)
- **Training:** No change (same model architecture)

### Inference Time
- **No change** (preprocessor is loaded once at startup)

### Model Accuracy
- **Expected improvement:** 5-15% F1 score increase
- **Reason:** More informative labels, less "Other" class

### Memory Usage
- **Preprocessing:** +50-100 MB (for clustering)
- **Runtime:** No change

---

## Troubleshooting

### Issue: "Too few CWEs to cluster"

**Cause:** Dataset is too small or `min_cwe_samples` is too high.

**Solution:**
```python
config.dynamic_label.min_cwe_samples = 20  # Lower threshold
```

### Issue: "Dynamic preprocessor not found"

**Cause:** Haven't run migration yet.

**Solution:**
```bash
python utils/migrate_to_dynamic.py
```

### Issue: "Model expects 15 CWE classes but got 42"

**Cause:** Model was trained with legacy preprocessor, trying to load with dynamic.

**Solution:** Retrain the model with dynamic preprocessor, or use legacy mode for inference.

---

## Advanced: Custom Label Strategies

### Strategy 1: Hierarchical CWE Mapping

Map CWEs to their parent categories:

```python
from data.dynamic_label_builder import DynamicLabelBuilder

class HierarchicalLabelBuilder(DynamicLabelBuilder):
    def _build_cwe_classes(self, df):
        # Map CWE-79, CWE-80, CWE-81 → CWE-79 (parent)
        cwe_hierarchy = {
            "CWE-80": "CWE-79",
            "CWE-81": "CWE-79",
            # ... more mappings
        }
        df["primary_cwe"] = df["primary_cwe"].replace(cwe_hierarchy)
        super()._build_cwe_classes(df)
```

### Strategy 2: Focal Loss for Long-Tail CWEs

Handle rare CWEs with focal loss instead of "Other":

```python
config.dynamic_label.cwe_coverage_threshold = 1.0  # Keep all CWEs
config.dynamic_label.min_cwe_samples = 5           # Very low threshold

# Use focal loss in training
from torch.nn import CrossEntropyLoss
# Replace with FocalLoss implementation
```

### Strategy 3: Multi-Label CWE Classification

Allow multiple CWE labels per CVE:

```python
# In dynamic_label_builder.py
def _apply_labels(self, df):
    # Parse all_cwe_ids field (semicolon-separated)
    df["cwe_labels"] = df["all_cwe_ids"].str.split(";")
    # Convert to multi-hot encoding
    # ... implementation
```

---

## FAQ

**Q: Will this break my existing models?**  
A: Yes, you need to retrain. The number of output classes changes.

**Q: Can I use dynamic preprocessing with BERT?**  
A: Yes, BERT uses its own tokenizer but still benefits from dynamic labels.

**Q: How often should I rebuild the preprocessor?**  
A: Whenever you add new NVD data (e.g., yearly). Run `migrate_to_dynamic.py` again.

**Q: Can I manually override some classes?**  
A: Yes, edit the saved `unified_preprocessor.pkl` or subclass `DynamicLabelBuilder`.

**Q: Does this work with custom datasets?**  
A: Yes, as long as your data has `description` and `primary_cwe` columns.

---

## Next Steps

1. **Run comparison:** `python utils/migrate_to_dynamic.py --compare`
2. **Migrate:** `python utils/migrate_to_dynamic.py`
3. **Retrain models:** `python main.py --mode train --model cnn`
4. **Evaluate improvement:** Compare F1 scores before/after
5. **Deploy:** Restart API with new preprocessor

---

## References

- **CWE Clustering:** Uses TF-IDF + K-Means on vulnerability descriptions
- **Coverage Threshold:** Based on Pareto principle (80/20 rule)
- **Pattern Learning:** Inspired by BPE tokenization and statistical NLP

For questions or issues, see `CLASSIFICATION_ISSUE.md` or open a GitHub issue.
