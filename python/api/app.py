"""
FastAPI REST API for the Threat Intelligence vulnerability analyser.

Endpoints:
  POST /analyze          — Analyse a single vulnerability description
  POST /analyze/batch    — Analyse multiple descriptions
  GET  /stats            — Dataset aggregates for dashboards
  GET  /health           — Health / readiness check

Startup loads the local NVD JSON files, fits a TF-IDF retrieval index, and
computes dataset statistics. If the env var `MODEL_CHECKPOINT` points to a
trained checkpoint, a ML model is loaded on top of the retrieval engine and
both predictions are returned.
"""

import logging
import os
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from api.schemas import (
    BatchInput,
    HealthResponse,
    TaskPrediction,
    VulnerabilityInput,
)
from config import Config
from data.loader import NVDJSONLoader
from data.preprocessor import TextPreprocessor
from models.multitask import MultiTaskModel

logger = logging.getLogger(__name__)

# ---------- Global state ----------
_config: Config = None  # type: ignore
_device: torch.device = None  # type: ignore

# Data / retrieval
_nvd_df = None  # pandas DataFrame
_vectorizer: Optional[TfidfVectorizer] = None
_tfidf_matrix = None
_vuln_type_cache: List[str] = []
_severity_cache: List[str] = []
_cwe_cache: List[str] = []
_stats_cache: Dict = {}

# Optional ML models — a registry keyed by encoder type ("cnn" | "lstm" | "bert" | "gru" | "rcnn" | "textgcn" | "securebert").
# Multiple models can be loaded at once so the API can serve any of them per request
# or ensemble them together.
@dataclass
class ModelBundle:
    encoder_type: str
    model: MultiTaskModel


_models: Dict[str, ModelBundle] = {}
_preprocessor: Optional[TextPreprocessor] = None  # shared by cnn/lstm/gru/rcnn/textgcn
_bert_tokenizer = None  # shared across any bert bundles
_securebert_tokenizer = None  # shared across any securebert bundles

# A shared preprocessor used purely for its utility methods (clean, classify).
_utils: Optional[TextPreprocessor] = None

_VALID_MODEL_CHOICES = {"cnn", "lstm", "bert", "gru", "rcnn", "textgcn", "securebert", "ensemble", "auto", "retrieval"}


# ------------------------------------------------------------------ #
#  Startup / lifespan
# ------------------------------------------------------------------ #


def _compute_stats(df) -> Dict:
    """Compute dataset aggregates for the dashboard."""
    # Severity distribution (prefer provided CVSS severity, fall back to binned score)
    sev_series = df["cvss_severity"].where(
        df["cvss_severity"].notna() & (df["cvss_severity"] != ""),
        df["cvss_score"].apply(TextPreprocessor.classify_severity),
    )
    severity_dist = sev_series.str.upper().value_counts().to_dict()

    # Vulnerability-type distribution (rule-based, derived from description)
    vuln_type_dist = Counter(_vuln_type_cache)

    # CWE top-15
    cwe_counts = (
        df["primary_cwe"].value_counts().head(15).to_dict()
    )
    top_cwes = [{"id": k, "count": int(v)} for k, v in cwe_counts.items()]

    # Attack vector distribution
    if "attack_vector" in df.columns:
        av_dist = df["attack_vector"].dropna().value_counts().to_dict()
    else:
        av_dist = {}

    # CVSS score histogram (bins of 1.0)
    score_hist = []
    scores = df["cvss_score"].dropna().astype(float)
    if len(scores):
        bins = np.arange(0, 11, 1)
        counts, _ = np.histogram(scores, bins=bins)
        for i, c in enumerate(counts):
            score_hist.append({"bin": f"{bins[i]:.0f}-{bins[i+1]:.0f}", "count": int(c)})

    # Yearly counts (parsed from `published`)
    yearly_counts: Dict[str, int] = {}
    if "published" in df.columns:
        years = df["published"].fillna("").astype(str).str[:4]
        yearly_counts = {
            y: int(c) for y, c in years.value_counts().sort_index().items() if y.isdigit()
        }

    # Recent CVEs (latest 10 by published)
    recent = []
    if "published" in df.columns:
        order = df["published"].fillna("").astype(str).argsort()[::-1][:10]
        for idx in order:
            row = df.iloc[idx]
            vuln_type = _vuln_type_cache[idx] if idx < len(_vuln_type_cache) else ""
            recent.append(
                {
                    "cve_id": row.get("cve_id", "") or "",
                    "published": row.get("published", "") or "",
                    "cvss_score": _nan_to_none(row.get("cvss_score")),
                    "cvss_severity": row.get("cvss_severity", "") or "",
                    "primary_cwe": row.get("primary_cwe", "") or "",
                    "vuln_type": vuln_type,
                    "description": (row.get("description", "") or "")[:280],
                }
            )

    return {
        "total_cves": int(len(df)),
        "severity_distribution": {k: int(v) for k, v in severity_dist.items()},
        "vuln_type_distribution": {k: int(v) for k, v in vuln_type_dist.items()},
        "top_cwes": top_cwes,
        "attack_vector_distribution": {k: int(v) for k, v in av_dist.items()},
        "cvss_score_histogram": score_hist,
        "yearly_counts": yearly_counts,
        "recent_cves": recent,
    }


def _nan_to_none(v):
    try:
        if v is None:
            return None
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return float(v)
    except Exception:
        return None


def _sanitize(obj):
    """Recursively replace NaN/Inf floats with None so json.dumps is happy."""
    if obj is None:
        return None
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(x) for x in obj]
    return obj


def _load_data_and_index() -> None:
    """Load NVD data, fit TF-IDF, precompute label caches and stats."""
    global _nvd_df, _vectorizer, _tfidf_matrix
    global _vuln_type_cache, _severity_cache, _cwe_cache, _stats_cache, _utils

    cfg = _config or Config()
    
    # Try to use dynamic preprocessor first, fall back to legacy
    try:
        from data.unified_preprocessor import UnifiedDynamicPreprocessor
        _utils = UnifiedDynamicPreprocessor(cfg)
        logger.info("Using UnifiedDynamicPreprocessor (data-driven labels)")
    except Exception as e:
        logger.warning(f"Could not load UnifiedDynamicPreprocessor: {e}")
        logger.warning("Falling back to legacy TextPreprocessor")
        _utils = TextPreprocessor(cfg)

    loader = NVDJSONLoader(cfg)
    logger.info("Loading NVD JSON files for retrieval index ...")
    _nvd_df = loader.load()
    logger.info(f"Loaded {len(_nvd_df)} CVE records.")

    # Precompute labels using the preprocessor
    # For dynamic preprocessor, this uses learned mappings
    # For legacy preprocessor, this uses hardcoded rules (deprecated)
    _vuln_type_cache = []
    _severity_cache = []
    
    for idx, row in _nvd_df.iterrows():
        desc = row.get("description", "")
        
        # Vulnerability type
        if hasattr(_utils, 'get_vuln_type_label'):
            # Dynamic: derive from CWE
            cwe = row.get("primary_cwe", "")
            vt = _utils.get_vuln_type_label(cwe)
        else:
            # Legacy: keyword matching (deprecated)
            vt = _utils.classify_vuln_type(desc or "")
        _vuln_type_cache.append(vt)
        
        # Severity
        sev = row.get("cvss_severity", "")
        if isinstance(sev, str) and sev:
            _severity_cache.append(sev.upper())
        else:
            score = row.get("cvss_score")
            _severity_cache.append(TextPreprocessor.classify_severity(score))
    
    _cwe_cache = _nvd_df["primary_cwe"].fillna("NVD-CWE-Other").tolist()

    # Fit TF-IDF over cleaned descriptions
    logger.info("Fitting TF-IDF retrieval index ...")
    cleaned = [_utils.clean_text(d or "") for d in _nvd_df["description"].tolist()]
    _vectorizer = TfidfVectorizer(
        max_features=40000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    _tfidf_matrix = _vectorizer.fit_transform(cleaned)
    logger.info(f"TF-IDF matrix shape: {_tfidf_matrix.shape}")

    _stats_cache = _sanitize(_compute_stats(_nvd_df))
    logger.info("Dataset stats cached.")


def _discover_and_load_models() -> None:
    """Auto-discover trained checkpoints and populate the model registry.

    Looks for ``best_{cnn,lstm,bert,gru,rcnn,textgcn,securebert}.pt`` inside ``_config.training.checkpoint_dir``.
    Tries to load all available models. At least one model must be present.
    """
    ckpt_dir = _config.training.checkpoint_dir
    available = ["cnn", "lstm", "bert", "gru", "rcnn", "textgcn", "securebert"]
    
    loaded_count = 0
    for name in available:
        # Try final checkpoint first, then best checkpoint
        final_path = os.path.join(ckpt_dir, f"final_{name}.pt")
        best_path = os.path.join(ckpt_dir, f"best_{name}.pt")
        
        if os.path.exists(final_path):
            try:
                load_model(final_path, _config, _device)
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Failed to load {final_path}: {e}")
        elif os.path.exists(best_path):
            try:
                load_model(best_path, _config, _device)
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Failed to load {best_path}: {e}")
    
    if loaded_count == 0:
        logger.warning(
            "No trained models found. API will run in retrieval-only mode. "
            "Train at least one model (cnn, lstm, bert, gru, rcnn, textgcn, securebert) to enable ML predictions."
        )
    else:
        logger.info(f"Loaded {loaded_count} model(s): {sorted(_models.keys())}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _config, _device
    if _config is None:
        _config = Config()
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _load_data_and_index()
    _discover_and_load_models()
    yield


app = FastAPI(
    title="Threat Intelligence API",
    description="Deep learning + retrieval vulnerability analyser over real NVD CVE data",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ #
#  Model loading (optional)
# ------------------------------------------------------------------ #


def load_model(
    checkpoint_path: str,
    config: Config,
    device: torch.device,
) -> str:
    """Load a trained model from checkpoint and register it by encoder type.

    Returns the encoder_type of the loaded model.
    """
    global _preprocessor, _config, _device, _bert_tokenizer, _securebert_tokenizer

    _config = config
    _device = device

    checkpoint = torch.load(checkpoint_path, map_location=_device, weights_only=False)
    encoder_type = checkpoint["encoder_type"]

    if encoder_type in ("cnn", "lstm", "gru", "rcnn", "textgcn"):
        if _preprocessor is None:
            _preprocessor = TextPreprocessor(_config)
            _preprocessor.load()
        vocab_size = _preprocessor.vocab_size
    else:
        vocab_size = _config.data.max_vocab_size

    if encoder_type == "bert":
        if _bert_tokenizer is None:
            from transformers import BertTokenizer
            _bert_tokenizer = BertTokenizer.from_pretrained(_config.bert.model_name)
    elif encoder_type == "securebert":
        if _securebert_tokenizer is None:
            from models.securebert_model import get_securebert_tokenizer
            _securebert_tokenizer = get_securebert_tokenizer(_config.securebert.model_name)

    model = MultiTaskModel(_config, encoder_type, vocab_size)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(_device)
    model.eval()

    _models[encoder_type] = ModelBundle(encoder_type=encoder_type, model=model)
    logger.info(f"Model loaded: {encoder_type} from {checkpoint_path}")
    return encoder_type


# ------------------------------------------------------------------ #
#  Inference helpers
# ------------------------------------------------------------------ #


_TASK_MAP = {
    "vuln_type": "vulnerability_type",
    "severity": "severity",
    "cwe": "cwe_category",
}


@torch.no_grad()
def _raw_probs(description: str, bundle: ModelBundle) -> Dict[str, np.ndarray]:
    """Run one bundle and return raw softmax probability vectors per task."""
    if bundle.encoder_type == "bert":
        encoding = _bert_tokenizer(
            description,
            max_length=_config.data.bert_max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(_device)
        attention_mask = encoding["attention_mask"].to(_device)
        logits = bundle.model(input_ids, attention_mask)
    elif bundle.encoder_type == "securebert":
        encoding = _securebert_tokenizer(
            description,
            max_length=_config.data.bert_max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(_device)
        attention_mask = encoding["attention_mask"].to(_device)
        logits = bundle.model(input_ids, attention_mask)
    else:
        ids = _preprocessor.encode_text(description)
        input_ids = torch.tensor([ids], dtype=torch.long).to(_device)
        logits = bundle.model(input_ids)

    return {
        key: F.softmax(logits[key], dim=1)[0].detach().cpu().numpy()
        for key in _TASK_MAP
    }


def _probs_to_predictions(
    probs_by_task: Dict[str, np.ndarray],
) -> Dict[str, TaskPrediction]:
    """Convert per-task probability vectors into TaskPrediction objects."""
    task = _config.task
    class_lists = {
        "vuln_type": task.vulnerability_type_classes,
        "severity": task.severity_classes,
        "cwe": task.cwe_top_categories,
    }
    out: Dict[str, TaskPrediction] = {}
    for key, out_key in _TASK_MAP.items():
        probs = probs_by_task[key]
        class_names = class_lists[key]
        pred_idx = int(np.argmax(probs))
        scores = {name: round(float(probs[i]), 4) for i, name in enumerate(class_names)}
        out[out_key] = TaskPrediction(
            label=class_names[pred_idx],
            confidence=round(float(probs[pred_idx]), 4),
            all_scores=scores,
        )
    return out


def _predict_with_model(
    description: str, encoder_type: str
) -> Dict[str, TaskPrediction]:
    """Run ML inference on a single description using a specific loaded model."""
    bundle = _models[encoder_type]
    return _probs_to_predictions(_raw_probs(description, bundle))


def _predict_ensemble(description: str) -> Dict[str, TaskPrediction]:
    """Average softmax probabilities across all loaded bundles."""
    accum: Dict[str, np.ndarray] = {}
    for bundle in _models.values():
        probs = _raw_probs(description, bundle)
        for key, vec in probs.items():
            accum[key] = vec if key not in accum else accum[key] + vec

    n = float(len(_models))
    averaged = {k: v / n for k, v in accum.items()}
    return _probs_to_predictions(averaged)


def _retrieval_analyze(description: str, top_k: int = 5) -> Dict:
    """Similarity-weighted retrieval over the NVD corpus."""
    if _vectorizer is None or _tfidf_matrix is None:
        raise HTTPException(503, "Retrieval index not ready")

    cleaned = TextPreprocessor.clean_text(description)
    if not cleaned:
        raise HTTPException(400, "Empty description after cleaning")

    query_vec = _vectorizer.transform([cleaned])
    sims = cosine_similarity(query_vec, _tfidf_matrix).ravel()
    top_idx = np.argsort(-sims)[:top_k].tolist()

    similar: List[Dict] = []
    for i in top_idx:
        row = _nvd_df.iloc[i]
        similar.append(
            {
                "cve_id": row.get("cve_id", ""),
                "similarity": round(float(sims[i]), 4),
                "description": (row.get("description") or "")[:500],
                "cvss_score": _nan_to_none(row.get("cvss_score")),
                "cvss_severity": row.get("cvss_severity") or "",
                "primary_cwe": row.get("primary_cwe") or "",
                "vuln_type": _vuln_type_cache[i],
                "attack_vector": row.get("attack_vector") or "",
                "published": row.get("published") or "",
            }
        )

    # Similarity-weighted vote for each task
    total = float(sum(max(sims[i], 1e-6) for i in top_idx))

    def _vote(values: List[str]) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for i, v in zip(top_idx, values):
            w = max(float(sims[i]), 1e-6)
            scores[v] = scores.get(v, 0.0) + w
        return {k: round(s / total, 4) for k, s in scores.items()}

    vt_scores = _vote([_vuln_type_cache[i] for i in top_idx])
    sev_scores = _vote([_severity_cache[i] for i in top_idx])
    cwe_scores = _vote([_cwe_cache[i] for i in top_idx])

    def _top(d: Dict[str, float]) -> str:
        return max(d.items(), key=lambda kv: kv[1])[0] if d else ""

    top_vt = _top(vt_scores)
    top_sev = _top(sev_scores)
    top_cwe = _top(cwe_scores)

    return {
        "summary": {
            "vulnerability_type": top_vt,
            "severity": top_sev,
            "cwe": top_cwe,
            "confidence": round(
                (vt_scores.get(top_vt, 0) + sev_scores.get(top_sev, 0) + cwe_scores.get(top_cwe, 0)) / 3.0,
                4,
            ),
            "mean_similarity": round(float(np.mean([sims[i] for i in top_idx])), 4),
        },
        "scores": {
            "vulnerability_type": vt_scores,
            "severity": sev_scores,
            "cwe": cwe_scores,
        },
        "similar_cves": similar,
    }


def _resolve_model_choice(requested: Optional[str]) -> str:
    """Normalize a user-supplied model choice to a concrete mode.

    Returns one of: "cnn", "lstm", "bert", "gru", "rcnn", "textgcn", "securebert", "ensemble", "retrieval".
    "auto" / None defaults to ensemble if models are loaded, else retrieval.
    """
    choice = (requested or "auto").strip().lower()
    valid = {"cnn", "lstm", "bert", "gru", "rcnn", "textgcn", "securebert", "ensemble", "auto", "retrieval"}
    if choice not in valid:
        raise HTTPException(
            400,
            f"Invalid model '{requested}'. Must be one of {sorted(valid)}.",
        )

    if choice == "auto":
        # Auto: use ensemble if models loaded, else retrieval
        return "ensemble" if _models else "retrieval"
    if choice == "ensemble":
        if not _models:
            raise HTTPException(
                503,
                "Ensemble requested but no models are loaded. Train at least one model first.",
            )
        return "ensemble"
    if choice == "retrieval":
        return "retrieval"
    # concrete encoder type
    if choice not in _models:
        raise HTTPException(
            503,
            f"Model '{choice}' is not loaded. Available: {sorted(_models.keys())}.",
        )
    return choice


def _analyze_full(
    description: str,
    top_k: int = 5,
    model_choice: Optional[str] = None,
) -> Dict:
    retrieval = _retrieval_analyze(description, top_k=top_k)
    mode = _resolve_model_choice(model_choice)

    # If retrieval-only mode (no models loaded)
    if mode == "retrieval":
        return {
            "input": description,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "summary": retrieval["summary"] | {"source": "retrieval", "model": "retrieval"},
            "retrieval_scores": retrieval["scores"],
            "similar_cves": retrieval["similar_cves"],
            "model_loaded": False,
            "encoder_type": "retrieval",
            "available_models": [],
        }

    # ML prediction mode
    if mode == "ensemble":
        raw = _predict_ensemble(description)
        used_model = "ensemble"
    else:
        raw = _predict_with_model(description, mode)
        used_model = mode
    
    # Extract predictions in a clean format
    vuln_type_pred = raw["vulnerability_type"]
    severity_pred = raw["severity"]
    cwe_pred = raw["cwe_category"]

    source = "ensemble" if used_model == "ensemble" else "hybrid"
    summary = {
        "vulnerability_type": vuln_type_pred.label,
        "severity": severity_pred.label,
        "cwe": cwe_pred.label,
        "confidence": round(
            (vuln_type_pred.confidence + severity_pred.confidence + cwe_pred.confidence) / 3.0,
            4,
        ),
        "source": source,
        "model": used_model,
        "ensemble_members": sorted(_models.keys()) if used_model == "ensemble" else None,
        "mean_similarity": retrieval["summary"]["mean_similarity"],
    }

    return {
        "input": description,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "retrieval_scores": retrieval["scores"],
        "model_prediction": {
            "vulnerability_type": {
                "label": vuln_type_pred.label,
                "confidence": vuln_type_pred.confidence,
                "all_scores": vuln_type_pred.all_scores,
            },
            "severity": {
                "label": severity_pred.label,
                "confidence": severity_pred.confidence,
                "all_scores": severity_pred.all_scores,
            },
            "cwe": {
                "label": cwe_pred.label,
                "confidence": cwe_pred.confidence,
                "all_scores": cwe_pred.all_scores,
            },
        },
        "similar_cves": retrieval["similar_cves"],
        "model_loaded": True,
        "encoder_type": used_model,
        "available_models": sorted(_models.keys()),
    }


# ------------------------------------------------------------------ #
#  Endpoints
# ------------------------------------------------------------------ #


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if _nvd_df is not None else "not_ready",
        model_loaded=True,
        model_type=",".join(sorted(_models.keys())),
    )


@app.get("/stats")
def stats():
    if not _stats_cache:
        raise HTTPException(503, "Stats not ready")
    return {
        **_stats_cache,
        "model": {
            "loaded": True,
            "available": sorted(_models.keys()),
            "type": ",".join(sorted(_models.keys())),
        },
    }


@app.get("/models")
def list_models():
    """Report which neural models are loaded and available for /analyze."""
    available = sorted(_models.keys())
    options = list(available) + ["ensemble"]
    return {
        "available": available,
        "options": options,
        "default": "ensemble",
    }


@app.post("/analyze")
def analyze(payload: VulnerabilityInput):
    result = _analyze_full(payload.description, model_choice=payload.model)
    if payload.cve_id:
        result["cve_id"] = payload.cve_id
    return _sanitize(result)


@app.post("/analyze/batch")
def analyze_batch(payload: BatchInput):
    results = [
        _analyze_full(item.description, model_choice=item.model)
        for item in payload.descriptions
    ]
    return _sanitize({"results": results, "count": len(results)})
