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

# Optional ML model
_model: Optional[MultiTaskModel] = None
_preprocessor: Optional[TextPreprocessor] = None
_tokenizer = None
_encoder_type: str = ""

# A shared preprocessor used purely for its utility methods (clean, classify).
_utils: Optional[TextPreprocessor] = None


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
    _utils = TextPreprocessor(cfg)

    loader = NVDJSONLoader(cfg)
    logger.info("Loading NVD JSON files for retrieval index ...")
    _nvd_df = loader.load()
    logger.info(f"Loaded {len(_nvd_df)} CVE records.")

    # Precompute rule-based vuln type + severity labels for every row
    _vuln_type_cache = [
        _utils.classify_vuln_type(d or "") for d in _nvd_df["description"].tolist()
    ]
    _severity_cache = [
        (s.upper() if isinstance(s, str) and s else TextPreprocessor.classify_severity(sc))
        for s, sc in zip(
            _nvd_df.get("cvss_severity", [""] * len(_nvd_df)).tolist(),
            _nvd_df.get("cvss_score", [None] * len(_nvd_df)).tolist(),
        )
    ]
    _cwe_cache = _nvd_df["primary_cwe"].fillna("NVD-CWE-Other").tolist()

    # Fit TF-IDF over cleaned descriptions
    logger.info("Fitting TF-IDF retrieval index ...")
    cleaned = [TextPreprocessor.clean_text(d or "") for d in _nvd_df["description"].tolist()]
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


def _maybe_load_model_from_env() -> None:
    """Optional: load a trained checkpoint if MODEL_CHECKPOINT is set."""
    ckpt = os.environ.get("MODEL_CHECKPOINT", "").strip()
    if not ckpt or not os.path.exists(ckpt):
        logger.info("No trained checkpoint found — running in retrieval-only mode.")
        return
    try:
        load_model(ckpt, _config, _device)
    except Exception as e:
        logger.warning(f"Failed to load model checkpoint '{ckpt}': {e}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _config, _device
    if _config is None:
        _config = Config()
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _load_data_and_index()
    _maybe_load_model_from_env()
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
):
    """Load a trained model from checkpoint for serving."""
    global _model, _preprocessor, _config, _device, _tokenizer, _encoder_type

    _config = config or _config
    _device = device or _device

    # weights_only=False: the checkpoint embeds the Config dataclass, which
    # PyTorch 2.6's safe loader refuses by default. The file is produced
    # locally by our own trainer, so full unpickling is safe.
    checkpoint = torch.load(checkpoint_path, map_location=_device, weights_only=False)
    _encoder_type = checkpoint.get("encoder_type", "lstm")

    _preprocessor = TextPreprocessor(_config)
    _preprocessor.load()

    vocab_size = _preprocessor.vocab_size or _config.data.max_vocab_size

    if _encoder_type == "bert":
        from transformers import BertTokenizer
        _tokenizer = BertTokenizer.from_pretrained(_config.bert.model_name)

    _model = MultiTaskModel(_config, _encoder_type, vocab_size)
    _model.load_state_dict(checkpoint["model_state_dict"])
    _model.to(_device)
    _model.eval()
    logger.info(f"Model loaded: {_encoder_type} from {checkpoint_path}")


# ------------------------------------------------------------------ #
#  Inference helpers
# ------------------------------------------------------------------ #


@torch.no_grad()
def _predict_with_model(description: str) -> Dict[str, TaskPrediction]:
    """Run ML inference on a single description."""
    task = _config.task

    if _encoder_type == "bert":
        encoding = _tokenizer(
            description,
            max_length=_config.data.bert_max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(_device)
        attention_mask = encoding["attention_mask"].to(_device)
        logits = _model(input_ids, attention_mask)
    else:
        ids = _preprocessor.encode_text(description)
        input_ids = torch.tensor([ids], dtype=torch.long).to(_device)
        logits = _model(input_ids)

    task_map = {
        "vuln_type": ("vulnerability_type", task.vulnerability_type_classes),
        "severity": ("severity", task.severity_classes),
        "cwe": ("cwe_category", task.cwe_top_categories),
    }
    out = {}
    for key, (out_key, class_names) in task_map.items():
        probs = F.softmax(logits[key], dim=1)[0]
        pred_idx = probs.argmax().item()
        scores = {name: round(float(probs[i]), 4) for i, name in enumerate(class_names)}
        out[out_key] = TaskPrediction(
            label=class_names[pred_idx],
            confidence=round(float(probs[pred_idx]), 4),
            all_scores=scores,
        )
    return out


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


def _analyze_full(description: str, top_k: int = 5) -> Dict:
    retrieval = _retrieval_analyze(description, top_k=top_k)

    model_pred = None
    if _model is not None:
        try:
            raw = _predict_with_model(description)
            model_pred = {
                "vulnerability_type": raw["vulnerability_type"].model_dump(),
                "severity": raw["severity"].model_dump(),
                "cwe": raw["cwe_category"].model_dump(),
            }
        except Exception as e:
            logger.warning(f"Model inference failed, falling back to retrieval: {e}")

    source = "hybrid" if model_pred else "retrieval"
    summary = retrieval["summary"].copy()
    if model_pred:
        # Prefer model output for the headline summary when available
        summary["vulnerability_type"] = model_pred["vulnerability_type"]["label"]
        summary["severity"] = model_pred["severity"]["label"]
        summary["cwe"] = model_pred["cwe"]["label"]
        summary["confidence"] = round(
            (
                model_pred["vulnerability_type"]["confidence"]
                + model_pred["severity"]["confidence"]
                + model_pred["cwe"]["confidence"]
            )
            / 3.0,
            4,
        )
    summary["source"] = source

    return {
        "input": description,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "retrieval_scores": retrieval["scores"],
        "model_prediction": model_pred,
        "similar_cves": retrieval["similar_cves"],
        "model_loaded": _model is not None,
        "encoder_type": _encoder_type or None,
    }


# ------------------------------------------------------------------ #
#  Endpoints
# ------------------------------------------------------------------ #


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if _nvd_df is not None else "not_ready",
        model_loaded=_model is not None,
        model_type=_encoder_type,
    )


@app.get("/stats")
def stats():
    if not _stats_cache:
        raise HTTPException(503, "Stats not ready")
    return {
        **_stats_cache,
        "model": {
            "loaded": _model is not None,
            "type": _encoder_type or "retrieval",
        },
    }


@app.post("/analyze")
def analyze(payload: VulnerabilityInput):
    result = _analyze_full(payload.description)
    if payload.cve_id:
        result["cve_id"] = payload.cve_id
    return _sanitize(result)


@app.post("/analyze/batch")
def analyze_batch(payload: BatchInput):
    results = [_analyze_full(item.description) for item in payload.descriptions]
    return _sanitize({"results": results, "count": len(results)})
