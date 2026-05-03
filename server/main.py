from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from data.loader import CVELoader
from data.preprocessor import TextPreprocessor
from data.labels import LabelManager
from retrieval.tfidf import TFIDFRetrieval
from models.cnn import CNNEncoder
from models.lstm import LSTMEncoder
from models.gru import GRUEncoder
from models.rcnn import RCNNEncoder
from models.textgcn import TextGCNEncoder
from models.multitask import MultiTaskModel
from ensemble.ensemble import EnsemblePredictor

app = FastAPI(title="CVE Vulnerability Triage API")

# Global state
models = {}
preprocessor = None
label_manager = None
tfidf_retrieval = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class PredictRequest(BaseModel):
    description: str
    model: str = 'auto'  # auto, cnn, lstm, gru, rcnn, textgcn, bert, securebert, ensemble, tfidf

class PredictResponse(BaseModel):
    vulnerability_type: str
    severity: str
    cwe: str
    confidence: dict
    similar_cves: list = []

@app.on_event("startup")
async def load_models():
    """Load all available models on startup"""
    global models, preprocessor, label_manager, tfidf_retrieval
    
    print("Loading data and models...")
    
    # Load data
    loader = CVELoader('data/raw')
    df = loader.load_years(2023, 2026)
    
    # Initialize preprocessor and labels
    preprocessor = TextPreprocessor()
    preprocessor.build_vocab(df['description'].tolist())
    
    label_manager = LabelManager()
    df = label_manager.fit(df)
    df = label_manager.transform(df)
    
    # Build TF-IDF retrieval
    tfidf_retrieval = TFIDFRetrieval()
    tfidf_retrieval.fit(
        df['description'].tolist(),
        {
            'type': df['vuln_type'].tolist(),
            'severity': df['severity'].tolist(),
            'cwe': df['cwe'].tolist()
        }
    )
    
    # Load trained models from checkpoints
    checkpoint_dir = Path('checkpoints')
    if checkpoint_dir.exists():
        vocab_size = len(preprocessor.vocab)
        num_types = len(label_manager.type_encoder.classes_)
        num_severities = len(label_manager.severity_encoder.classes_)
        num_cwes = len(label_manager.cwe_encoder.classes_)
        
        # Try loading each model
        model_configs = {
            'cnn': lambda: CNNEncoder(vocab_size),
            'lstm': lambda: LSTMEncoder(vocab_size),
            'gru': lambda: GRUEncoder(vocab_size),
            'rcnn': lambda: RCNNEncoder(vocab_size),
            'textgcn': lambda: TextGCNEncoder(vocab_size)
        }
        
        for name, encoder_fn in model_configs.items():
            checkpoint_path = checkpoint_dir / f'{name}_best.pt'
            if checkpoint_path.exists():
                try:
                    encoder = encoder_fn()
                    model = MultiTaskModel(encoder, num_types, num_severities, num_cwes)
                    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
                    model.to(device)
                    model.eval()
                    models[name] = model
                    print(f"Loaded {name} model")
                except Exception as e:
                    print(f"Failed to load {name}: {e}")
    
    print(f"Ready. Loaded {len(models)} models: {list(models.keys())}")

@app.get("/")
async def root():
    return {
        "message": "CVE Vulnerability Triage API",
        "available_models": list(models.keys()) + ['tfidf', 'ensemble', 'auto'],
        "endpoints": ["/predict", "/explain"]
    }

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Predict vulnerability type, severity, and CWE from description
    """
    description = request.description
    model_choice = request.model
    
    # TF-IDF retrieval mode
    if model_choice == 'tfidf':
        result = tfidf_retrieval.predict(description, k=5)
        return PredictResponse(
            vulnerability_type=result['type'],
            severity=result['severity'],
            cwe=result['cwe'],
            confidence={'method': 'tfidf_voting'},
            similar_cves=result['similar_cves']
        )
    
    # Ensemble mode
    if model_choice == 'ensemble':
        if len(models) < 2:
            raise HTTPException(400, "Need at least 2 models for ensemble")
        
        ensemble = EnsemblePredictor(list(models.values()))
        x = torch.tensor([preprocessor.encode(description)]).to(device)
        preds = ensemble.predict(x)
        
        type_idx = preds['type'].item()
        severity_idx = preds['severity'].item()
        cwe_idx = preds['cwe'].item()
        
        return PredictResponse(
            vulnerability_type=label_manager.type_encoder.inverse_transform([type_idx])[0],
            severity=label_manager.severity_encoder.inverse_transform([severity_idx])[0],
            cwe=label_manager.cwe_encoder.inverse_transform([cwe_idx])[0],
            confidence={
                'type': float(preds['type_probs'][0, type_idx]),
                'severity': float(preds['severity_probs'][0, severity_idx]),
                'cwe': float(preds['cwe_probs'][0, cwe_idx])
            },
            similar_cves=tfidf_retrieval.retrieve(description, k=3)
        )
    
    # Auto mode - use first available model
    if model_choice == 'auto':
        if not models:
            model_choice = 'tfidf'
        else:
            model_choice = list(models.keys())[0]
    
    # Single model prediction
    if model_choice not in models:
        raise HTTPException(400, f"Model '{model_choice}' not available")
    
    model = models[model_choice]
    x = torch.tensor([preprocessor.encode(description)]).to(device)
    preds = model.predict(x)
    
    type_idx = preds['type'].item()
    severity_idx = preds['severity'].item()
    cwe_idx = preds['cwe'].item()
    
    return PredictResponse(
        vulnerability_type=label_manager.type_encoder.inverse_transform([type_idx])[0],
        severity=label_manager.severity_encoder.inverse_transform([severity_idx])[0],
        cwe=label_manager.cwe_encoder.inverse_transform([cwe_idx])[0],
        confidence={
            'type': float(preds['type_probs'][0, type_idx]),
            'severity': float(preds['severity_probs'][0, severity_idx]),
            'cwe': float(preds['cwe_probs'][0, cwe_idx])
        },
        similar_cves=tfidf_retrieval.retrieve(description, k=3)
    )

@app.post("/explain")
async def explain(request: PredictRequest):
    """
    Show similar CVEs for explainability
    """
    similar = tfidf_retrieval.retrieve(request.description, k=10)
    return {"similar_cves": similar}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
