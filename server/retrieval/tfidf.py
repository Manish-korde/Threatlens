from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pickle
from pathlib import Path
from config import Config

class TFIDFRetrieval:
    """
    TF-IDF based retrieval system
    Find similar CVEs and use majority voting for prediction
    """
    
    def __init__(self, max_features=None, ngram_range=None):
        max_features = max_features or Config.TFIDF_MAX_FEATURES
        ngram_range = ngram_range or Config.TFIDF_NGRAM_RANGE
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            lowercase=True,
            stop_words='english',
            ngram_range=ngram_range
        )
        self.corpus = None
        self.labels = None
        self.vectors = None
    
    def fit(self, texts, labels):
        """
        Build TF-IDF index
        
        texts: list of CVE descriptions
        labels: dict with 'type', 'severity', 'cwe' arrays
        """
        self.corpus = texts
        self.labels = labels
        
        # Fit and transform corpus
        self.vectors = self.vectorizer.fit_transform(texts)
        
        print(f"TF-IDF index built: {len(texts)} documents, {self.vectors.shape[1]} features")
    
    def retrieve(self, query, k=None):
        """
        Find top-K most similar CVEs
        
        query: text description
        k: number of results to return
        """
        k = k or Config.TFIDF_TOP_K
        if self.vectors is None:
            raise ValueError("Must call fit() first")
        
        # Transform query
        query_vec = self.vectorizer.transform([query])
        
        # Compute similarities
        similarities = cosine_similarity(query_vec, self.vectors).flatten()
        
        # Get top-K indices
        top_k_idx = np.argsort(similarities)[-k:][::-1]
        
        results = []
        for idx in top_k_idx:
            results.append({
                'index': int(idx),
                'similarity': float(similarities[idx]),
                'text': self.corpus[idx][:200] + '...',  # truncate for display
                'type': self.labels['type'][idx],
                'severity': self.labels['severity'][idx],
                'cwe': self.labels['cwe'][idx]
            })
        
        return results
    
    def predict(self, query, k=None):
        """
        Predict labels using majority voting from top-K similar CVEs
        """
        k = k or Config.TFIDF_TOP_K
        results = self.retrieve(query, k)
        
        # Majority vote for each task
        types = [r['type'] for r in results]
        severities = [r['severity'] for r in results]
        cwes = [r['cwe'] for r in results]
        
        # Most common label
        type_pred = max(set(types), key=types.count)
        severity_pred = max(set(severities), key=severities.count)
        cwe_pred = max(set(cwes), key=cwes.count)
        
        return {
            'type': type_pred,
            'severity': severity_pred,
            'cwe': cwe_pred,
            'similar_cves': results
        }
    
    def save(self, path):
        """Save retrieval system"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(path):
        """Load retrieval system"""
        with open(path, 'rb') as f:
            return pickle.load(f)
