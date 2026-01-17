"""
ML Pipeline for SPDX License Classification.

This module provides a scikit-learn compatible pipeline for license text
classification using TF-IDF vectorization and Logistic Regression.
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from src.config import (
    TFIDF_DEFAULTS,
    LOGREG_DEFAULTS,
    RANDOM_SEED,
    MODEL_DIR,
    ML_PIPELINE_FILE,
    MODEL_CLASSES_FILE,
    MODEL_CONFIG_FILE,
)

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """
    Result of a single prediction.
    
    Attributes:
        spdx_id: Predicted SPDX license identifier
        confidence: Prediction confidence (probability)
        probabilities: Full probability distribution over all classes
        top_k: List of (spdx_id, probability) tuples for top-k predictions
    """
    spdx_id: str
    confidence: float
    probabilities: Optional[Dict[str, float]] = None
    top_k: Optional[List[Tuple[str, float]]] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        result = {
            'spdx_id': self.spdx_id,
            'confidence': self.confidence,
        }
        if self.probabilities is not None:
            result['probabilities'] = self.probabilities
        if self.top_k is not None:
            result['top_k'] = self.top_k
        return result


def create_vectorizer(**kwargs) -> TfidfVectorizer:
    """
    Create TF-IDF vectorizer with default parameters.
    
    Args:
        **kwargs: Override default TF-IDF parameters
        
    Returns:
        Configured TfidfVectorizer instance
    """
    params = {**TFIDF_DEFAULTS, **kwargs}
    logger.debug(f"Creating TfidfVectorizer with params: {params}")
    return TfidfVectorizer(**params)


def create_classifier(**kwargs) -> LogisticRegression:
    """
    Create Logistic Regression classifier with default parameters.
    
    Args:
        **kwargs: Override default classifier parameters
        
    Returns:
        Configured LogisticRegression instance
    """
    params = {**LOGREG_DEFAULTS, **kwargs}
    logger.debug(f"Creating LogisticRegression with params: {params}")
    return LogisticRegression(**params)


class LicenseClassifierPipeline:
    """
    ML pipeline for SPDX license text classification.
    
    Wraps scikit-learn Pipeline with TF-IDF vectorizer and Logistic Regression.
    Provides convenient methods for training, prediction, and persistence.
    
    Matching Priority Flow:
    1. TF-IDF vectorization
    2. Logistic Regression classification
    3. Probability calibration (optional)
    
    Confidence Ranges:
    - High confidence: >= 0.90
    - Medium confidence: 0.70-0.90
    - Low confidence: < 0.70
    
    Example:
        >>> pipeline = LicenseClassifierPipeline()
        >>> pipeline.fit(train_texts, train_labels)
        >>> result = pipeline.predict("MIT License text...")
        >>> print(result.spdx_id, result.confidence)
    """
    
    def __init__(
        self,
        tfidf_params: Optional[Dict] = None,
        classifier_params: Optional[Dict] = None,
    ):
        """
        Initialize the license classifier pipeline.
        
        Args:
            tfidf_params: Optional TF-IDF vectorizer parameters
            classifier_params: Optional Logistic Regression parameters
        """
        self.tfidf_params = tfidf_params or {}
        self.classifier_params = classifier_params or {}
        
        # Create pipeline components
        self.vectorizer = create_vectorizer(**self.tfidf_params)
        self.classifier = create_classifier(**self.classifier_params)
        
        # Build sklearn Pipeline
        self.pipeline = Pipeline([
            ('tfidf', self.vectorizer),
            ('clf', self.classifier),
        ])
        
        # Label encoder for class names
        self.label_encoder = LabelEncoder()
        self.classes_: Optional[np.ndarray] = None
        
        # Training state
        self.is_fitted = False
        
        logger.info("Initialized LicenseClassifierPipeline")
        logger.info(f"  TF-IDF params: {self.tfidf_params}")
        logger.info(f"  Classifier params: {self.classifier_params}")
    
    def fit(
        self,
        texts: List[str],
        labels: List[str],
    ) -> 'LicenseClassifierPipeline':
        """
        Fit the pipeline on training data.
        
        Args:
            texts: List of license text strings
            labels: List of SPDX license identifiers
            
        Returns:
            self (for method chaining)
        """
        logger.info(f"Fitting pipeline on {len(texts)} samples")
        
        # Encode labels
        y = self.label_encoder.fit_transform(labels)
        self.classes_ = self.label_encoder.classes_
        
        logger.info(f"  Classes: {len(self.classes_)} unique labels")
        
        # Fit the pipeline
        self.pipeline.fit(texts, y)
        self.is_fitted = True
        
        # Log feature count
        n_features = len(self.pipeline.named_steps['tfidf'].vocabulary_)
        logger.info(f"  Vocabulary size: {n_features} features")
        
        return self
    
    def predict(self, text: Union[str, List[str]]) -> Union[PredictionResult, List[PredictionResult]]:
        """
        Predict SPDX license ID for input text(s).
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            PredictionResult or list of PredictionResult
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before prediction")
        
        single_input = isinstance(text, str)
        texts = [text] if single_input else text
        
        # Get predictions and probabilities
        y_pred = self.pipeline.predict(texts)
        y_proba = self.pipeline.predict_proba(texts)
        
        results = []
        for i, (pred_idx, proba) in enumerate(zip(y_pred, y_proba)):
            spdx_id = self.label_encoder.inverse_transform([pred_idx])[0]
            confidence = float(np.max(proba))
            
            result = PredictionResult(
                spdx_id=spdx_id,
                confidence=confidence,
            )
            results.append(result)
        
        return results[0] if single_input else results
    
    def predict_proba(self, text: Union[str, List[str]]) -> Union[Dict[str, float], List[Dict[str, float]]]:
        """
        Get probability distribution over all classes.
        
        Args:
            text: Single text string or list of texts
            
        Returns:
            Dictionary mapping SPDX ID to probability, or list of such dicts
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before prediction")
        
        single_input = isinstance(text, str)
        texts = [text] if single_input else text
        
        # Get probabilities
        y_proba = self.pipeline.predict_proba(texts)
        
        results = []
        for proba in y_proba:
            prob_dict = {
                str(cls): float(p) 
                for cls, p in zip(self.classes_, proba)
            }
            results.append(prob_dict)
        
        return results[0] if single_input else results
    
    def predict_top_k(
        self,
        text: Union[str, List[str]],
        k: int = 3,
    ) -> Union[PredictionResult, List[PredictionResult]]:
        """
        Get top-k predictions with confidence scores.
        
        Args:
            text: Single text string or list of texts
            k: Number of top predictions to return
            
        Returns:
            PredictionResult with top_k field populated
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before prediction")
        
        single_input = isinstance(text, str)
        texts = [text] if single_input else text
        
        # Get probabilities
        y_proba = self.pipeline.predict_proba(texts)
        
        results = []
        for proba in y_proba:
            # Get top-k indices
            top_indices = np.argsort(proba)[::-1][:k]
            
            # Build top-k list
            top_k = [
                (str(self.classes_[idx]), float(proba[idx]))
                for idx in top_indices
            ]
            
            # Best prediction
            best_idx = top_indices[0]
            spdx_id = str(self.classes_[best_idx])
            confidence = float(proba[best_idx])
            
            # Full probability distribution
            prob_dict = {
                str(cls): float(p)
                for cls, p in zip(self.classes_, proba)
            }
            
            result = PredictionResult(
                spdx_id=spdx_id,
                confidence=confidence,
                probabilities=prob_dict,
                top_k=top_k,
            )
            results.append(result)
        
        return results[0] if single_input else results
    
    def get_params(self) -> Dict:
        """
        Get all pipeline parameters.
        
        Returns:
            Dictionary of all parameters
        """
        return {
            'tfidf_params': {**TFIDF_DEFAULTS, **self.tfidf_params},
            'classifier_params': {**LOGREG_DEFAULTS, **self.classifier_params},
            'pipeline_params': self.pipeline.get_params(),
        }
    
    def get_feature_names(self) -> List[str]:
        """
        Get feature names from fitted vectorizer.
        
        Returns:
            List of feature (word/ngram) names
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted first")
        
        return list(self.pipeline.named_steps['tfidf'].get_feature_names_out())
    
    def save(self, model_dir: Optional[Path] = None) -> Path:
        """
        Save the pipeline to disk.
        
        Args:
            model_dir: Directory to save to (default: from config)
            
        Returns:
            Path to saved model directory
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted pipeline")
        
        model_dir = model_dir or MODEL_DIR
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save pipeline
        pipeline_path = model_dir / "pipeline.joblib"
        joblib.dump(self.pipeline, pipeline_path)
        logger.info(f"Saved pipeline to {pipeline_path}")
        
        # Save classes
        classes_path = model_dir / "classes.json"
        with open(classes_path, 'w') as f:
            json.dump(list(self.classes_), f, indent=2)
        logger.info(f"Saved classes to {classes_path}")
        
        # Save config
        config_path = model_dir / "config.json"
        config = {
            'tfidf_params': {**TFIDF_DEFAULTS, **self.tfidf_params},
            'classifier_params': {**LOGREG_DEFAULTS, **self.classifier_params},
            'n_classes': len(self.classes_),
            'n_features': len(self.get_feature_names()),
        }
        # Convert tuples to lists for JSON serialization
        if 'ngram_range' in config['tfidf_params']:
            config['tfidf_params']['ngram_range'] = list(config['tfidf_params']['ngram_range'])
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        logger.info(f"Saved config to {config_path}")
        
        return model_dir
    
    @classmethod
    def load(cls, model_dir: Optional[Path] = None) -> 'LicenseClassifierPipeline':
        """
        Load a saved pipeline from disk.
        
        Args:
            model_dir: Directory to load from (default: from config)
            
        Returns:
            Loaded LicenseClassifierPipeline instance
        """
        model_dir = model_dir or MODEL_DIR
        model_dir = Path(model_dir)
        
        # Load pipeline
        pipeline_path = model_dir / "pipeline.joblib"
        if not pipeline_path.exists():
            raise FileNotFoundError(f"Pipeline not found: {pipeline_path}")
        
        pipeline_sklearn = joblib.load(pipeline_path)
        logger.info(f"Loaded pipeline from {pipeline_path}")
        
        # Load classes
        classes_path = model_dir / "classes.json"
        with open(classes_path, 'r') as f:
            classes = json.load(f)
        
        # Load config (optional)
        config_path = model_dir / "config.json"
        tfidf_params = {}
        classifier_params = {}
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            tfidf_params = config.get('tfidf_params', {})
            classifier_params = config.get('classifier_params', {})
        
        # Create instance
        instance = cls(
            tfidf_params=tfidf_params,
            classifier_params=classifier_params,
        )
        
        # Restore state
        instance.pipeline = pipeline_sklearn
        instance.vectorizer = pipeline_sklearn.named_steps['tfidf']
        instance.classifier = pipeline_sklearn.named_steps['clf']
        instance.classes_ = np.array(classes)
        instance.label_encoder.classes_ = np.array(classes)
        instance.is_fitted = True
        
        logger.info(f"Restored pipeline with {len(classes)} classes")
        
        return instance
    
    def __repr__(self) -> str:
        """String representation."""
        status = "fitted" if self.is_fitted else "unfitted"
        n_classes = len(self.classes_) if self.classes_ is not None else 0
        return f"LicenseClassifierPipeline(status={status}, classes={n_classes})"
