"""
Model modules for SPDX license classifier.

This package contains:
- Rule-based matcher
- ML pipeline (TF-IDF + Logistic Regression)
- Confidence calibration
- Ensemble classifier
"""

from src.models.rule_matcher import RuleMatcher, RuleMatchResult, MatchMethod
from src.models.ml_pipeline import (
    LicenseClassifierPipeline,
    PredictionResult,
    create_vectorizer,
    create_classifier,
)
from src.models.calibration import (
    compute_expected_calibration_error,
    compute_multiclass_ece,
    generate_reliability_diagram_data,
    save_reliability_diagram,
    CalibratedPipeline,
    evaluate_calibration,
)
from src.models.ensemble import (
    EnsembleClassifier,
    EnsemblePrediction,
    PredictionMethod,
)

__all__ = [
    # Rule-based
    'RuleMatcher',
    'RuleMatchResult',
    'MatchMethod',
    # ML Pipeline
    'LicenseClassifierPipeline',
    'PredictionResult',
    'create_vectorizer',
    'create_classifier',
    # Calibration
    'compute_expected_calibration_error',
    'compute_multiclass_ece',
    'generate_reliability_diagram_data',
    'save_reliability_diagram',
    'CalibratedPipeline',
    'evaluate_calibration',
    # Ensemble
    'EnsembleClassifier',
    'EnsemblePrediction',
    'PredictionMethod',
]
