"""
Ensemble Classifier for SPDX License Classification.

This module provides a hybrid classifier that combines rule-based matching
with ML prediction, using confidence thresholds to select the best approach.
"""
import json
import logging
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict

import numpy as np

from src.config import (
    RULE_THRESHOLD,
    ML_THRESHOLD,
    UNKNOWN_THRESHOLD,
    MODEL_DIR,
)
from src.models.ml_pipeline import LicenseClassifierPipeline, PredictionResult
from src.models.rule_matcher import RuleMatcher, RuleMatchResult, MatchMethod

# Setup logging
logger = logging.getLogger(__name__)


class PredictionMethod(Enum):
    """Method used for prediction."""
    RULE_EXACT = "rule_exact"
    RULE_HASH = "rule_hash"
    RULE_HEADER = "rule_header"
    ML = "ml"
    UNKNOWN = "unknown"


# License pairs with identical canonical text (cannot be distinguished by text alone)
IDENTICAL_TEXT_PAIRS = {
    frozenset({"GPL-2.0-only", "GPL-2.0-or-later"}),
    frozenset({"GPL-3.0-only", "GPL-3.0-or-later"}),
    frozenset({"LGPL-2.1-only", "LGPL-2.1-or-later"}),
    frozenset({"LGPL-3.0-only", "LGPL-3.0-or-later"}),
    frozenset({"AGPL-3.0-only", "AGPL-3.0-or-later"}),
}

# Map from -or-later to the pair for quick lookup
IDENTICAL_TEXT_LOOKUP = {
    "GPL-2.0-or-later": ["GPL-2.0-only", "GPL-2.0-or-later"],
    "GPL-3.0-or-later": ["GPL-3.0-only", "GPL-3.0-or-later"],
    "LGPL-2.1-or-later": ["LGPL-2.1-only", "LGPL-2.1-or-later"],
    "LGPL-3.0-or-later": ["LGPL-3.0-only", "LGPL-3.0-or-later"],
    "AGPL-3.0-or-later": ["AGPL-3.0-only", "AGPL-3.0-or-later"],
}

# Confidence penalty for ambiguous matches (100% -> 95%)
AMBIGUOUS_CONFIDENCE_PENALTY = 0.05


@dataclass
class EnsemblePrediction:
    """
    Result of an ensemble prediction.
    
    Attributes:
        spdx_id: Predicted SPDX license identifier
        confidence: Prediction confidence (0-1)
        method: Method used for prediction
        rule_result: Rule-based result (if applicable)
        ml_result: ML result (if applicable)
        is_ambiguous: True if multiple licenses have identical text
        all_matches: All possible license IDs when ambiguous
        ambiguity_note: Explanation when result is ambiguous
    """
    spdx_id: str
    confidence: float
    method: PredictionMethod
    rule_result: Optional[RuleMatchResult] = None
    ml_result: Optional[PredictionResult] = None
    is_ambiguous: bool = False
    all_matches: Optional[List[str]] = None
    ambiguity_note: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            'spdx_id': self.spdx_id,
            'confidence': self.confidence,
            'method': self.method.value,
        }
        # Include ambiguity information when present
        if self.is_ambiguous:
            result['is_ambiguous'] = True
            result['all_matches'] = self.all_matches
            result['ambiguity_note'] = self.ambiguity_note
        if self.rule_result:
            result['rule_result'] = {
                'spdx_id': self.rule_result.spdx_id,
                'confidence': self.rule_result.confidence,
                'method': self.rule_result.method.value,
            }
        if self.ml_result:
            result['ml_result'] = self.ml_result.to_dict()
        return result


class EnsembleClassifier:
    """
    Hybrid classifier combining rule-based and ML approaches.
    
    Prediction Strategy:
    1. Try rule-based matching first (exact hash, header patterns)
    2. If rule match confidence >= RULE_THRESHOLD, use rule result
    3. Otherwise, fall back to ML prediction
    4. If ML confidence < UNKNOWN_THRESHOLD, return UNKNOWN
    
    Attributes:
        rule_matcher: Rule-based matcher
        ml_pipeline: ML classification pipeline
        rule_threshold: Minimum confidence for rule-based match
        ml_threshold: Minimum confidence for ML prediction
        unknown_threshold: Below this, return UNKNOWN
    """
    
    def __init__(
        self,
        rule_matcher: Optional[RuleMatcher] = None,
        ml_pipeline: Optional[LicenseClassifierPipeline] = None,
        rule_threshold: float = RULE_THRESHOLD,
        ml_threshold: float = ML_THRESHOLD,
        unknown_threshold: float = UNKNOWN_THRESHOLD,
    ):
        """
        Initialize ensemble classifier.
        
        Args:
            rule_matcher: Pre-configured rule matcher
            ml_pipeline: Pre-trained ML pipeline
            rule_threshold: Minimum confidence for rule matches
            ml_threshold: Minimum confidence for ML predictions
            unknown_threshold: Below this, predict UNKNOWN
        """
        self.rule_matcher = rule_matcher
        self.ml_pipeline = ml_pipeline
        self.rule_threshold = rule_threshold
        self.ml_threshold = ml_threshold
        self.unknown_threshold = unknown_threshold
        
        self._is_ready = (
            self.rule_matcher is not None and 
            self.ml_pipeline is not None and
            self.ml_pipeline.is_fitted
        )
        
        logger.info(
            f"EnsembleClassifier initialized: "
            f"rule_threshold={rule_threshold}, "
            f"ml_threshold={ml_threshold}, "
            f"unknown_threshold={unknown_threshold}"
        )
    
    @property
    def is_ready(self) -> bool:
        """Check if ensemble is ready for predictions."""
        return self._is_ready
    
    def set_rule_matcher(self, rule_matcher: RuleMatcher) -> 'EnsembleClassifier':
        """Set the rule matcher."""
        self.rule_matcher = rule_matcher
        self._update_ready_state()
        return self
    
    def set_ml_pipeline(self, ml_pipeline: LicenseClassifierPipeline) -> 'EnsembleClassifier':
        """Set the ML pipeline."""
        self.ml_pipeline = ml_pipeline
        self._update_ready_state()
        return self
    
    def _update_ready_state(self) -> None:
        """Update the ready state."""
        self._is_ready = (
            self.rule_matcher is not None and 
            self.ml_pipeline is not None and
            self.ml_pipeline.is_fitted
        )
    
    def predict(self, text: str) -> EnsemblePrediction:
        """
        Predict license for given text.
        
        Strategy:
        1. Try rule-based match
        2. If rule confidence >= threshold, return rule result
        3. Else use ML prediction
        4. If ML confidence < unknown_threshold, return UNKNOWN
        
        Args:
            text: License text to classify
            
        Returns:
            EnsemblePrediction with result and method used
        """
        if not self._is_ready:
            raise RuntimeError("Ensemble is not ready. Set rule_matcher and ml_pipeline.")
        
        # Try rule-based matching first
        rule_result = self.rule_matcher.match(text)
        
        if rule_result and rule_result.confidence >= self.rule_threshold:
            # Rule match is confident enough
            method = self._rule_method_to_prediction_method(rule_result.method)
            logger.debug(
                f"Rule match: {rule_result.spdx_id} "
                f"(conf={rule_result.confidence:.2f}, method={method.value})"
            )
            
            # Check for ambiguous matches (identical license texts)
            is_ambiguous, all_matches, note = self._check_ambiguity(rule_result)
            
            # Apply confidence penalty for ambiguous matches
            final_confidence = rule_result.confidence
            if is_ambiguous:
                final_confidence = max(0.0, rule_result.confidence - AMBIGUOUS_CONFIDENCE_PENALTY)
                logger.info(
                    f"Ambiguous match detected: {all_matches} "
                    f"(confidence adjusted: {rule_result.confidence:.2f} -> {final_confidence:.2f})"
                )
            
            return EnsemblePrediction(
                spdx_id=rule_result.spdx_id,
                confidence=final_confidence,
                method=method,
                rule_result=rule_result,
                is_ambiguous=is_ambiguous,
                all_matches=all_matches,
                ambiguity_note=note,
            )
        
        # Fall back to ML prediction
        ml_result = self.ml_pipeline.predict(text)
        
        if ml_result.confidence < self.unknown_threshold:
            # Too low confidence, return UNKNOWN
            logger.debug(
                f"UNKNOWN: ML confidence {ml_result.confidence:.2f} "
                f"< threshold {self.unknown_threshold}"
            )
            return EnsemblePrediction(
                spdx_id="UNKNOWN",
                confidence=ml_result.confidence,
                method=PredictionMethod.UNKNOWN,
                ml_result=ml_result,
                rule_result=rule_result,
            )
        
        # Use ML prediction - check for identical-text pair ambiguity
        is_ambiguous, all_matches, note = self._check_ml_ambiguity(ml_result.spdx_id)
        
        logger.debug(
            f"ML match: {ml_result.spdx_id} "
            f"(conf={ml_result.confidence:.2f}, ambiguous={is_ambiguous})"
        )
        return EnsemblePrediction(
            spdx_id=ml_result.spdx_id,
            confidence=ml_result.confidence,
            method=PredictionMethod.ML,
            ml_result=ml_result,
            rule_result=rule_result,
            is_ambiguous=is_ambiguous,
            all_matches=all_matches,
            ambiguity_note=note,
        )
    
    def _check_ml_ambiguity(
        self,
        spdx_id: str
    ) -> Tuple[bool, Optional[List[str]], Optional[str]]:
        """
        Check if the ML prediction is for a license with an identical-text counterpart.
        
        Since the ML model only knows -or-later variants, we flag predictions
        for these licenses as ambiguous to maintain transparency.
        
        Args:
            spdx_id: The predicted SPDX identifier
            
        Returns:
            Tuple of (is_ambiguous, all_matches, ambiguity_note)
        """
        if spdx_id in IDENTICAL_TEXT_LOOKUP:
            all_matches = IDENTICAL_TEXT_LOOKUP[spdx_id]
            note = (
                f"The license text is identical for {' and '.join(all_matches)}. "
                f"The distinction depends on how the license is applied in the project "
                f"(e.g., 'GPL v3 or any later version' indicates -or-later). "
                f"Check the project's copyright headers or metadata to determine the correct variant."
            )
            return True, all_matches, note
        
        return False, None, None

    def _check_ambiguity(
        self, 
        rule_result: RuleMatchResult
    ) -> Tuple[bool, Optional[List[str]], Optional[str]]:
        """
        Check if the rule result is ambiguous (multiple licenses with identical text).
        
        Args:
            rule_result: The rule-based match result
            
        Returns:
            Tuple of (is_ambiguous, all_matches, ambiguity_note)
        """
        # Check if rule matcher found multiple matches
        if rule_result.all_matches and len(rule_result.all_matches) > 1:
            matches = sorted(rule_result.all_matches)
            match_set = frozenset(matches)
            
            # Check if this is a known identical-text pair
            if match_set in IDENTICAL_TEXT_PAIRS:
                note = (
                    f"The license text is identical for {' and '.join(matches)}. "
                    f"The distinction depends on how the license is applied in the project "
                    f"(e.g., 'GPL v3 or any later version' indicates -or-later). "
                    f"Check the project's copyright headers or metadata to determine the correct variant."
                )
                return True, matches, note
        
        return False, None, None
    
    def _rule_method_to_prediction_method(self, method: MatchMethod) -> PredictionMethod:
        """Convert MatchMethod to PredictionMethod."""
        mapping = {
            MatchMethod.EXACT: PredictionMethod.RULE_EXACT,
            MatchMethod.FUZZY: PredictionMethod.RULE_HASH,
            MatchMethod.KEYWORD: PredictionMethod.RULE_HEADER,
        }
        return mapping.get(method, PredictionMethod.RULE_EXACT)
    
    def predict_top_k(
        self, 
        text: str, 
        k: int = 5
    ) -> List[Tuple[str, float, str]]:
        """
        Get top-k predictions with methods.
        
        Args:
            text: License text to classify
            k: Number of top predictions to return
            
        Returns:
            List of (spdx_id, confidence, method) tuples
        """
        if not self._is_ready:
            raise RuntimeError("Ensemble is not ready.")
        
        results = []
        
        # Get rule-based match
        rule_result = self.rule_matcher.match(text)
        if rule_result and rule_result.confidence >= self.rule_threshold:
            method = self._rule_method_to_prediction_method(rule_result.method)
            results.append((
                rule_result.spdx_id,
                rule_result.confidence,
                method.value,
            ))
        
        # Get ML top-k
        ml_result = self.ml_pipeline.predict_top_k(text, k=k)
        for spdx_id, prob in ml_result.top_k:
            # Avoid duplicates
            if not any(r[0] == spdx_id for r in results):
                results.append((spdx_id, prob, PredictionMethod.ML.value))
        
        # Sort by confidence and limit to k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
    
    def calibrate_thresholds(
        self,
        X_val: List[str],
        y_val: List[str],
        target_precision: float = 0.95,
    ) -> Dict[str, float]:
        """
        Calibrate thresholds on validation set.
        
        Finds thresholds that achieve target precision for each method.
        
        Args:
            X_val: Validation texts
            y_val: Validation labels
            target_precision: Target precision for threshold selection
            
        Returns:
            Dictionary with calibrated thresholds
        """
        if not self._is_ready:
            raise RuntimeError("Ensemble is not ready.")
        
        # Collect predictions with confidences
        rule_preds = []
        ml_preds = []
        
        for text, true_label in zip(X_val, y_val):
            # Rule prediction
            rule_result = self.rule_matcher.match(text)
            if rule_result:
                is_correct = rule_result.spdx_id == true_label
                rule_preds.append((rule_result.confidence, is_correct))
            
            # ML prediction
            ml_result = self.ml_pipeline.predict(text)
            is_correct = ml_result.spdx_id == true_label
            ml_preds.append((ml_result.confidence, is_correct))
        
        # Find threshold for target precision
        calibrated = {
            'rule_threshold': self._find_threshold(rule_preds, target_precision),
            'ml_threshold': self._find_threshold(ml_preds, target_precision),
        }
        
        logger.info(f"Calibrated thresholds: {calibrated}")
        return calibrated
    
    def _find_threshold(
        self, 
        predictions: List[Tuple[float, bool]], 
        target_precision: float
    ) -> float:
        """Find threshold that achieves target precision."""
        if not predictions:
            return 0.95  # Default high threshold
        
        # Sort by confidence descending
        sorted_preds = sorted(predictions, key=lambda x: x[0], reverse=True)
        
        for threshold in np.arange(0.99, 0.01, -0.01):
            above_threshold = [(c, correct) for c, correct in sorted_preds if c >= threshold]
            if not above_threshold:
                continue
            
            precision = sum(1 for _, correct in above_threshold if correct) / len(above_threshold)
            if precision >= target_precision:
                return float(threshold)
        
        return 0.95  # Default if can't find threshold
    
    def get_config(self) -> Dict[str, Any]:
        """Get ensemble configuration."""
        return {
            'rule_threshold': self.rule_threshold,
            'ml_threshold': self.ml_threshold,
            'unknown_threshold': self.unknown_threshold,
            'is_ready': self._is_ready,
        }
    
    def save(self, model_dir: Union[str, Path]) -> None:
        """
        Save ensemble to directory.
        
        Saves:
        - ensemble_config.json: Thresholds and settings
        - ML pipeline is saved separately
        
        Args:
            model_dir: Directory to save to
        """
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        config = self.get_config()
        config_file = model_dir / "ensemble_config.json"
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Saved ensemble config to {config_file}")
    
    @classmethod
    def load(
        cls,
        model_dir: Union[str, Path],
        rule_matcher: Optional[RuleMatcher] = None,
        ml_pipeline: Optional[LicenseClassifierPipeline] = None,
    ) -> 'EnsembleClassifier':
        """
        Load ensemble from directory.
        
        Args:
            model_dir: Directory with saved ensemble
            rule_matcher: Rule matcher instance (must be provided)
            ml_pipeline: ML pipeline instance (loads from model_dir if not provided)
            
        Returns:
            Loaded EnsembleClassifier
        """
        model_dir = Path(model_dir)
        config_file = model_dir / "ensemble_config.json"
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        # Load ML pipeline if not provided
        if ml_pipeline is None:
            ml_pipeline = LicenseClassifierPipeline.load(model_dir)
        
        ensemble = cls(
            rule_matcher=rule_matcher,
            ml_pipeline=ml_pipeline,
            rule_threshold=config.get('rule_threshold', RULE_THRESHOLD),
            ml_threshold=config.get('ml_threshold', ML_THRESHOLD),
            unknown_threshold=config.get('unknown_threshold', UNKNOWN_THRESHOLD),
        )
        
        logger.info(f"Loaded ensemble from {model_dir}")
        return ensemble
