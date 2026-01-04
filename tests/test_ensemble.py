"""
Tests for the Ensemble Classifier module.
"""
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import numpy as np

from src.models.ensemble import (
    EnsembleClassifier,
    EnsemblePrediction,
    PredictionMethod,
)
from src.models.rule_matcher import RuleMatcher, RuleMatchResult, MatchMethod
from src.models.ml_pipeline import LicenseClassifierPipeline, PredictionResult


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_rule_matcher():
    """Create a mock rule matcher."""
    matcher = MagicMock(spec=RuleMatcher)
    return matcher


@pytest.fixture
def mock_ml_pipeline():
    """Create a mock ML pipeline."""
    pipeline = MagicMock(spec=LicenseClassifierPipeline)
    pipeline.is_fitted = True
    return pipeline


@pytest.fixture
def ensemble(mock_rule_matcher, mock_ml_pipeline):
    """Create an ensemble with mocked components."""
    return EnsembleClassifier(
        rule_matcher=mock_rule_matcher,
        ml_pipeline=mock_ml_pipeline,
        rule_threshold=0.95,
        ml_threshold=0.70,
        unknown_threshold=0.50,
    )


# =============================================================================
# EnsemblePrediction Tests
# =============================================================================

class TestEnsemblePrediction:
    """Tests for EnsemblePrediction dataclass."""
    
    def test_basic_creation(self):
        """Test basic prediction creation."""
        pred = EnsemblePrediction(
            spdx_id="MIT",
            confidence=0.95,
            method=PredictionMethod.RULE_EXACT,
        )
        assert pred.spdx_id == "MIT"
        assert pred.confidence == 0.95
        assert pred.method == PredictionMethod.RULE_EXACT
        assert pred.rule_result is None
        assert pred.ml_result is None
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        pred = EnsemblePrediction(
            spdx_id="Apache-2.0",
            confidence=0.88,
            method=PredictionMethod.ML,
        )
        result = pred.to_dict()
        assert result['spdx_id'] == "Apache-2.0"
        assert result['confidence'] == 0.88
        assert result['method'] == "ml"
    
    def test_to_dict_with_rule_result(self):
        """Test dictionary with rule result included."""
        rule_result = RuleMatchResult(
            spdx_id="GPL-3.0-only",
            confidence=0.99,
            method=MatchMethod.EXACT,
        )
        pred = EnsemblePrediction(
            spdx_id="GPL-3.0-only",
            confidence=0.99,
            method=PredictionMethod.RULE_EXACT,
            rule_result=rule_result,
        )
        result = pred.to_dict()
        assert 'rule_result' in result
        assert result['rule_result']['spdx_id'] == "GPL-3.0-only"
        assert result['rule_result']['method'] == "exact"
    
    def test_to_dict_with_ml_result(self):
        """Test dictionary with ML result included."""
        ml_result = PredictionResult(
            spdx_id="BSD-3-Clause",
            confidence=0.85,
            top_k=[("BSD-3-Clause", 0.85), ("BSD-2-Clause", 0.10)],
        )
        pred = EnsemblePrediction(
            spdx_id="BSD-3-Clause",
            confidence=0.85,
            method=PredictionMethod.ML,
            ml_result=ml_result,
        )
        result = pred.to_dict()
        assert 'ml_result' in result


class TestPredictionMethod:
    """Tests for PredictionMethod enum."""
    
    def test_all_methods_exist(self):
        """Test that all expected methods are defined."""
        assert PredictionMethod.RULE_EXACT.value == "rule_exact"
        assert PredictionMethod.RULE_HASH.value == "rule_hash"
        assert PredictionMethod.RULE_HEADER.value == "rule_header"
        assert PredictionMethod.ML.value == "ml"
        assert PredictionMethod.UNKNOWN.value == "unknown"


# =============================================================================
# EnsembleClassifier Initialization Tests
# =============================================================================

class TestEnsembleClassifierInit:
    """Tests for EnsembleClassifier initialization."""
    
    def test_init_with_components(self, mock_rule_matcher, mock_ml_pipeline):
        """Test initialization with components."""
        ensemble = EnsembleClassifier(
            rule_matcher=mock_rule_matcher,
            ml_pipeline=mock_ml_pipeline,
        )
        assert ensemble.is_ready
        assert ensemble.rule_matcher == mock_rule_matcher
        assert ensemble.ml_pipeline == mock_ml_pipeline
    
    def test_init_without_components(self):
        """Test initialization without components."""
        ensemble = EnsembleClassifier()
        assert not ensemble.is_ready
        assert ensemble.rule_matcher is None
        assert ensemble.ml_pipeline is None
    
    def test_init_with_custom_thresholds(self, mock_rule_matcher, mock_ml_pipeline):
        """Test initialization with custom thresholds."""
        ensemble = EnsembleClassifier(
            rule_matcher=mock_rule_matcher,
            ml_pipeline=mock_ml_pipeline,
            rule_threshold=0.90,
            ml_threshold=0.80,
            unknown_threshold=0.40,
        )
        assert ensemble.rule_threshold == 0.90
        assert ensemble.ml_threshold == 0.80
        assert ensemble.unknown_threshold == 0.40
    
    def test_set_rule_matcher(self, mock_rule_matcher, mock_ml_pipeline):
        """Test setting rule matcher."""
        ensemble = EnsembleClassifier(ml_pipeline=mock_ml_pipeline)
        assert not ensemble.is_ready
        
        ensemble.set_rule_matcher(mock_rule_matcher)
        assert ensemble.is_ready
    
    def test_set_ml_pipeline(self, mock_rule_matcher, mock_ml_pipeline):
        """Test setting ML pipeline."""
        ensemble = EnsembleClassifier(rule_matcher=mock_rule_matcher)
        assert not ensemble.is_ready
        
        ensemble.set_ml_pipeline(mock_ml_pipeline)
        assert ensemble.is_ready
    
    def test_not_ready_with_unfitted_pipeline(self, mock_rule_matcher):
        """Test not ready when pipeline is not fitted."""
        pipeline = MagicMock(spec=LicenseClassifierPipeline)
        pipeline.is_fitted = False
        
        ensemble = EnsembleClassifier(
            rule_matcher=mock_rule_matcher,
            ml_pipeline=pipeline,
        )
        assert not ensemble.is_ready


# =============================================================================
# EnsembleClassifier Prediction Tests
# =============================================================================

class TestEnsembleClassifierPredict:
    """Tests for EnsembleClassifier.predict()."""
    
    def test_predict_not_ready_raises(self):
        """Test that predict raises when not ready."""
        ensemble = EnsembleClassifier()
        with pytest.raises(RuntimeError, match="not ready"):
            ensemble.predict("license text")
    
    def test_predict_rule_match_high_confidence(self, ensemble, mock_rule_matcher, mock_ml_pipeline):
        """Test prediction with high-confidence rule match."""
        rule_result = RuleMatchResult(
            spdx_id="MIT",
            confidence=0.99,
            method=MatchMethod.EXACT,
        )
        mock_rule_matcher.match.return_value = rule_result
        
        result = ensemble.predict("MIT license text")
        
        assert result.spdx_id == "MIT"
        assert result.confidence == 0.99
        assert result.method == PredictionMethod.RULE_EXACT
        assert result.rule_result == rule_result
        # ML should not be called when rule matches with high confidence
        mock_ml_pipeline.predict.assert_not_called()
    
    def test_predict_rule_match_header(self, ensemble, mock_rule_matcher, mock_ml_pipeline):
        """Test prediction with header pattern match."""
        rule_result = RuleMatchResult(
            spdx_id="Apache-2.0",
            confidence=0.96,
            method=MatchMethod.KEYWORD,
        )
        mock_rule_matcher.match.return_value = rule_result
        
        result = ensemble.predict("Apache license header")
        
        assert result.spdx_id == "Apache-2.0"
        assert result.method == PredictionMethod.RULE_HEADER
    
    def test_predict_fallback_to_ml(self, ensemble, mock_rule_matcher, mock_ml_pipeline):
        """Test fallback to ML when rule doesn't match."""
        mock_rule_matcher.match.return_value = None
        
        ml_result = PredictionResult(
            spdx_id="GPL-3.0-only",
            confidence=0.85,
            top_k=[("GPL-3.0-only", 0.85)],
        )
        mock_ml_pipeline.predict.return_value = ml_result
        
        result = ensemble.predict("GPL license text")
        
        assert result.spdx_id == "GPL-3.0-only"
        assert result.confidence == 0.85
        assert result.method == PredictionMethod.ML
        assert result.ml_result == ml_result
        mock_ml_pipeline.predict.assert_called_once()
    
    def test_predict_fallback_when_rule_low_confidence(
        self, ensemble, mock_rule_matcher, mock_ml_pipeline
    ):
        """Test ML fallback when rule match has low confidence."""
        rule_result = RuleMatchResult(
            spdx_id="BSD-3-Clause",
            confidence=0.80,  # Below threshold
            method=MatchMethod.FUZZY,
        )
        mock_rule_matcher.match.return_value = rule_result
        
        ml_result = PredictionResult(
            spdx_id="BSD-3-Clause",
            confidence=0.90,
            top_k=[("BSD-3-Clause", 0.90)],
        )
        mock_ml_pipeline.predict.return_value = ml_result
        
        result = ensemble.predict("BSD license")
        
        assert result.method == PredictionMethod.ML
        assert result.rule_result == rule_result  # Still stores rule result
    
    def test_predict_unknown_low_confidence(self, ensemble, mock_rule_matcher, mock_ml_pipeline):
        """Test UNKNOWN result when ML confidence is too low."""
        mock_rule_matcher.match.return_value = None
        
        ml_result = PredictionResult(
            spdx_id="Unlicense",
            confidence=0.30,  # Below unknown_threshold
            top_k=[("Unlicense", 0.30)],
        )
        mock_ml_pipeline.predict.return_value = ml_result
        
        result = ensemble.predict("weird license text")
        
        assert result.spdx_id == "UNKNOWN"
        assert result.confidence == 0.30
        assert result.method == PredictionMethod.UNKNOWN
        assert result.ml_result == ml_result


class TestEnsembleClassifierPredictTopK:
    """Tests for EnsembleClassifier.predict_top_k()."""
    
    def test_predict_top_k_not_ready_raises(self):
        """Test that predict_top_k raises when not ready."""
        ensemble = EnsembleClassifier()
        with pytest.raises(RuntimeError, match="not ready"):
            ensemble.predict_top_k("license text", k=3)
    
    def test_predict_top_k_with_rule_match(
        self, ensemble, mock_rule_matcher, mock_ml_pipeline
    ):
        """Test top-k includes rule match at top."""
        rule_result = RuleMatchResult(
            spdx_id="MIT",
            confidence=0.99,
            method=MatchMethod.EXACT,
        )
        mock_rule_matcher.match.return_value = rule_result
        
        ml_result = PredictionResult(
            spdx_id="MIT",
            confidence=0.85,
            top_k=[("MIT", 0.85), ("BSD-3-Clause", 0.10), ("Apache-2.0", 0.05)],
        )
        mock_ml_pipeline.predict_top_k.return_value = ml_result
        
        results = ensemble.predict_top_k("MIT license", k=3)
        
        assert len(results) == 3
        # Rule match should be first
        assert results[0][0] == "MIT"
        assert results[0][1] == 0.99
        assert results[0][2] == "rule_exact"
    
    def test_predict_top_k_no_duplicates(
        self, ensemble, mock_rule_matcher, mock_ml_pipeline
    ):
        """Test that duplicates are removed."""
        rule_result = RuleMatchResult(
            spdx_id="MIT",
            confidence=0.99,
            method=MatchMethod.EXACT,
        )
        mock_rule_matcher.match.return_value = rule_result
        
        ml_result = PredictionResult(
            spdx_id="MIT",
            confidence=0.85,
            top_k=[("MIT", 0.85), ("BSD-3-Clause", 0.10)],
        )
        mock_ml_pipeline.predict_top_k.return_value = ml_result
        
        results = ensemble.predict_top_k("MIT license", k=5)
        
        # Should only have MIT once
        mit_count = sum(1 for r in results if r[0] == "MIT")
        assert mit_count == 1
    
    def test_predict_top_k_ml_only(
        self, ensemble, mock_rule_matcher, mock_ml_pipeline
    ):
        """Test top-k with only ML results."""
        mock_rule_matcher.match.return_value = None
        
        ml_result = PredictionResult(
            spdx_id="GPL-3.0-only",
            confidence=0.80,
            top_k=[
                ("GPL-3.0-only", 0.80),
                ("GPL-2.0-only", 0.15),
                ("LGPL-3.0-only", 0.05),
            ],
        )
        mock_ml_pipeline.predict_top_k.return_value = ml_result
        
        results = ensemble.predict_top_k("GPL license", k=3)
        
        assert len(results) == 3
        assert all(r[2] == "ml" for r in results)


# =============================================================================
# EnsembleClassifier Save/Load Tests
# =============================================================================

class TestEnsembleClassifierSaveLoad:
    """Tests for EnsembleClassifier save and load."""
    
    def test_get_config(self, ensemble):
        """Test getting configuration."""
        config = ensemble.get_config()
        
        assert config['rule_threshold'] == 0.95
        assert config['ml_threshold'] == 0.70
        assert config['unknown_threshold'] == 0.50
        assert config['is_ready'] is True
    
    def test_save(self, ensemble):
        """Test saving ensemble configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ensemble.save(tmpdir)
            
            config_file = Path(tmpdir) / "ensemble_config.json"
            assert config_file.exists()
            
            with open(config_file) as f:
                config = json.load(f)
            
            assert config['rule_threshold'] == 0.95
            assert config['ml_threshold'] == 0.70
            assert config['unknown_threshold'] == 0.50
    
    def test_load(self, mock_rule_matcher, mock_ml_pipeline):
        """Test loading ensemble configuration."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save config
            config = {
                'rule_threshold': 0.90,
                'ml_threshold': 0.75,
                'unknown_threshold': 0.45,
            }
            with open(Path(tmpdir) / "ensemble_config.json", 'w') as f:
                json.dump(config, f)
            
            # Load
            ensemble = EnsembleClassifier.load(
                tmpdir,
                rule_matcher=mock_rule_matcher,
                ml_pipeline=mock_ml_pipeline,
            )
            
            assert ensemble.rule_threshold == 0.90
            assert ensemble.ml_threshold == 0.75
            assert ensemble.unknown_threshold == 0.45
            assert ensemble.is_ready
    
    def test_save_creates_directory(self, ensemble):
        """Test save creates directory if needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            new_dir = Path(tmpdir) / "nested" / "path"
            ensemble.save(new_dir)
            
            assert (new_dir / "ensemble_config.json").exists()


# =============================================================================
# EnsembleClassifier Threshold Calibration Tests
# =============================================================================

class TestEnsembleCalibration:
    """Tests for threshold calibration."""
    
    def test_calibrate_not_ready_raises(self):
        """Test that calibrate raises when not ready."""
        ensemble = EnsembleClassifier()
        with pytest.raises(RuntimeError, match="not ready"):
            ensemble.calibrate_thresholds([], [])
    
    def test_calibrate_thresholds(self, ensemble, mock_rule_matcher, mock_ml_pipeline):
        """Test threshold calibration on validation data."""
        # Setup mock responses
        def rule_match_side_effect(text):
            if "MIT" in text:
                return RuleMatchResult(
                    spdx_id="MIT",
                    confidence=0.99,
                    method=MatchMethod.EXACT,
                )
            return None
        
        mock_rule_matcher.match.side_effect = rule_match_side_effect
        
        # ML predictions
        predictions = [
            PredictionResult("MIT", 0.95, []),
            PredictionResult("Apache-2.0", 0.85, []),
            PredictionResult("GPL-3.0-only", 0.75, []),
        ]
        mock_ml_pipeline.predict.side_effect = predictions
        
        X_val = ["MIT license", "Apache license", "GPL license"]
        y_val = ["MIT", "Apache-2.0", "GPL-3.0-only"]
        
        thresholds = ensemble.calibrate_thresholds(X_val, y_val, target_precision=0.90)
        
        assert 'rule_threshold' in thresholds
        assert 'ml_threshold' in thresholds
        assert 0.0 <= thresholds['rule_threshold'] <= 1.0
        assert 0.0 <= thresholds['ml_threshold'] <= 1.0
    
    def test_find_threshold_empty_predictions(self, ensemble):
        """Test threshold finding with empty predictions."""
        threshold = ensemble._find_threshold([], target_precision=0.95)
        assert threshold == 0.95  # Default
    
    def test_find_threshold_all_correct(self, ensemble):
        """Test threshold finding when all predictions are correct."""
        predictions = [(0.95, True), (0.85, True), (0.75, True)]
        threshold = ensemble._find_threshold(predictions, target_precision=0.90)
        # Since all are correct, precision is 1.0 at any threshold
        # Algorithm starts at 0.99 and goes down, returns first that has samples above
        # First threshold with samples above is 0.95
        assert threshold == 0.95


# =============================================================================
# Integration Tests (with real components)
# =============================================================================

class TestEnsembleIntegration:
    """Integration tests with real components."""
    
    @pytest.fixture
    def real_ensemble(self, tmp_path):
        """Create ensemble with real (trained) components for integration tests."""
        from src.models.ml_pipeline import LicenseClassifierPipeline
        from src.models.rule_matcher import RuleMatcher
        
        # Create training data
        train_data = {
            'MIT': [
                "Permission is hereby granted, free of charge, to any person obtaining a copy",
                "MIT License copyright permission granted free of charge",
                "Permission to use copy modify distribute MIT license",
            ],
            'Apache-2.0': [
                "Licensed under the Apache License, Version 2.0",
                "Apache License Version 2.0 January 2004",
                "Apache license version 2.0 http://www.apache.org/licenses/",
            ],
            'GPL-3.0-only': [
                "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007",
                "GPL version 3 free software foundation",
                "GNU GPL v3 general public license version 3",
            ],
        }
        
        X_train = []
        y_train = []
        for spdx_id, texts in train_data.items():
            for text in texts:
                X_train.append(text)
                y_train.append(spdx_id)
        
        # Train pipeline using proper API (use min_df=1 for small dataset)
        pipeline = LicenseClassifierPipeline(
            tfidf_params={'max_features': 100, 'min_df': 1},
            classifier_params={'max_iter': 1000},
        )
        pipeline.fit(X_train, y_train)
        
        # Create rule matcher (minimal setup)
        rule_matcher = MagicMock(spec=RuleMatcher)
        rule_matcher.match.return_value = None  # No rule matches by default
        
        return EnsembleClassifier(
            rule_matcher=rule_matcher,
            ml_pipeline=pipeline,
        )
    
    def test_integration_ml_prediction(self, real_ensemble):
        """Test ML prediction in integration scenario."""
        result = real_ensemble.predict("Permission is hereby granted MIT license")
        
        # May return UNKNOWN if confidence < threshold, or a valid class
        assert result.spdx_id in ['MIT', 'Apache-2.0', 'GPL-3.0-only', 'UNKNOWN']
        assert 0.0 <= result.confidence <= 1.0
        # If UNKNOWN, method should be UNKNOWN; otherwise ML
        if result.spdx_id == 'UNKNOWN':
            assert result.method == PredictionMethod.UNKNOWN
        else:
            assert result.method == PredictionMethod.ML
    
    def test_integration_rule_priority(self, real_ensemble):
        """Test that rule-based matches take priority."""
        # Set up rule match
        real_ensemble.rule_matcher.match.return_value = RuleMatchResult(
            spdx_id="MIT",
            confidence=0.99,
            method=MatchMethod.EXACT,
        )
        
        result = real_ensemble.predict("Some license text")
        
        assert result.spdx_id == "MIT"
        assert result.method == PredictionMethod.RULE_EXACT
    
    def test_integration_save_load_roundtrip(self, real_ensemble, tmp_path):
        """Test save/load preserves configuration."""
        # Save
        real_ensemble.rule_threshold = 0.88
        real_ensemble.ml_threshold = 0.77
        real_ensemble.unknown_threshold = 0.55
        real_ensemble.save(tmp_path)
        
        # Load with new components
        loaded = EnsembleClassifier.load(
            tmp_path,
            rule_matcher=real_ensemble.rule_matcher,
            ml_pipeline=real_ensemble.ml_pipeline,
        )
        
        assert loaded.rule_threshold == 0.88
        assert loaded.ml_threshold == 0.77
        assert loaded.unknown_threshold == 0.55
