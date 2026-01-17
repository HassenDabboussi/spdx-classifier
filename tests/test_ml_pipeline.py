"""
Tests for ML Pipeline (LicenseClassifierPipeline).

Tests cover:
- Pipeline initialization
- Fitting and prediction
- Probability methods
- Save/load functionality
- sklearn compatibility
"""
import json
import pytest
import tempfile
import numpy as np
from pathlib import Path

from src.models.ml_pipeline import (
    LicenseClassifierPipeline,
    PredictionResult,
    create_vectorizer,
    create_classifier,
)


class TestFactoryFunctions:
    """Test factory functions for vectorizer and classifier."""
    
    def test_create_vectorizer_defaults(self):
        """Test creating vectorizer with default parameters."""
        vectorizer = create_vectorizer()
        
        assert vectorizer is not None
        assert vectorizer.ngram_range == (1, 2)
        assert vectorizer.max_features == 5000  # v2.0.0: reduced from 10K for efficiency
        assert vectorizer.strip_accents == 'unicode'
    
    def test_create_vectorizer_custom(self):
        """Test creating vectorizer with custom parameters."""
        vectorizer = create_vectorizer(
            max_features=5000,
            ngram_range=(1, 1),
        )
        
        assert vectorizer.max_features == 5000
        assert vectorizer.ngram_range == (1, 1)
    
    def test_create_classifier_defaults(self):
        """Test creating classifier with default parameters."""
        classifier = create_classifier()
        
        assert classifier is not None
        assert classifier.solver == 'lbfgs'
        assert classifier.class_weight == 'balanced'
        # Note: multi_class removed in sklearn 1.7+
        assert classifier.random_state == 42
    
    def test_create_classifier_custom(self):
        """Test creating classifier with custom parameters."""
        classifier = create_classifier(
            C=10.0,
            max_iter=1000,
        )
        
        assert classifier.C == 10.0
        assert classifier.max_iter == 1000


class TestPredictionResult:
    """Test PredictionResult dataclass."""
    
    def test_create_result(self):
        """Test creating prediction result."""
        result = PredictionResult(
            spdx_id='MIT',
            confidence=0.95,
        )
        
        assert result.spdx_id == 'MIT'
        assert result.confidence == 0.95
        assert result.probabilities is None
        assert result.top_k is None
    
    def test_result_with_top_k(self):
        """Test result with top-k predictions."""
        result = PredictionResult(
            spdx_id='MIT',
            confidence=0.95,
            top_k=[('MIT', 0.95), ('ISC', 0.03), ('BSD-2-Clause', 0.02)],
        )
        
        assert len(result.top_k) == 3
        assert result.top_k[0][0] == 'MIT'
    
    def test_to_dict(self):
        """Test converting result to dictionary."""
        result = PredictionResult(
            spdx_id='Apache-2.0',
            confidence=0.88,
        )
        
        d = result.to_dict()
        
        assert d['spdx_id'] == 'Apache-2.0'
        assert d['confidence'] == 0.88
        assert 'probabilities' not in d


class TestPipelineInit:
    """Test pipeline initialization."""
    
    def test_default_init(self):
        """Test creating pipeline with defaults."""
        pipeline = LicenseClassifierPipeline()
        
        assert pipeline is not None
        assert pipeline.is_fitted == False
        assert pipeline.classes_ is None
        assert pipeline.pipeline is not None
    
    def test_custom_params(self):
        """Test creating pipeline with custom parameters."""
        pipeline = LicenseClassifierPipeline(
            tfidf_params={'max_features': 5000},
            classifier_params={'C': 0.1},
        )
        
        assert pipeline.tfidf_params['max_features'] == 5000
        assert pipeline.classifier_params['C'] == 0.1
    
    def test_repr_unfitted(self):
        """Test string representation when unfitted."""
        pipeline = LicenseClassifierPipeline()
        
        repr_str = repr(pipeline)
        
        assert 'unfitted' in repr_str
        assert 'classes=0' in repr_str


class TestPipelineFit:
    """Test pipeline fitting."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        texts = [
            "MIT License\n\nPermission is hereby granted, free of charge",
            "Permission is hereby granted under MIT terms",
            "The MIT License grants permission to use",
            "Apache License, Version 2.0\n\nLicensed under the Apache License",
            "Licensed under Apache 2.0 with attribution",
            "Apache Software Foundation License Version 2.0",
            "GNU General Public License version 3\n\nThis program is free software",
            "GPL v3 License\n\nYou may redistribute under GPL terms",
            "General Public License version 3 or later",
        ]
        labels = [
            'MIT', 'MIT', 'MIT',
            'Apache-2.0', 'Apache-2.0', 'Apache-2.0',
            'GPL-3.0-only', 'GPL-3.0-only', 'GPL-3.0-only',
        ]
        return texts, labels
    
    def test_fit_basic(self, sample_data):
        """Test basic fitting."""
        texts, labels = sample_data
        pipeline = LicenseClassifierPipeline()
        
        pipeline.fit(texts, labels)
        
        assert pipeline.is_fitted == True
        assert len(pipeline.classes_) == 3
        assert 'MIT' in pipeline.classes_
        assert 'Apache-2.0' in pipeline.classes_
        assert 'GPL-3.0-only' in pipeline.classes_
    
    def test_fit_returns_self(self, sample_data):
        """Test that fit returns self for chaining."""
        texts, labels = sample_data
        pipeline = LicenseClassifierPipeline()
        
        result = pipeline.fit(texts, labels)
        
        assert result is pipeline
    
    def test_repr_fitted(self, sample_data):
        """Test string representation after fitting."""
        texts, labels = sample_data
        pipeline = LicenseClassifierPipeline()
        pipeline.fit(texts, labels)
        
        repr_str = repr(pipeline)
        
        assert 'fitted' in repr_str
        assert 'classes=3' in repr_str


class TestPipelinePredict:
    """Test pipeline prediction methods."""
    
    @pytest.fixture
    def fitted_pipeline(self):
        """Create and fit a pipeline."""
        texts = [
            "MIT License\n\nPermission is hereby granted, free of charge",
            "Permission is hereby granted under MIT terms",
            "The MIT License grants permission to use",
            "Apache License, Version 2.0\n\nLicensed under the Apache License",
            "Licensed under Apache 2.0 with attribution",
            "Apache Software Foundation License Version 2.0",
            "GNU General Public License version 3\n\nThis program is free software",
            "GPL v3 License\n\nYou may redistribute under GPL terms",
            "General Public License version 3 or later",
        ]
        labels = [
            'MIT', 'MIT', 'MIT',
            'Apache-2.0', 'Apache-2.0', 'Apache-2.0',
            'GPL-3.0-only', 'GPL-3.0-only', 'GPL-3.0-only',
        ]
        
        pipeline = LicenseClassifierPipeline()
        pipeline.fit(texts, labels)
        return pipeline
    
    def test_predict_single(self, fitted_pipeline):
        """Test predicting single text."""
        result = fitted_pipeline.predict("MIT License permission is hereby granted")
        
        assert isinstance(result, PredictionResult)
        assert result.spdx_id in ['MIT', 'Apache-2.0', 'GPL-3.0-only']
        assert 0.0 <= result.confidence <= 1.0
    
    def test_predict_multiple(self, fitted_pipeline):
        """Test predicting multiple texts."""
        texts = [
            "MIT License permission granted",
            "Apache License Version 2.0",
        ]
        
        results = fitted_pipeline.predict(texts)
        
        assert isinstance(results, list)
        assert len(results) == 2
        assert all(isinstance(r, PredictionResult) for r in results)
    
    def test_predict_unfitted_raises(self):
        """Test that predict raises error on unfitted pipeline."""
        pipeline = LicenseClassifierPipeline()
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            pipeline.predict("some text")
    
    def test_predict_proba_single(self, fitted_pipeline):
        """Test probability prediction for single text."""
        proba = fitted_pipeline.predict_proba("MIT License text")
        
        assert isinstance(proba, dict)
        assert len(proba) == 3
        assert all(0.0 <= p <= 1.0 for p in proba.values())
        assert abs(sum(proba.values()) - 1.0) < 0.001  # Sums to 1
    
    def test_predict_proba_multiple(self, fitted_pipeline):
        """Test probability prediction for multiple texts."""
        texts = ["MIT text", "Apache text"]
        
        probas = fitted_pipeline.predict_proba(texts)
        
        assert isinstance(probas, list)
        assert len(probas) == 2
        assert all(isinstance(p, dict) for p in probas)
    
    def test_predict_top_k(self, fitted_pipeline):
        """Test top-k prediction."""
        result = fitted_pipeline.predict_top_k("MIT License", k=3)
        
        assert isinstance(result, PredictionResult)
        assert result.top_k is not None
        assert len(result.top_k) == 3
        assert result.probabilities is not None
        
        # Top-k should be sorted by probability
        probs = [p for _, p in result.top_k]
        assert probs == sorted(probs, reverse=True)
    
    def test_predict_top_k_multiple(self, fitted_pipeline):
        """Test top-k for multiple texts."""
        texts = ["MIT License", "Apache License"]
        
        results = fitted_pipeline.predict_top_k(texts, k=2)
        
        assert isinstance(results, list)
        assert len(results) == 2
        assert all(r.top_k is not None for r in results)
        assert all(len(r.top_k) == 2 for r in results)


class TestPipelinePersistence:
    """Test save and load functionality."""
    
    @pytest.fixture
    def fitted_pipeline(self):
        """Create and fit a pipeline."""
        texts = [
            "MIT License\n\nPermission is hereby granted",
            "MIT permission to use software",
            "Apache License, Version 2.0",
            "Apache 2.0 License terms",
            "GNU GPL version 3",
            "GPL v3 free software",
        ]
        labels = ['MIT', 'MIT', 'Apache-2.0', 'Apache-2.0', 'GPL-3.0-only', 'GPL-3.0-only']
        
        pipeline = LicenseClassifierPipeline()
        pipeline.fit(texts, labels)
        return pipeline
    
    def test_save_creates_files(self, fitted_pipeline):
        """Test that save creates expected files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            
            fitted_pipeline.save(model_dir)
            
            assert (model_dir / "pipeline.joblib").exists()
            assert (model_dir / "classes.json").exists()
            assert (model_dir / "config.json").exists()
    
    def test_save_unfitted_raises(self):
        """Test that saving unfitted pipeline raises error."""
        pipeline = LicenseClassifierPipeline()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(RuntimeError, match="Cannot save unfitted"):
                pipeline.save(Path(tmpdir))
    
    def test_load_restores_pipeline(self, fitted_pipeline):
        """Test that load restores pipeline correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            fitted_pipeline.save(model_dir)
            
            # Load
            loaded = LicenseClassifierPipeline.load(model_dir)
            
            assert loaded.is_fitted == True
            assert len(loaded.classes_) == 3
            assert list(loaded.classes_) == list(fitted_pipeline.classes_)
    
    def test_loaded_pipeline_predicts(self, fitted_pipeline):
        """Test that loaded pipeline can predict."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            fitted_pipeline.save(model_dir)
            
            # Load and predict
            loaded = LicenseClassifierPipeline.load(model_dir)
            result = loaded.predict("MIT License permission granted")
            
            assert isinstance(result, PredictionResult)
            assert result.spdx_id in loaded.classes_
    
    def test_load_nonexistent_raises(self):
        """Test that loading from nonexistent path raises error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_path = Path(tmpdir) / "nonexistent"
            
            with pytest.raises(FileNotFoundError):
                LicenseClassifierPipeline.load(fake_path)
    
    def test_save_load_preserves_predictions(self, fitted_pipeline):
        """Test that predictions are identical before and after save/load."""
        test_text = "MIT License permission granted to use software"
        
        # Predict before save
        result_before = fitted_pipeline.predict_proba(test_text)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / "model"
            fitted_pipeline.save(model_dir)
            
            # Load and predict
            loaded = LicenseClassifierPipeline.load(model_dir)
            result_after = loaded.predict_proba(test_text)
        
        # Compare probabilities
        for key in result_before:
            assert abs(result_before[key] - result_after[key]) < 0.001


class TestPipelineHelpers:
    """Test helper methods."""
    
    @pytest.fixture
    def fitted_pipeline(self):
        """Create and fit a pipeline with sufficient training data."""
        texts = [
            "MIT License permission is hereby granted free of charge",
            "MIT License permission is hereby granted to any person",
            "Apache License Version 2.0 Licensed under the Apache License",
            "Apache License Version 2.0 you may not use this file except",
            "GPL License General Public License version 3 or later",
            "GPL License General Public License free software",
        ]
        labels = ['MIT', 'MIT', 'Apache-2.0', 'Apache-2.0', 'GPL-3.0-only', 'GPL-3.0-only']
        
        pipeline = LicenseClassifierPipeline(
            tfidf_params={'max_features': 100, 'min_df': 1},
        )
        pipeline.fit(texts, labels)
        return pipeline
    
    def test_get_params(self, fitted_pipeline):
        """Test getting parameters."""
        params = fitted_pipeline.get_params()
        
        assert 'tfidf_params' in params
        assert 'classifier_params' in params
        assert 'pipeline_params' in params
    
    def test_get_feature_names(self, fitted_pipeline):
        """Test getting feature names."""
        features = fitted_pipeline.get_feature_names()
        
        assert isinstance(features, list)
        assert len(features) > 0
        assert all(isinstance(f, str) for f in features)
    
    def test_get_feature_names_unfitted_raises(self):
        """Test that get_feature_names raises when unfitted."""
        pipeline = LicenseClassifierPipeline()
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            pipeline.get_feature_names()


class TestSklearnCompatibility:
    """Test sklearn API compatibility."""
    
    def test_pipeline_follows_sklearn_conventions(self):
        """Test that pipeline follows sklearn patterns."""
        pipeline = LicenseClassifierPipeline()
        
        # Has expected methods
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'predict')
        assert hasattr(pipeline, 'predict_proba')
        assert hasattr(pipeline, 'get_params')
    
    def test_internal_pipeline_is_sklearn(self):
        """Test that internal pipeline is sklearn Pipeline."""
        from sklearn.pipeline import Pipeline
        
        classifier = LicenseClassifierPipeline()
        
        assert isinstance(classifier.pipeline, Pipeline)
        assert 'tfidf' in classifier.pipeline.named_steps
        assert 'clf' in classifier.pipeline.named_steps
