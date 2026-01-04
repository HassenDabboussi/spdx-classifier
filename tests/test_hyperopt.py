"""
Unit tests for hyperparameter optimization module.

Tests cover:
- Search space configuration
- CV splitter creation
- Pipeline creation for search
- HyperparameterSearcher class
- SearchResult dataclass
- Result persistence
"""
import json
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.training.hyperopt import (
    SearchResult,
    HyperparameterSearcher,
    get_default_search_space,
    create_pipeline_for_search,
    create_cv_splitter,
    run_hyperparameter_search,
)
from src.config import (
    HYPERPARAMETER_SEARCH_SPACE,
    CV_FOLDS,
    RANDOM_SEED,
    SCORING_METRIC,
)


class TestSearchSpace:
    """Test search space configuration."""
    
    def test_get_default_search_space(self):
        """Test that default search space matches config."""
        space = get_default_search_space()
        assert space == HYPERPARAMETER_SEARCH_SPACE
    
    def test_search_space_contains_tfidf_params(self):
        """Test that search space includes TF-IDF parameters."""
        space = get_default_search_space()
        assert 'tfidf__max_features' in space
        assert 'tfidf__ngram_range' in space
        assert 'tfidf__min_df' in space
        assert 'tfidf__max_df' in space
    
    def test_search_space_contains_clf_params(self):
        """Test that search space includes classifier parameters."""
        space = get_default_search_space()
        assert 'clf__C' in space
        assert 'clf__class_weight' in space
    
    def test_search_space_values_are_lists(self):
        """Test that all search space values are lists."""
        space = get_default_search_space()
        for key, values in space.items():
            assert isinstance(values, list), f"{key} should be a list"
            assert len(values) > 0, f"{key} should not be empty"


class TestCVSplitter:
    """Test cross-validation splitter creation."""
    
    def test_create_cv_splitter_default(self):
        """Test creating CV splitter with defaults."""
        cv = create_cv_splitter()
        assert isinstance(cv, StratifiedKFold)
        assert cv.n_splits == CV_FOLDS
    
    def test_create_cv_splitter_custom_folds(self):
        """Test creating CV splitter with custom folds."""
        cv = create_cv_splitter(n_splits=3)
        assert cv.n_splits == 3
    
    def test_create_cv_splitter_reproducible(self):
        """Test that CV splitter is reproducible with seed."""
        cv1 = create_cv_splitter(random_state=42)
        cv2 = create_cv_splitter(random_state=42)
        
        X = list(range(100))
        y = [i % 5 for i in range(100)]
        
        splits1 = list(cv1.split(X, y))
        splits2 = list(cv2.split(X, y))
        
        for (train1, test1), (train2, test2) in zip(splits1, splits2):
            np.testing.assert_array_equal(train1, train2)
            np.testing.assert_array_equal(test1, test2)


class TestPipelineForSearch:
    """Test pipeline creation for hyperparameter search."""
    
    def test_create_pipeline_for_search(self):
        """Test that pipeline has correct structure."""
        pipeline = create_pipeline_for_search()
        assert isinstance(pipeline, Pipeline)
        assert 'tfidf' in pipeline.named_steps
        assert 'clf' in pipeline.named_steps
    
    def test_pipeline_accepts_search_params(self):
        """Test that pipeline accepts search space parameters."""
        pipeline = create_pipeline_for_search()
        space = get_default_search_space()
        
        # Should not raise
        for param in space.keys():
            assert pipeline.get_params().get(param) is not None or param in pipeline.get_params()


class TestSearchResult:
    """Test SearchResult dataclass."""
    
    def test_search_result_creation(self):
        """Test creating SearchResult."""
        result = SearchResult(
            best_params={'clf__C': 1.0},
            best_score=0.85,
            cv_results=[{'rank': 1, 'params': {'clf__C': 1.0}, 'mean_test_score': 0.85}],
            n_iterations=10,
            search_time_seconds=5.5,
        )
        assert result.best_score == 0.85
        assert result.best_params == {'clf__C': 1.0}
    
    def test_search_result_to_dict(self):
        """Test converting SearchResult to dict."""
        result = SearchResult(
            best_params={'clf__C': 1.0},
            best_score=0.85,
            cv_results=[],
            n_iterations=10,
            search_time_seconds=5.5,
        )
        d = result.to_dict()
        assert isinstance(d, dict)
        assert d['best_score'] == 0.85
        assert 'timestamp' in d
    
    def test_search_result_save_load(self):
        """Test saving and loading SearchResult."""
        result = SearchResult(
            best_params={'clf__C': 1.0, 'tfidf__ngram_range': (1, 2)},
            best_score=0.85,
            cv_results=[{'rank': 1, 'params': {'clf__C': 1.0}}],
            n_iterations=10,
            search_time_seconds=5.5,
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "results.json"
            result.save(filepath)
            
            assert filepath.exists()
            
            loaded = SearchResult.load(filepath)
            assert loaded.best_score == result.best_score
            assert loaded.n_iterations == result.n_iterations


class TestHyperparameterSearcher:
    """Test HyperparameterSearcher class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        # Need enough samples for 3-fold CV (at least 3 per class)
        texts = [
            "MIT License Permission is hereby granted free of charge",
            "MIT License freely available to use",
            "MIT License open source permission",
            "MIT License grant rights to copy",
            "Apache License Version 2.0",
            "Apache License you may not use this file",
            "Apache Software License version 2",
            "Apache License distributed on AS IS basis",
            "GNU General Public License version 3",
            "GPL v3 free software license",
            "GNU GPL terms and conditions",
            "General Public License copyleft",
        ]
        labels = ['MIT', 'MIT', 'MIT', 'MIT',
                  'Apache-2.0', 'Apache-2.0', 'Apache-2.0', 'Apache-2.0',
                  'GPL-3.0', 'GPL-3.0', 'GPL-3.0', 'GPL-3.0']
        return texts, labels
    
    @pytest.fixture
    def small_search_space(self):
        """Create small search space for fast testing."""
        return {
            'tfidf__max_features': [100, 200],
            'tfidf__ngram_range': [(1, 1), (1, 2)],
            'clf__C': [0.1, 1.0],
        }
    
    def test_searcher_initialization_defaults(self):
        """Test searcher initialization with defaults."""
        searcher = HyperparameterSearcher()
        assert searcher.search_space == HYPERPARAMETER_SEARCH_SPACE
        assert searcher.scoring == SCORING_METRIC
        assert searcher.random_state == RANDOM_SEED
    
    def test_searcher_initialization_custom(self):
        """Test searcher initialization with custom params."""
        custom_space = {'clf__C': [0.1, 1.0]}
        searcher = HyperparameterSearcher(
            search_space=custom_space,
            n_iterations=5,
            cv_folds=3,
            scoring='accuracy',
        )
        assert searcher.search_space == custom_space
        assert searcher.n_iterations == 5
        assert searcher.cv_folds == 3
        assert searcher.scoring == 'accuracy'
    
    def test_searcher_not_fitted_raises(self):
        """Test that accessing results before fit raises error."""
        searcher = HyperparameterSearcher()
        
        with pytest.raises(RuntimeError, match="not been run"):
            _ = searcher.best_params
        
        with pytest.raises(RuntimeError, match="not been run"):
            _ = searcher.best_score
        
        with pytest.raises(RuntimeError, match="not been run"):
            _ = searcher.best_estimator
    
    def test_searcher_search_runs(self, sample_data, small_search_space):
        """Test that search runs and returns results."""
        texts, labels = sample_data
        
        searcher = HyperparameterSearcher(
            search_space=small_search_space,
            n_iterations=2,
            cv_folds=3,
            verbose=0,
        )
        
        result = searcher.search(texts, labels)
        
        assert isinstance(result, SearchResult)
        assert result.best_score > 0
        assert len(result.cv_results) == 2  # n_iterations
    
    def test_searcher_best_params_accessible(self, sample_data, small_search_space):
        """Test that best params are accessible after search."""
        texts, labels = sample_data
        
        searcher = HyperparameterSearcher(
            search_space=small_search_space,
            n_iterations=2,
            cv_folds=3,
            verbose=0,
        )
        searcher.search(texts, labels)
        
        assert isinstance(searcher.best_params, dict)
        assert 'clf__C' in searcher.best_params
        assert isinstance(searcher.best_score, float)
    
    def test_searcher_best_estimator_fitted(self, sample_data, small_search_space):
        """Test that best estimator is fitted and can predict."""
        texts, labels = sample_data
        
        searcher = HyperparameterSearcher(
            search_space=small_search_space,
            n_iterations=2,
            cv_folds=3,
            verbose=0,
        )
        searcher.search(texts, labels)
        
        estimator = searcher.best_estimator
        assert isinstance(estimator, Pipeline)
        
        # Should be able to predict
        pred = estimator.predict(["MIT License test"])
        assert pred[0] in ['MIT', 'Apache-2.0', 'GPL-3.0']
    
    def test_searcher_get_top_k_params(self, sample_data, small_search_space):
        """Test getting top-k parameter combinations."""
        texts, labels = sample_data
        
        searcher = HyperparameterSearcher(
            search_space=small_search_space,
            n_iterations=4,
            cv_folds=3,
            verbose=0,
        )
        searcher.search(texts, labels)
        
        top_k = searcher.get_top_k_params(k=2)
        assert len(top_k) == 2
        assert 'params' in top_k[0]
        assert 'score' in top_k[0]
        # First should have highest score
        assert top_k[0]['score'] >= top_k[1]['score']
    
    def test_searcher_reproducible(self, sample_data, small_search_space):
        """Test that search is reproducible with same seed."""
        texts, labels = sample_data
        
        searcher1 = HyperparameterSearcher(
            search_space=small_search_space,
            n_iterations=2,
            cv_folds=3,
            random_state=42,
            verbose=0,
        )
        result1 = searcher1.search(texts, labels)
        
        searcher2 = HyperparameterSearcher(
            search_space=small_search_space,
            n_iterations=2,
            cv_folds=3,
            random_state=42,
            verbose=0,
        )
        result2 = searcher2.search(texts, labels)
        
        assert result1.best_params == result2.best_params
        assert abs(result1.best_score - result2.best_score) < 0.001


class TestRunHyperparameterSearch:
    """Test convenience function."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        texts = [
            "MIT License Permission is hereby granted",
            "MIT License freely available",
            "MIT open source",
            "MIT grant rights",
            "Apache License Version 2.0",
            "Apache Software License",
            "Apache distributed",
            "Apache AS IS",
            "GNU GPL version 3",
            "GPL copyleft",
            "GPL terms",
            "GPL free",
        ]
        labels = ['MIT', 'MIT', 'MIT', 'MIT',
                  'Apache-2.0', 'Apache-2.0', 'Apache-2.0', 'Apache-2.0',
                  'GPL-3.0', 'GPL-3.0', 'GPL-3.0', 'GPL-3.0']
        return texts, labels
    
    def test_run_hyperparameter_search_returns_tuple(self, sample_data):
        """Test that function returns best params and result."""
        texts, labels = sample_data
        
        small_space = {'clf__C': [0.1, 1.0]}
        
        best_params, result = run_hyperparameter_search(
            texts, labels,
            search_space=small_space,
            n_iterations=2,
            cv_folds=3,
            save_results=False,
        )
        
        assert isinstance(best_params, dict)
        assert isinstance(result, SearchResult)
    
    def test_run_hyperparameter_search_saves_results(self, sample_data):
        """Test that results are saved when requested."""
        texts, labels = sample_data
        
        small_space = {'clf__C': [0.1, 1.0]}
        
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = Path(tmpdir) / "results.json"
            
            best_params, result = run_hyperparameter_search(
                texts, labels,
                search_space=small_space,
                n_iterations=2,
                cv_folds=3,
                save_results=True,
                results_path=results_path,
            )
            
            assert results_path.exists()
            
            with open(results_path) as f:
                saved = json.load(f)
            assert saved['best_score'] == result.best_score
