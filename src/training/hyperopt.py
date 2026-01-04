"""
Hyperparameter Optimization for SPDX License Classifier.

This module provides infrastructure for hyperparameter search using
scikit-learn's RandomizedSearchCV with stratified cross-validation.
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict

import numpy as np
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import (
    HYPERPARAMETER_SEARCH_SPACE,
    RANDOM_SEARCH_ITERATIONS,
    CV_FOLDS,
    SCORING_METRIC,
    RANDOM_SEED,
    REPORTS_DIR,
)
from src.models.ml_pipeline import create_vectorizer, create_classifier

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """
    Result of a hyperparameter search.
    
    Attributes:
        best_params: Best hyperparameters found
        best_score: Best cross-validation score
        cv_results: Full cross-validation results summary
        n_iterations: Number of search iterations
        search_time_seconds: Total search time
        timestamp: When the search was run
    """
    best_params: Dict[str, Any]
    best_score: float
    cv_results: List[Dict[str, Any]]
    n_iterations: int
    search_time_seconds: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    def save(self, filepath: Union[str, Path]) -> None:
        """Save results to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        logger.info(f"Search results saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'SearchResult':
        """Load results from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        return cls(**data)


def get_default_search_space() -> Dict[str, List[Any]]:
    """
    Get the default hyperparameter search space.
    
    Returns:
        Dictionary mapping parameter names to lists of values to try.
        Parameter names use sklearn Pipeline naming convention:
        - 'tfidf__param' for TfidfVectorizer parameters
        - 'clf__param' for LogisticRegression parameters
    """
    return HYPERPARAMETER_SEARCH_SPACE.copy()


def create_pipeline_for_search() -> Pipeline:
    """
    Create a fresh sklearn Pipeline for hyperparameter search.
    
    Returns:
        Pipeline with TfidfVectorizer and LogisticRegression,
        using named steps 'tfidf' and 'clf'.
    """
    return Pipeline([
        ('tfidf', create_vectorizer()),
        ('clf', create_classifier()),
    ])


def create_cv_splitter(
    n_splits: int = CV_FOLDS,
    shuffle: bool = True,
    random_state: int = RANDOM_SEED
) -> StratifiedKFold:
    """
    Create stratified cross-validation splitter.
    
    Args:
        n_splits: Number of folds
        shuffle: Whether to shuffle before splitting
        random_state: Random seed for reproducibility
        
    Returns:
        Configured StratifiedKFold splitter
    """
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state
    )


class HyperparameterSearcher:
    """
    Hyperparameter optimization using RandomizedSearchCV.
    
    Wraps sklearn's RandomizedSearchCV with convenient methods for
    searching, extracting results, and saving search history.
    
    Attributes:
        search_space: Dictionary of parameter distributions
        n_iterations: Number of random parameter combinations to try
        cv_folds: Number of cross-validation folds
        scoring: Scoring metric for optimization
        random_state: Random seed for reproducibility
    """
    
    def __init__(
        self,
        search_space: Optional[Dict[str, List[Any]]] = None,
        n_iterations: int = RANDOM_SEARCH_ITERATIONS,
        cv_folds: int = CV_FOLDS,
        scoring: str = SCORING_METRIC,
        random_state: int = RANDOM_SEED,
        n_jobs: int = -1,
        verbose: int = 1
    ):
        """
        Initialize hyperparameter searcher.
        
        Args:
            search_space: Parameter distributions (default from config)
            n_iterations: Number of iterations for RandomizedSearchCV
            cv_folds: Number of CV folds
            scoring: Scoring metric (e.g., 'f1_macro', 'accuracy')
            random_state: Random seed
            n_jobs: Number of parallel jobs (-1 for all cores)
            verbose: Verbosity level
        """
        self.search_space = search_space or get_default_search_space()
        self.n_iterations = n_iterations
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        
        self._search_cv: Optional[RandomizedSearchCV] = None
        self._is_fitted: bool = False
        
        logger.debug(
            f"HyperparameterSearcher initialized: "
            f"n_iter={n_iterations}, cv={cv_folds}, scoring={scoring}"
        )
    
    def search(
        self,
        X: List[str],
        y: List[str],
        pipeline: Optional[Pipeline] = None
    ) -> SearchResult:
        """
        Run hyperparameter search.
        
        Args:
            X: Training texts
            y: Training labels
            pipeline: Pipeline to optimize (default creates new)
            
        Returns:
            SearchResult with best parameters and all trial results
        """
        import time
        
        if pipeline is None:
            pipeline = create_pipeline_for_search()
        
        cv_splitter = create_cv_splitter(
            n_splits=self.cv_folds,
            random_state=self.random_state
        )
        
        # Create RandomizedSearchCV
        self._search_cv = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=self.search_space,
            n_iter=self.n_iterations,
            cv=cv_splitter,
            scoring=self.scoring,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            return_train_score=True,
            refit=True,  # Refit best model on all data
        )
        
        logger.info(
            f"Starting hyperparameter search: "
            f"{self.n_iterations} iterations, {self.cv_folds}-fold CV"
        )
        
        start_time = time.time()
        self._search_cv.fit(X, y)
        search_time = time.time() - start_time
        
        self._is_fitted = True
        
        # Extract results
        result = self._build_search_result(search_time)
        
        logger.info(
            f"Search complete in {search_time:.1f}s. "
            f"Best {self.scoring}: {result.best_score:.4f}"
        )
        
        return result
    
    def _build_search_result(self, search_time: float) -> SearchResult:
        """Build SearchResult from fitted RandomizedSearchCV."""
        if not self._is_fitted or self._search_cv is None:
            raise RuntimeError("Search has not been run yet")
        
        cv_results = self._search_cv.cv_results_
        
        # Build list of all trials
        trials = []
        for i in range(len(cv_results['params'])):
            trial = {
                'rank': int(cv_results['rank_test_score'][i]),
                'params': cv_results['params'][i],
                'mean_test_score': float(cv_results['mean_test_score'][i]),
                'std_test_score': float(cv_results['std_test_score'][i]),
                'mean_train_score': float(cv_results['mean_train_score'][i]),
                'std_train_score': float(cv_results['std_train_score'][i]),
                'mean_fit_time': float(cv_results['mean_fit_time'][i]),
            }
            trials.append(trial)
        
        # Sort by rank
        trials.sort(key=lambda x: x['rank'])
        
        return SearchResult(
            best_params=self._search_cv.best_params_,
            best_score=float(self._search_cv.best_score_),
            cv_results=trials,
            n_iterations=self.n_iterations,
            search_time_seconds=search_time,
        )
    
    @property
    def best_params(self) -> Dict[str, Any]:
        """Get best parameters found."""
        if not self._is_fitted or self._search_cv is None:
            raise RuntimeError("Search has not been run yet")
        return self._search_cv.best_params_
    
    @property
    def best_score(self) -> float:
        """Get best cross-validation score."""
        if not self._is_fitted or self._search_cv is None:
            raise RuntimeError("Search has not been run yet")
        return self._search_cv.best_score_
    
    @property
    def best_estimator(self) -> Pipeline:
        """Get the best estimator (refitted on all data)."""
        if not self._is_fitted or self._search_cv is None:
            raise RuntimeError("Search has not been run yet")
        return self._search_cv.best_estimator_
    
    def get_top_k_params(self, k: int = 5) -> List[Dict[str, Any]]:
        """
        Get top-k parameter combinations by score.
        
        Args:
            k: Number of top combinations to return
            
        Returns:
            List of dicts with 'params' and 'score' keys
        """
        if not self._is_fitted or self._search_cv is None:
            raise RuntimeError("Search has not been run yet")
        
        cv_results = self._search_cv.cv_results_
        indices = np.argsort(cv_results['rank_test_score'])[:k]
        
        top_k = []
        for i in indices:
            top_k.append({
                'params': cv_results['params'][i],
                'score': float(cv_results['mean_test_score'][i]),
                'std': float(cv_results['std_test_score'][i]),
            })
        
        return top_k


def run_hyperparameter_search(
    X_train: List[str],
    y_train: List[str],
    search_space: Optional[Dict[str, List[Any]]] = None,
    n_iterations: int = RANDOM_SEARCH_ITERATIONS,
    cv_folds: int = CV_FOLDS,
    scoring: str = SCORING_METRIC,
    save_results: bool = True,
    results_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], SearchResult]:
    """
    Convenience function to run hyperparameter search.
    
    Args:
        X_train: Training texts
        y_train: Training labels
        search_space: Parameter distributions (default from config)
        n_iterations: Number of iterations
        cv_folds: Number of CV folds
        scoring: Scoring metric
        save_results: Whether to save results to file
        results_path: Path to save results (default: reports/hyperopt_results.json)
        
    Returns:
        Tuple of (best_params dict, SearchResult object)
    """
    searcher = HyperparameterSearcher(
        search_space=search_space,
        n_iterations=n_iterations,
        cv_folds=cv_folds,
        scoring=scoring,
    )
    
    result = searcher.search(X_train, y_train)
    
    if save_results:
        if results_path is None:
            results_path = REPORTS_DIR / "hyperopt_results.json"
        result.save(results_path)
    
    return searcher.best_params, result
