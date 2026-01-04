"""
Training modules for SPDX license classifier.

This package contains:
- Model training scripts
- Hyperparameter optimization

Note: train.py functions are not re-exported here to avoid
RuntimeWarning when running `python -m src.training.train`.
Import directly from src.training.train if needed.
"""

from src.training.hyperopt import (
    SearchResult,
    HyperparameterSearcher,
    get_default_search_space,
    create_pipeline_for_search,
    create_cv_splitter,
    run_hyperparameter_search,
)

__all__ = [
    # Hyperopt
    'SearchResult',
    'HyperparameterSearcher',
    'get_default_search_space',
    'create_pipeline_for_search',
    'create_cv_splitter',
    'run_hyperparameter_search',
]
