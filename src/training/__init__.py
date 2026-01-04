"""
Training modules for SPDX license classifier.

This package contains:
- Model training scripts
- Hyperparameter optimization
"""

from src.training.hyperopt import (
    SearchResult,
    HyperparameterSearcher,
    get_default_search_space,
    create_pipeline_for_search,
    create_cv_splitter,
    run_hyperparameter_search,
)

from src.training.train import (
    load_data,
    compute_metrics,
    generate_classification_report,
    train_with_hyperopt,
    train_with_defaults,
    save_training_artifacts,
)

__all__ = [
    # Hyperopt
    'SearchResult',
    'HyperparameterSearcher',
    'get_default_search_space',
    'create_pipeline_for_search',
    'create_cv_splitter',
    'run_hyperparameter_search',
    # Training
    'load_data',
    'compute_metrics',
    'generate_classification_report',
    'train_with_hyperopt',
    'train_with_defaults',
    'save_training_artifacts',
]
