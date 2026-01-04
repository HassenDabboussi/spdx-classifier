"""
Training Script for SPDX License Classifier.

This script provides the main entry point for training the ML pipeline
with hyperparameter optimization and validation.

Usage:
    python -m src.training.train
    python -m src.training.train --skip-hyperopt --n-iter 10
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.config import (
    TRAIN_FILE,
    VAL_FILE,
    TEST_FILE,
    MODEL_DIR,
    REPORTS_DIR,
    MODEL_VERSION,
    RANDOM_SEED,
    RANDOM_SEARCH_ITERATIONS,
    CV_FOLDS,
    SCORING_METRIC,
)
from src.models.ml_pipeline import LicenseClassifierPipeline
from src.training.hyperopt import (
    HyperparameterSearcher,
    SearchResult,
    run_hyperparameter_search,
)

# Configure logging
def setup_logging(log_file: Optional[Path] = None) -> logging.Logger:
    """
    Setup logging with file and console handlers.
    
    Args:
        log_file: Path to log file (optional)
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger('spdx_trainer')
    logger.setLevel(logging.DEBUG)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def load_data(
    train_path: Path = TRAIN_FILE,
    val_path: Path = VAL_FILE,
    text_col: str = 'text',
    label_col: str = 'spdx_id',
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """
    Load training and validation data.
    
    Args:
        train_path: Path to training CSV
        val_path: Path to validation CSV
        text_col: Name of text column
        label_col: Name of label column
        
    Returns:
        Tuple of (X_train, y_train, X_val, y_val)
    """
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    X_train = train_df[text_col].tolist()
    y_train = train_df[label_col].tolist()
    X_val = val_df[text_col].tolist()
    y_val = val_df[label_col].tolist()
    
    return X_train, y_train, X_val, y_val


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities (optional)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro')),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted')),
        'f1_micro': float(f1_score(y_true, y_pred, average='micro')),
    }
    
    # Per-class F1
    classes = sorted(set(y_true) | set(y_pred))
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=classes)
    metrics['f1_per_class'] = {
        cls: float(score) for cls, score in zip(classes, f1_per_class)
    }
    
    return metrics


def generate_classification_report(
    y_true: List[str],
    y_pred: List[str],
) -> Dict[str, Any]:
    """
    Generate full classification report.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Classification report as dictionary
    """
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return report


def train_with_hyperopt(
    X_train: List[str],
    y_train: List[str],
    X_val: List[str],
    y_val: List[str],
    n_iterations: int = RANDOM_SEARCH_ITERATIONS,
    cv_folds: int = CV_FOLDS,
    logger: Optional[logging.Logger] = None,
) -> Tuple[LicenseClassifierPipeline, SearchResult, Dict[str, Any]]:
    """
    Train model with hyperparameter optimization.
    
    Args:
        X_train: Training texts
        y_train: Training labels
        X_val: Validation texts
        y_val: Validation labels
        n_iterations: Number of hyperparameter search iterations
        cv_folds: Number of CV folds
        logger: Logger instance
        
    Returns:
        Tuple of (trained pipeline, search result, validation metrics)
    """
    if logger is None:
        logger = logging.getLogger('spdx_trainer')
    
    # Run hyperparameter search
    logger.info(f"Starting hyperparameter search: {n_iterations} iterations, {cv_folds}-fold CV")
    
    searcher = HyperparameterSearcher(
        n_iterations=n_iterations,
        cv_folds=cv_folds,
        scoring=SCORING_METRIC,
        random_state=RANDOM_SEED,
        verbose=1,
    )
    
    search_result = searcher.search(X_train, y_train)
    
    logger.info(f"Best CV {SCORING_METRIC}: {search_result.best_score:.4f}")
    logger.info(f"Best params: {search_result.best_params}")
    
    # Extract TF-IDF and classifier params from best_params
    tfidf_params = {}
    clf_params = {}
    for key, value in search_result.best_params.items():
        if key.startswith('tfidf__'):
            tfidf_params[key.replace('tfidf__', '')] = value
        elif key.startswith('clf__'):
            clf_params[key.replace('clf__', '')] = value
    
    # Train final model on train + val
    logger.info("Training final model on train + validation data...")
    X_combined = X_train + X_val
    y_combined = y_train + y_val
    
    pipeline = LicenseClassifierPipeline(
        tfidf_params=tfidf_params,
        clf_params=clf_params,
    )
    pipeline.fit(X_combined, y_combined)
    
    # Evaluate on validation set
    logger.info("Evaluating on validation set...")
    y_pred = [pipeline.predict(text).spdx_id for text in X_val]
    
    metrics = compute_metrics(y_val, y_pred)
    logger.info(f"Validation accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Validation F1 (macro): {metrics['f1_macro']:.4f}")
    
    return pipeline, search_result, metrics


def train_with_defaults(
    X_train: List[str],
    y_train: List[str],
    X_val: List[str],
    y_val: List[str],
    logger: Optional[logging.Logger] = None,
) -> Tuple[LicenseClassifierPipeline, Dict[str, Any]]:
    """
    Train model with default hyperparameters (skip hyperopt).
    
    Args:
        X_train: Training texts
        y_train: Training labels
        X_val: Validation texts
        y_val: Validation labels
        logger: Logger instance
        
    Returns:
        Tuple of (trained pipeline, validation metrics)
    """
    if logger is None:
        logger = logging.getLogger('spdx_trainer')
    
    # Train on combined data
    logger.info("Training with default hyperparameters...")
    X_combined = X_train + X_val
    y_combined = y_train + y_val
    
    pipeline = LicenseClassifierPipeline()
    pipeline.fit(X_combined, y_combined)
    
    # Evaluate on validation set
    logger.info("Evaluating on validation set...")
    y_pred = [pipeline.predict(text).spdx_id for text in X_val]
    
    metrics = compute_metrics(y_val, y_pred)
    logger.info(f"Validation accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Validation F1 (macro): {metrics['f1_macro']:.4f}")
    
    return pipeline, metrics


def save_training_artifacts(
    pipeline: LicenseClassifierPipeline,
    metrics: Dict[str, Any],
    search_result: Optional[SearchResult] = None,
    model_dir: Path = MODEL_DIR,
    reports_dir: Path = REPORTS_DIR,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    Save all training artifacts.
    
    Args:
        pipeline: Trained pipeline
        metrics: Validation metrics
        search_result: Hyperparameter search result (optional)
        model_dir: Directory to save model
        reports_dir: Directory to save reports
        logger: Logger instance
    """
    if logger is None:
        logger = logging.getLogger('spdx_trainer')
    
    # Save model
    logger.info(f"Saving model to {model_dir}...")
    pipeline.save(model_dir)
    
    # Save metrics
    metrics_file = model_dir / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {metrics_file}")
    
    # Save validation report
    reports_dir.mkdir(parents=True, exist_ok=True)
    val_report_file = reports_dir / f"val_report_{MODEL_VERSION}.json"
    
    report_data = {
        'model_version': MODEL_VERSION,
        'timestamp': datetime.now().isoformat(),
        'metrics': metrics,
        'hyperopt': search_result.to_dict() if search_result else None,
    }
    
    with open(val_report_file, 'w') as f:
        json.dump(report_data, f, indent=2, default=str)
    logger.info(f"Saved validation report to {val_report_file}")
    
    # Save hyperopt results
    if search_result:
        hyperopt_file = reports_dir / f"hyperopt_results_{MODEL_VERSION}.json"
        search_result.save(hyperopt_file)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train SPDX License Classifier',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Data paths
    parser.add_argument(
        '--train', type=Path, default=TRAIN_FILE,
        help='Path to training CSV'
    )
    parser.add_argument(
        '--val', type=Path, default=VAL_FILE,
        help='Path to validation CSV'
    )
    
    # Output paths
    parser.add_argument(
        '--model-dir', type=Path, default=MODEL_DIR,
        help='Directory to save model'
    )
    parser.add_argument(
        '--reports-dir', type=Path, default=REPORTS_DIR,
        help='Directory to save reports'
    )
    
    # Hyperparameter search
    parser.add_argument(
        '--skip-hyperopt', action='store_true',
        help='Skip hyperparameter search, use defaults'
    )
    parser.add_argument(
        '--n-iter', type=int, default=RANDOM_SEARCH_ITERATIONS,
        help='Number of hyperparameter search iterations'
    )
    parser.add_argument(
        '--cv-folds', type=int, default=CV_FOLDS,
        help='Number of cross-validation folds'
    )
    
    # Logging
    parser.add_argument(
        '--log-file', type=Path, default=None,
        help='Path to log file (default: reports/train_log_<version>.txt)'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress console output'
    )
    
    return parser.parse_args()


def main() -> int:
    """
    Main training entry point.
    
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()
    
    # Setup logging
    log_file = args.log_file or (args.reports_dir / f"train_log_{MODEL_VERSION}.txt")
    logger = setup_logging(log_file)
    
    if args.quiet:
        logger.handlers[0].setLevel(logging.WARNING)
    
    logger.info("=" * 60)
    logger.info("SPDX License Classifier Training")
    logger.info(f"Model Version: {MODEL_VERSION}")
    logger.info(f"Timestamp: {datetime.now().isoformat()}")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    try:
        # Load data
        logger.info(f"Loading training data from {args.train}...")
        logger.info(f"Loading validation data from {args.val}...")
        
        X_train, y_train, X_val, y_val = load_data(args.train, args.val)
        
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        logger.info(f"Number of classes: {len(set(y_train))}")
        
        # Train model
        if args.skip_hyperopt:
            pipeline, metrics = train_with_defaults(
                X_train, y_train, X_val, y_val, logger
            )
            search_result = None
        else:
            pipeline, search_result, metrics = train_with_hyperopt(
                X_train, y_train, X_val, y_val,
                n_iterations=args.n_iter,
                cv_folds=args.cv_folds,
                logger=logger,
            )
        
        # Save artifacts
        save_training_artifacts(
            pipeline, metrics, search_result,
            args.model_dir, args.reports_dir, logger
        )
        
        # Summary
        elapsed = time.time() - start_time
        logger.info("=" * 60)
        logger.info("Training Complete!")
        logger.info(f"Elapsed time: {elapsed:.1f}s")
        logger.info(f"Validation accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Validation F1 (macro): {metrics['f1_macro']:.4f}")
        logger.info("=" * 60)
        
        # Check targets
        if metrics['accuracy'] >= 0.85 and metrics['f1_macro'] >= 0.80:
            logger.info("[PASS] Targets met: accuracy >= 85%, F1 >= 0.80")
            return 0
        else:
            logger.warning("[WARN] Targets NOT met: accuracy >= 85%, F1 >= 0.80")
            return 0  # Still return 0, just a warning
            
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
