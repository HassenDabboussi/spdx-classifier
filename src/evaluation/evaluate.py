"""
Evaluation Framework for SPDX License Classifier.

Provides comprehensive evaluation of trained models including:
- Core metrics (accuracy, F1, precision, recall)
- Confidence analysis
- Top-k accuracy
- Structured result output
"""
import argparse
import json
import logging
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

from src.config import (
    TEST_FILE,
    MODELS_DIR,
    REPORTS_DIR,
    MODEL_REPORTS_DIR,
    MODEL_VERSION,
)
from src.models.model_loader import load_model, ModelBundle

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Result Dataclasses
# =============================================================================

@dataclass
class PerClassMetrics:
    """Metrics for a single class."""
    spdx_id: str
    precision: float
    recall: float
    f1: float
    support: int
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfidenceStats:
    """Statistics about prediction confidence."""
    mean: float
    std: float
    min: float
    max: float
    percentile_25: float
    percentile_50: float
    percentile_75: float
    percentile_90: float
    percentile_95: float
    
    @classmethod
    def from_confidences(cls, confidences: np.ndarray) -> 'ConfidenceStats':
        """Create from array of confidence values."""
        return cls(
            mean=float(np.mean(confidences)),
            std=float(np.std(confidences)),
            min=float(np.min(confidences)),
            max=float(np.max(confidences)),
            percentile_25=float(np.percentile(confidences, 25)),
            percentile_50=float(np.percentile(confidences, 50)),
            percentile_75=float(np.percentile(confidences, 75)),
            percentile_90=float(np.percentile(confidences, 90)),
            percentile_95=float(np.percentile(confidences, 95)),
        )
    
    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class AggregateMetrics:
    """Aggregate metrics across all classes."""
    accuracy: float
    top_3_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    micro_f1: float
    
    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class EvaluationResult:
    """Complete evaluation result."""
    model_version: str
    evaluation_date: str
    test_samples: int
    num_classes: int
    
    # Aggregate metrics
    aggregate: AggregateMetrics
    
    # Confidence statistics
    confidence: ConfidenceStats
    
    # Per-class metrics
    per_class: List[PerClassMetrics]
    
    # Target compliance
    targets: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    # Confusion matrix (as list for JSON serialization)
    confusion_matrix: Optional[List[List[int]]] = None
    class_labels: Optional[List[str]] = None
    
    # Unknown predictions
    unknown_count: int = 0
    unknown_rate: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'model_version': self.model_version,
            'evaluation_date': self.evaluation_date,
            'test_samples': self.test_samples,
            'num_classes': self.num_classes,
            'aggregate': self.aggregate.to_dict(),
            'confidence': self.confidence.to_dict(),
            'per_class': [pc.to_dict() for pc in self.per_class],
            'targets': self.targets,
            'confusion_matrix': self.confusion_matrix,
            'class_labels': self.class_labels,
            'unknown_count': self.unknown_count,
            'unknown_rate': self.unknown_rate,
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save evaluation result to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved evaluation result to {path}")


# =============================================================================
# Evaluation Functions
# =============================================================================

def load_test_data(
    test_file: Union[str, Path] = TEST_FILE
) -> pd.DataFrame:
    """
    Load test dataset.
    
    Args:
        test_file: Path to test CSV file
        
    Returns:
        DataFrame with test samples
    """
    test_file = Path(test_file)
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")
    
    df = pd.read_csv(test_file)
    logger.info(f"Loaded {len(df)} test samples from {test_file}")
    
    # Validate required columns
    required_cols = ['text', 'spdx_id']
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return df


def predict_batch(
    model: ModelBundle,
    texts: List[str],
    return_top_k: int = 3,
) -> Tuple[List[str], List[float], List[List[Tuple[str, float]]]]:
    """
    Run predictions on a batch of texts.
    
    Args:
        model: Loaded model bundle
        texts: List of license texts
        return_top_k: Number of top predictions to return
        
    Returns:
        Tuple of (predictions, confidences, top_k_predictions)
    """
    predictions = []
    confidences = []
    top_k_predictions = []
    
    for text in texts:
        # Get prediction
        result = model.predict(text)
        predictions.append(result.spdx_id)
        confidences.append(result.confidence)
        
        # Get top-k (returns list of (spdx_id, confidence) tuples)
        top_k = model.predict_top_k(text, k=return_top_k)
        top_k_predictions.append(top_k)
    
    return predictions, confidences, top_k_predictions


def compute_top_k_accuracy(
    true_labels: List[str],
    top_k_predictions: List[List[Tuple[str, float]]],
    k: int = 3,
) -> float:
    """
    Compute top-k accuracy.
    
    Args:
        true_labels: Ground truth labels
        top_k_predictions: List of top-k predictions per sample
        k: Number of top predictions to consider
        
    Returns:
        Top-k accuracy (proportion of samples where true label is in top-k)
    """
    correct = 0
    for true_label, top_k in zip(true_labels, top_k_predictions):
        top_k_labels = [pred[0] for pred in top_k[:k]]
        if true_label in top_k_labels:
            correct += 1
    return correct / len(true_labels) if true_labels else 0.0


def compute_per_class_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
) -> List[PerClassMetrics]:
    """
    Compute per-class precision, recall, F1.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: List of class labels
        
    Returns:
        List of PerClassMetrics for each class
    """
    report = classification_report(
        y_true, y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )
    
    metrics = []
    for label in labels:
        if label in report:
            m = report[label]
            metrics.append(PerClassMetrics(
                spdx_id=label,
                precision=m['precision'],
                recall=m['recall'],
                f1=m['f1-score'],
                support=m['support'],
            ))
        else:
            # Class not present in predictions
            metrics.append(PerClassMetrics(
                spdx_id=label,
                precision=0.0,
                recall=0.0,
                f1=0.0,
                support=0,
            ))
    
    return metrics


def check_targets(
    result: EvaluationResult,
    targets: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Check if evaluation results meet target thresholds.
    
    Args:
        result: Evaluation result
        targets: Dictionary of metric -> target value
        
    Returns:
        Dictionary with pass/fail status for each target
    """
    if targets is None:
        # Default targets from PRD
        targets = {
            'accuracy': 0.90,           # ≥ 90%
            'top_3_accuracy': 0.97,     # ≥ 97%
            'macro_f1': 0.85,           # ≥ 0.85
            'weighted_f1': 0.90,        # ≥ 0.90
            'unknown_rate': 0.05,       # ≤ 5%
        }
    
    checks = {}
    
    # Accuracy
    if 'accuracy' in targets:
        actual = result.aggregate.accuracy
        target = targets['accuracy']
        checks['accuracy'] = {
            'target': target,
            'actual': actual,
            'passed': actual >= target,
            'comparison': '>='
        }
    
    # Top-3 accuracy
    if 'top_3_accuracy' in targets:
        actual = result.aggregate.top_3_accuracy
        target = targets['top_3_accuracy']
        checks['top_3_accuracy'] = {
            'target': target,
            'actual': actual,
            'passed': actual >= target,
            'comparison': '>='
        }
    
    # Macro F1
    if 'macro_f1' in targets:
        actual = result.aggregate.macro_f1
        target = targets['macro_f1']
        checks['macro_f1'] = {
            'target': target,
            'actual': actual,
            'passed': actual >= target,
            'comparison': '>='
        }
    
    # Weighted F1
    if 'weighted_f1' in targets:
        actual = result.aggregate.weighted_f1
        target = targets['weighted_f1']
        checks['weighted_f1'] = {
            'target': target,
            'actual': actual,
            'passed': actual >= target,
            'comparison': '>='
        }
    
    # Unknown rate (should be below threshold)
    if 'unknown_rate' in targets:
        actual = result.unknown_rate
        target = targets['unknown_rate']
        checks['unknown_rate'] = {
            'target': target,
            'actual': actual,
            'passed': actual <= target,
            'comparison': '<='
        }
    
    # Per-class recall (check if any class below 0.80)
    if 'min_per_class_recall' in targets:
        target = targets['min_per_class_recall']
        min_recall = min(pc.recall for pc in result.per_class if pc.support > 0)
        checks['min_per_class_recall'] = {
            'target': target,
            'actual': min_recall,
            'passed': min_recall >= target,
            'comparison': '>='
        }
    
    return checks


def run_evaluation(
    model_version: str = MODEL_VERSION,
    test_file: Union[str, Path] = TEST_FILE,
    models_dir: Union[str, Path] = MODELS_DIR,
    output_file: Optional[Union[str, Path]] = None,
    use_ensemble: bool = True,
    verbose: bool = True,
) -> EvaluationResult:
    """
    Run comprehensive evaluation on test set.
    
    Args:
        model_version: Model version to evaluate
        test_file: Path to test CSV file
        models_dir: Base models directory
        output_file: Path to save evaluation results (optional)
        use_ensemble: Whether to use ensemble classifier
        verbose: Whether to print progress
        
    Returns:
        EvaluationResult with all metrics
    """
    if verbose:
        logger.info(f"Starting evaluation of model {model_version}")
    
    # Load model
    model = load_model(
        version=model_version,
        models_dir=models_dir,
        include_ensemble=use_ensemble,
        verify_integrity=True,
    )
    if verbose:
        logger.info(f"Loaded model with {len(model.classes)} classes")
    
    # Load test data
    test_df = load_test_data(test_file)
    texts = test_df['text'].tolist()
    y_true = test_df['spdx_id'].tolist()
    
    # Get unique classes from model and test data
    all_classes = sorted(set(model.classes) | set(y_true))
    
    # Run predictions
    if verbose:
        logger.info(f"Running predictions on {len(texts)} samples...")
    y_pred, confidences, top_k_preds = predict_batch(model, texts, return_top_k=3)
    
    # Handle unknown predictions
    unknown_mask = [p == 'UNKNOWN' for p in y_pred]
    unknown_count = sum(unknown_mask)
    unknown_rate = unknown_count / len(y_pred) if y_pred else 0.0
    
    # For accuracy calculation, filter out unknowns
    known_indices = [i for i, p in enumerate(y_pred) if p != 'UNKNOWN']
    y_true_known = [y_true[i] for i in known_indices]
    y_pred_known = [y_pred[i] for i in known_indices]
    confidences_arr = np.array(confidences)
    
    # Compute aggregate metrics
    if y_pred_known:
        accuracy = accuracy_score(y_true_known, y_pred_known)
        macro_f1 = f1_score(y_true_known, y_pred_known, average='macro', zero_division=0)
        weighted_f1 = f1_score(y_true_known, y_pred_known, average='weighted', zero_division=0)
        micro_f1 = f1_score(y_true_known, y_pred_known, average='micro', zero_division=0)
        macro_precision = precision_score(y_true_known, y_pred_known, average='macro', zero_division=0)
        macro_recall = recall_score(y_true_known, y_pred_known, average='macro', zero_division=0)
        weighted_precision = precision_score(y_true_known, y_pred_known, average='weighted', zero_division=0)
        weighted_recall = recall_score(y_true_known, y_pred_known, average='weighted', zero_division=0)
    else:
        # All predictions are unknown
        accuracy = macro_f1 = weighted_f1 = micro_f1 = 0.0
        macro_precision = macro_recall = weighted_precision = weighted_recall = 0.0
    
    # Top-3 accuracy (on all samples, including unknown)
    top_3_accuracy = compute_top_k_accuracy(y_true, top_k_preds, k=3)
    
    aggregate = AggregateMetrics(
        accuracy=accuracy,
        top_3_accuracy=top_3_accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_precision=weighted_precision,
        weighted_recall=weighted_recall,
        weighted_f1=weighted_f1,
        micro_f1=micro_f1,
    )
    
    # Confidence statistics
    confidence_stats = ConfidenceStats.from_confidences(confidences_arr)
    
    # Per-class metrics (on known predictions)
    per_class = compute_per_class_metrics(y_true_known, y_pred_known, all_classes)
    
    # Confusion matrix
    cm = confusion_matrix(y_true_known, y_pred_known, labels=all_classes)
    
    # Build result
    result = EvaluationResult(
        model_version=model_version,
        evaluation_date=datetime.now().isoformat(),
        test_samples=len(texts),
        num_classes=len(all_classes),
        aggregate=aggregate,
        confidence=confidence_stats,
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        class_labels=all_classes,
        unknown_count=unknown_count,
        unknown_rate=unknown_rate,
    )
    
    # Check targets
    result.targets = check_targets(result)
    
    # Print summary if verbose
    if verbose:
        print_evaluation_summary(result)
    
    # Save if output file specified
    if output_file:
        result.save(output_file)
    
    return result


def print_evaluation_summary(result: EvaluationResult) -> None:
    """Print a human-readable evaluation summary."""
    print("\n" + "=" * 60)
    print(f"EVALUATION SUMMARY - Model {result.model_version}")
    print("=" * 60)
    
    print(f"\nTest Samples: {result.test_samples}")
    print(f"Num Classes: {result.num_classes}")
    print(f"Unknown Predictions: {result.unknown_count} ({result.unknown_rate:.2%})")
    
    print("\n--- Aggregate Metrics ---")
    print(f"Accuracy:           {result.aggregate.accuracy:.4f}")
    print(f"Top-3 Accuracy:     {result.aggregate.top_3_accuracy:.4f}")
    print(f"Macro F1:           {result.aggregate.macro_f1:.4f}")
    print(f"Weighted F1:        {result.aggregate.weighted_f1:.4f}")
    print(f"Micro F1:           {result.aggregate.micro_f1:.4f}")
    
    print("\n--- Confidence Statistics ---")
    print(f"Mean:   {result.confidence.mean:.4f}")
    print(f"Std:    {result.confidence.std:.4f}")
    print(f"Median: {result.confidence.percentile_50:.4f}")
    print(f"P90:    {result.confidence.percentile_90:.4f}")
    print(f"P95:    {result.confidence.percentile_95:.4f}")
    
    print("\n--- Target Compliance ---")
    all_passed = True
    for metric, check in result.targets.items():
        status = "✅ PASS" if check['passed'] else "❌ FAIL"
        all_passed = all_passed and check['passed']
        print(f"{metric}: {check['actual']:.4f} {check['comparison']} {check['target']} - {status}")
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✅ ALL TARGETS MET")
    else:
        print("❌ SOME TARGETS NOT MET")
    print("=" * 60 + "\n")


# =============================================================================
# CLI Interface
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate SPDX License Classifier model"
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default=MODEL_VERSION,
        help=f"Model version to evaluate (default: {MODEL_VERSION})"
    )
    parser.add_argument(
        '--test', '-t',
        type=str,
        default=str(TEST_FILE),
        help=f"Path to test CSV file (default: {TEST_FILE})"
    )
    parser.add_argument(
        '--out', '-o',
        type=str,
        default=None,
        help="Output file for evaluation results (JSON)"
    )
    parser.add_argument(
        '--models-dir',
        type=str,
        default=str(MODELS_DIR),
        help=f"Models directory (default: {MODELS_DIR})"
    )
    parser.add_argument(
        '--no-ensemble',
        action='store_true',
        help="Don't use ensemble classifier"
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help="Suppress output"
    )
    return parser.parse_args()


def main() -> int:
    """Main entry point for evaluation CLI."""
    args = parse_args()
    
    # Determine report directory based on model version
    model_version = args.model
    reports_dir = REPORTS_DIR / model_version
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Set default output file if not specified
    output_file = args.out
    if output_file is None:
        output_file = reports_dir / f"evaluation_{args.model}.json"
    
    try:
        result = run_evaluation(
            model_version=args.model,
            test_file=args.test,
            models_dir=args.models_dir,
            output_file=output_file,
            use_ensemble=not args.no_ensemble,
            verbose=not args.quiet,
        )
        
        # Return 0 if all targets met, 1 otherwise
        all_passed = all(t['passed'] for t in result.targets.values())
        return 0 if all_passed else 1
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == '__main__':
    sys.exit(main())
