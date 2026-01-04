"""
Error Analysis Module for SPDX License Classifier.

Analyzes misclassified samples to understand failure modes:
- Extracts all misclassified samples
- Categorizes errors by type
- Identifies confusion pairs
- Generates actionable insights
"""
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from collections import Counter

import pandas as pd
import numpy as np

from src.config import REPORTS_DIR, MODEL_VERSION
from src.evaluation.stratified import get_license_family

# Setup logging
logger = logging.getLogger(__name__)


# =============================================================================
# Error Categories
# =============================================================================

class ErrorCategory:
    """Error category definitions."""
    UNKNOWN = "unknown_prediction"       # Model returned UNKNOWN
    TRUNCATED = "truncated_input"        # Input was likely truncated
    SIMILAR_LICENSE = "similar_license"  # Confused with similar license
    VARIANT_CONFUSION = "variant_confusion"  # Only/or-later confusion
    CROSS_FAMILY = "cross_family"        # Cross-family misclassification
    LOW_CONFIDENCE = "low_confidence"    # Model was uncertain
    OTHER = "other"                      # Uncategorized


# Similar license pairs that are commonly confused
SIMILAR_PAIRS = [
    ("MIT", "ISC"),
    ("MIT", "BSD-2-Clause"),
    ("BSD-2-Clause", "BSD-3-Clause"),
    ("GPL-2.0-only", "GPL-3.0-only"),
    ("LGPL-2.1-only", "LGPL-3.0-only"),
    ("AGPL-3.0-only", "GPL-3.0-only"),
]

# Variant pairs (only vs or-later)
VARIANT_PAIRS = [
    ("GPL-2.0-only", "GPL-2.0-or-later"),
    ("GPL-3.0-only", "GPL-3.0-or-later"),
    ("LGPL-2.1-only", "LGPL-2.1-or-later"),
    ("LGPL-3.0-only", "LGPL-3.0-or-later"),
    ("AGPL-3.0-only", "AGPL-3.0-or-later"),
]


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class MisclassifiedSample:
    """A misclassified sample with analysis."""
    sample_id: int
    true_label: str
    predicted_label: str
    confidence: float
    category: str
    text_snippet: str  # First 500 chars
    text_length: int
    source: str
    true_family: str
    pred_family: str
    notes: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConfusionPair:
    """A pair of commonly confused licenses."""
    true_label: str
    predicted_label: str
    count: int
    examples: List[int]  # Sample IDs
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ErrorAnalysisResult:
    """Complete error analysis result."""
    total_samples: int
    total_errors: int
    error_rate: float
    
    # By category
    errors_by_category: Dict[str, int]
    
    # Confusion pairs
    top_confusion_pairs: List[ConfusionPair]
    
    # Per-class error rates
    error_rate_by_class: Dict[str, float]
    
    # Confidence analysis
    mean_confidence_correct: float
    mean_confidence_incorrect: float
    
    # All misclassified samples
    misclassified: List[MisclassifiedSample]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'total_samples': self.total_samples,
            'total_errors': self.total_errors,
            'error_rate': self.error_rate,
            'errors_by_category': self.errors_by_category,
            'top_confusion_pairs': [p.to_dict() for p in self.top_confusion_pairs],
            'error_rate_by_class': self.error_rate_by_class,
            'mean_confidence_correct': self.mean_confidence_correct,
            'mean_confidence_incorrect': self.mean_confidence_incorrect,
            'misclassified_count': len(self.misclassified),
        }
    
    def save(self, path: Union[str, Path]) -> None:
        """Save summary to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved error analysis to {path}")


# =============================================================================
# Categorization Functions
# =============================================================================

def is_variant_pair(label1: str, label2: str) -> bool:
    """Check if two labels are only/or-later variants."""
    for a, b in VARIANT_PAIRS:
        if (label1 == a and label2 == b) or (label1 == b and label2 == a):
            return True
    return False


def is_similar_pair(label1: str, label2: str) -> bool:
    """Check if two labels are known similar pairs."""
    for a, b in SIMILAR_PAIRS:
        if (label1 == a and label2 == b) or (label1 == b and label2 == a):
            return True
    return False


def categorize_error(
    true_label: str,
    pred_label: str,
    confidence: float,
    text_length: int,
    unknown_threshold: float = 0.37,
) -> str:
    """
    Categorize an error by type.
    
    Args:
        true_label: True license
        pred_label: Predicted license
        confidence: Prediction confidence
        text_length: Length of input text
        unknown_threshold: Threshold for low confidence
        
    Returns:
        Error category string
    """
    # UNKNOWN prediction
    if pred_label == "UNKNOWN":
        return ErrorCategory.UNKNOWN
    
    # Very short text (might be truncated)
    if text_length < 200:
        return ErrorCategory.TRUNCATED
    
    # Low confidence error
    if confidence < unknown_threshold:
        return ErrorCategory.LOW_CONFIDENCE
    
    # Variant confusion (only vs or-later)
    if is_variant_pair(true_label, pred_label):
        return ErrorCategory.VARIANT_CONFUSION
    
    # Similar license confusion
    if is_similar_pair(true_label, pred_label):
        return ErrorCategory.SIMILAR_LICENSE
    
    # Cross-family confusion
    true_family = get_license_family(true_label)
    pred_family = get_license_family(pred_label)
    if true_family != pred_family:
        return ErrorCategory.CROSS_FAMILY
    
    # Default to similar license if same family
    return ErrorCategory.SIMILAR_LICENSE


# =============================================================================
# Analysis Functions
# =============================================================================

def extract_misclassified(
    df: pd.DataFrame,
    y_pred: List[str],
    confidences: List[float],
) -> List[MisclassifiedSample]:
    """
    Extract all misclassified samples with analysis.
    
    Args:
        df: Test DataFrame
        y_pred: Predicted labels
        confidences: Confidence scores
        
    Returns:
        List of MisclassifiedSample objects
    """
    misclassified = []
    
    for i, (true_label, pred_label, conf) in enumerate(zip(df['spdx_id'], y_pred, confidences)):
        if true_label != pred_label:
            text = df.iloc[i]['text']
            text_length = len(text)
            
            # Categorize
            category = categorize_error(true_label, pred_label, conf, text_length)
            
            # Create snippet (first 500 chars)
            snippet = text[:500].replace('\n', ' ').strip()
            if len(text) > 500:
                snippet += "..."
            
            sample = MisclassifiedSample(
                sample_id=int(df.iloc[i].get('sample_id', i)),
                true_label=true_label,
                predicted_label=pred_label,
                confidence=conf,
                category=category,
                text_snippet=snippet,
                text_length=text_length,
                source=df.iloc[i].get('source', 'unknown'),
                true_family=get_license_family(true_label),
                pred_family=get_license_family(pred_label),
            )
            misclassified.append(sample)
    
    return misclassified


def identify_confusion_pairs(
    misclassified: List[MisclassifiedSample],
    top_k: int = 10,
) -> List[ConfusionPair]:
    """
    Identify most common confusion pairs.
    
    Args:
        misclassified: List of misclassified samples
        top_k: Number of top pairs to return
        
    Returns:
        List of ConfusionPair objects
    """
    # Count confusion pairs
    pair_counts = Counter()
    pair_examples = {}
    
    for sample in misclassified:
        pair = (sample.true_label, sample.predicted_label)
        pair_counts[pair] += 1
        
        if pair not in pair_examples:
            pair_examples[pair] = []
        pair_examples[pair].append(sample.sample_id)
    
    # Create ConfusionPair objects
    pairs = []
    for (true_label, pred_label), count in pair_counts.most_common(top_k):
        pairs.append(ConfusionPair(
            true_label=true_label,
            predicted_label=pred_label,
            count=count,
            examples=pair_examples[(true_label, pred_label)][:5],  # First 5 examples
        ))
    
    return pairs


def compute_error_rate_by_class(
    df: pd.DataFrame,
    y_pred: List[str],
) -> Dict[str, float]:
    """
    Compute error rate per true class.
    
    Args:
        df: Test DataFrame
        y_pred: Predicted labels
        
    Returns:
        Dictionary of class -> error rate
    """
    class_counts = Counter(df['spdx_id'])
    class_errors = Counter()
    
    for true_label, pred_label in zip(df['spdx_id'], y_pred):
        if true_label != pred_label:
            class_errors[true_label] += 1
    
    error_rates = {}
    for cls, count in class_counts.items():
        error_rates[cls] = class_errors[cls] / count if count > 0 else 0.0
    
    return error_rates


def run_error_analysis(
    df: pd.DataFrame,
    y_pred: List[str],
    confidences: List[float],
    output_dir: Union[str, Path] = REPORTS_DIR,
) -> ErrorAnalysisResult:
    """
    Run comprehensive error analysis.
    
    Args:
        df: Test DataFrame
        y_pred: Predicted labels
        confidences: Confidence scores
        output_dir: Output directory
        
    Returns:
        ErrorAnalysisResult with all analysis
    """
    output_dir = Path(output_dir)
    logger.info("Running error analysis...")
    
    # Extract misclassified
    misclassified = extract_misclassified(df, y_pred, confidences)
    
    total_samples = len(df)
    total_errors = len(misclassified)
    error_rate = total_errors / total_samples if total_samples > 0 else 0.0
    
    logger.info(f"Found {total_errors}/{total_samples} errors ({error_rate:.2%})")
    
    # Count by category
    errors_by_category = Counter(s.category for s in misclassified)
    
    # Identify confusion pairs
    confusion_pairs = identify_confusion_pairs(misclassified)
    
    # Error rate by class
    error_rate_by_class = compute_error_rate_by_class(df, y_pred)
    
    # Confidence analysis
    correct_mask = [t == p for t, p in zip(df['spdx_id'], y_pred)]
    correct_conf = [c for c, m in zip(confidences, correct_mask) if m]
    incorrect_conf = [c for c, m in zip(confidences, correct_mask) if not m]
    
    mean_conf_correct = np.mean(correct_conf) if correct_conf else 0.0
    mean_conf_incorrect = np.mean(incorrect_conf) if incorrect_conf else 0.0
    
    result = ErrorAnalysisResult(
        total_samples=total_samples,
        total_errors=total_errors,
        error_rate=error_rate,
        errors_by_category=dict(errors_by_category),
        top_confusion_pairs=confusion_pairs,
        error_rate_by_class=error_rate_by_class,
        mean_confidence_correct=mean_conf_correct,
        mean_confidence_incorrect=mean_conf_incorrect,
        misclassified=misclassified,
    )
    
    # Save misclassified to CSV
    if misclassified:
        csv_path = output_dir / "misclassified.csv"
        csv_data = [s.to_dict() for s in misclassified]
        pd.DataFrame(csv_data).to_csv(csv_path, index=False)
        logger.info(f"Saved misclassified samples to {csv_path}")
    
    # Save summary JSON
    result.save(output_dir / "error_analysis.json")
    
    return result


def generate_error_analysis_report(
    result: ErrorAnalysisResult,
    output_path: Union[str, Path] = REPORTS_DIR / "error_analysis.md",
) -> None:
    """
    Generate a Markdown report for error analysis.
    
    Args:
        result: ErrorAnalysisResult
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    lines = [
        "# Error Analysis Report",
        "",
        "## Summary",
        "",
        f"- **Total Samples:** {result.total_samples}",
        f"- **Total Errors:** {result.total_errors}",
        f"- **Error Rate:** {result.error_rate:.2%}",
        "",
        "## Error Categories",
        "",
        "| Category | Count | Percentage |",
        "|----------|-------|------------|",
    ]
    
    for category, count in sorted(result.errors_by_category.items(), key=lambda x: -x[1]):
        pct = count / result.total_errors * 100 if result.total_errors > 0 else 0
        lines.append(f"| {category} | {count} | {pct:.1f}% |")
    
    lines.extend([
        "",
        "## Confidence Analysis",
        "",
        f"- **Mean confidence (correct predictions):** {result.mean_confidence_correct:.4f}",
        f"- **Mean confidence (incorrect predictions):** {result.mean_confidence_incorrect:.4f}",
        "",
    ])
    
    if result.top_confusion_pairs:
        lines.extend([
            "## Top Confusion Pairs",
            "",
            "| True Label | Predicted Label | Count |",
            "|------------|-----------------|-------|",
        ])
        for pair in result.top_confusion_pairs[:10]:
            lines.append(f"| {pair.true_label} | {pair.predicted_label} | {pair.count} |")
    
    # Classes with highest error rates
    lines.extend([
        "",
        "## Classes with Highest Error Rates",
        "",
        "| Class | Error Rate |",
        "|-------|------------|",
    ])
    sorted_classes = sorted(result.error_rate_by_class.items(), key=lambda x: -x[1])
    for cls, rate in sorted_classes[:10]:
        if rate > 0:
            lines.append(f"| {cls} | {rate:.2%} |")
    
    # Sample misclassifications
    if result.misclassified:
        lines.extend([
            "",
            "## Sample Misclassifications",
            "",
        ])
        
        # Group by category
        by_category = {}
        for sample in result.misclassified:
            if sample.category not in by_category:
                by_category[sample.category] = []
            by_category[sample.category].append(sample)
        
        for category, samples in by_category.items():
            lines.extend([
                f"### {category.replace('_', ' ').title()}",
                "",
            ])
            for sample in samples[:3]:  # Show 3 examples per category
                lines.extend([
                    f"**Sample {sample.sample_id}**: `{sample.true_label}` → `{sample.predicted_label}` (conf: {sample.confidence:.2f})",
                    "",
                    f"> {sample.text_snippet[:200]}...",
                    "",
                ])
    
    # Recommendations
    lines.extend([
        "",
        "## Recommendations",
        "",
    ])
    
    # Generate recommendations based on findings
    if result.errors_by_category.get(ErrorCategory.UNKNOWN, 0) > result.total_errors * 0.5:
        lines.append("1. **Lower unknown threshold**: Many errors are UNKNOWN predictions. Consider lowering `unknown_threshold` to reduce unknown rate.")
    
    if result.errors_by_category.get(ErrorCategory.VARIANT_CONFUSION, 0) > 0:
        lines.append("2. **Add variant-specific features**: The model confuses `-only` and `-or-later` variants. Add explicit patterns for these.")
    
    if result.mean_confidence_incorrect < result.mean_confidence_correct * 0.8:
        lines.append("3. **Confidence is well-calibrated**: Incorrect predictions have lower confidence, suggesting the model knows when it's uncertain.")
    
    lines.append("")
    
    # Write file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    
    logger.info(f"Saved error analysis report to {output_path}")


def print_error_summary(result: ErrorAnalysisResult) -> None:
    """Print error analysis summary."""
    print("\n" + "=" * 60)
    print("ERROR ANALYSIS SUMMARY")
    print("=" * 60)
    
    print(f"\nTotal Errors: {result.total_errors}/{result.total_samples} ({result.error_rate:.2%})")
    
    print("\n--- Errors by Category ---")
    for category, count in sorted(result.errors_by_category.items(), key=lambda x: -x[1]):
        print(f"  {category}: {count}")
    
    print("\n--- Confidence Analysis ---")
    print(f"  Mean (correct): {result.mean_confidence_correct:.4f}")
    print(f"  Mean (incorrect): {result.mean_confidence_incorrect:.4f}")
    
    if result.top_confusion_pairs:
        print("\n--- Top Confusion Pairs ---")
        for pair in result.top_confusion_pairs[:5]:
            print(f"  {pair.true_label} → {pair.predicted_label}: {pair.count}")
    
    print("=" * 60 + "\n")


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Run error analysis from command line."""
    import argparse
    from src.config import TEST_FILE, MODEL_VERSION
    from src.evaluation.evaluate import load_test_data
    from src.models.model_loader import load_model
    
    parser = argparse.ArgumentParser(description="Run error analysis")
    parser.add_argument('--model', '-m', default=MODEL_VERSION, help="Model version")
    parser.add_argument('--test', '-t', default=str(TEST_FILE), help="Test file path")
    parser.add_argument('--out', '-o', default=None, help="Output directory")
    args = parser.parse_args()
    
    # Determine output directory
    if args.out:
        reports_dir = Path(args.out)
    else:
        reports_dir = REPORTS_DIR / args.model
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model and data
    model = load_model(args.model)
    test_df = load_test_data(args.test)
    
    # Run predictions
    logger.info(f"Running predictions on {len(test_df)} samples...")
    predictions = []
    confidences = []
    
    for text in test_df['text']:
        result = model.predict(text)
        predictions.append(result.spdx_id)
        confidences.append(result.confidence)
    
    # Run analysis
    result = run_error_analysis(test_df, predictions, confidences, reports_dir)
    
    # Generate report
    generate_error_analysis_report(result, reports_dir / "error_analysis.md")
    
    # Print summary
    print_error_summary(result)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
