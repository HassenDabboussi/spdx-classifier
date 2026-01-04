"""
Stratified Analysis for SPDX License Classifier.

Provides analysis of model performance across different data segments:
- Text length buckets
- License families (permissive, copyleft, etc.)
- Data sources (canonical, scancode)
- Prediction methods (rule vs ML)
"""
import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import REPORTS_DIR
from src.models.model_loader import load_model, ModelBundle

# Setup logging
logger = logging.getLogger(__name__)


# =============================================================================
# License Families Mapping
# =============================================================================

# Define license families for stratified analysis
LICENSE_FAMILIES = {
    # Permissive licenses - minimal restrictions
    "permissive": [
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "Zlib",
        "BSL-1.0",
        "Unlicense",
        "CC0-1.0",
        "0BSD",
    ],
    # Weak copyleft - copyleft applies to modified files only
    "weak_copyleft": [
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
        "MPL-2.0",
        "EPL-2.0",
        "CDDL-1.0",
    ],
    # Strong copyleft - copyleft applies to entire work
    "strong_copyleft": [
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
    ],
    # Other / Special
    "other": [
        "Artistic-2.0",
        "Python-2.0",
        "OpenSSL",
        "EUPL-1.2",
        "ODbL-1.0",
    ],
}

# Reverse mapping: license -> family
LICENSE_TO_FAMILY = {}
for family, licenses in LICENSE_FAMILIES.items():
    for lic in licenses:
        LICENSE_TO_FAMILY[lic] = family


def get_license_family(spdx_id: str) -> str:
    """Get the license family for a given SPDX ID."""
    return LICENSE_TO_FAMILY.get(spdx_id, "unknown")


# =============================================================================
# Text Length Buckets
# =============================================================================

LENGTH_BUCKETS = [
    ("short", 0, 500),
    ("medium", 500, 2000),
    ("long", 2000, 5000),
    ("very_long", 5000, float('inf')),
]


def get_length_bucket(char_len: int) -> str:
    """Get the length bucket for a given character count."""
    for name, lower, upper in LENGTH_BUCKETS:
        if lower <= char_len < upper:
            return name
    return "very_long"


# =============================================================================
# Result Dataclasses
# =============================================================================

@dataclass
class StratumMetrics:
    """Metrics for a single stratum (segment)."""
    stratum_name: str
    stratum_value: str
    sample_count: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    unknown_count: int
    unknown_rate: float
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StratifiedResult:
    """Complete stratified analysis result."""
    dimension: str  # e.g., "length", "family", "source", "method"
    strata: List[StratumMetrics]
    weak_segments: List[str]  # Segments below threshold
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'dimension': self.dimension,
            'strata': [s.to_dict() for s in self.strata],
            'weak_segments': self.weak_segments,
        }


@dataclass 
class FullStratifiedAnalysis:
    """All stratified analyses combined."""
    by_length: StratifiedResult
    by_family: StratifiedResult
    by_source: StratifiedResult
    by_method: Optional[StratifiedResult] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            'by_length': self.by_length.to_dict(),
            'by_family': self.by_family.to_dict(),
            'by_source': self.by_source.to_dict(),
        }
        if self.by_method:
            result['by_method'] = self.by_method.to_dict()
        return result
    
    def save(self, path: Union[str, Path]) -> None:
        """Save to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        logger.info(f"Saved stratified analysis to {path}")


# =============================================================================
# Analysis Functions
# =============================================================================

def compute_stratum_metrics(
    y_true: List[str],
    y_pred: List[str],
    stratum_name: str,
    stratum_value: str,
    accuracy_threshold: float = 0.85,
) -> Tuple[StratumMetrics, bool]:
    """
    Compute metrics for a single stratum.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        stratum_name: Name of the stratification dimension
        stratum_value: Value of this stratum
        accuracy_threshold: Threshold below which segment is "weak"
        
    Returns:
        Tuple of (StratumMetrics, is_weak)
    """
    # Handle unknown predictions
    unknown_mask = [p == 'UNKNOWN' for p in y_pred]
    unknown_count = sum(unknown_mask)
    unknown_rate = unknown_count / len(y_pred) if y_pred else 0.0
    
    # Filter out unknowns for metric computation
    known_indices = [i for i, p in enumerate(y_pred) if p != 'UNKNOWN']
    y_true_known = [y_true[i] for i in known_indices]
    y_pred_known = [y_pred[i] for i in known_indices]
    
    if not y_pred_known:
        # All predictions are unknown
        metrics = StratumMetrics(
            stratum_name=stratum_name,
            stratum_value=stratum_value,
            sample_count=len(y_true),
            accuracy=0.0,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            unknown_count=unknown_count,
            unknown_rate=unknown_rate,
        )
        return metrics, True
    
    accuracy = accuracy_score(y_true_known, y_pred_known)
    precision = precision_score(y_true_known, y_pred_known, average='weighted', zero_division=0)
    recall = recall_score(y_true_known, y_pred_known, average='weighted', zero_division=0)
    f1 = f1_score(y_true_known, y_pred_known, average='weighted', zero_division=0)
    
    metrics = StratumMetrics(
        stratum_name=stratum_name,
        stratum_value=stratum_value,
        sample_count=len(y_true),
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        unknown_count=unknown_count,
        unknown_rate=unknown_rate,
    )
    
    is_weak = accuracy < accuracy_threshold
    return metrics, is_weak


def stratify_by_column(
    df: pd.DataFrame,
    y_pred: List[str],
    column: str,
    dimension_name: str,
    transform_func: Optional[callable] = None,
) -> StratifiedResult:
    """
    Stratify analysis by a DataFrame column.
    
    Args:
        df: DataFrame with test data
        y_pred: Predictions (same order as df)
        column: Column name to stratify by
        dimension_name: Name for this dimension
        transform_func: Optional function to transform column values
        
    Returns:
        StratifiedResult with metrics per stratum
    """
    if transform_func:
        strat_values = [transform_func(v) for v in df[column]]
    else:
        strat_values = df[column].tolist()
    
    y_true = df['spdx_id'].tolist()
    
    # Group by stratum value
    strata_data = {}
    for i, strat_val in enumerate(strat_values):
        if strat_val not in strata_data:
            strata_data[strat_val] = {'y_true': [], 'y_pred': []}
        strata_data[strat_val]['y_true'].append(y_true[i])
        strata_data[strat_val]['y_pred'].append(y_pred[i])
    
    # Compute metrics per stratum
    strata = []
    weak_segments = []
    
    for strat_val, data in sorted(strata_data.items()):
        metrics, is_weak = compute_stratum_metrics(
            data['y_true'],
            data['y_pred'],
            dimension_name,
            str(strat_val),
        )
        strata.append(metrics)
        if is_weak:
            weak_segments.append(str(strat_val))
    
    return StratifiedResult(
        dimension=dimension_name,
        strata=strata,
        weak_segments=weak_segments,
    )


def stratify_by_length(
    df: pd.DataFrame,
    y_pred: List[str],
) -> StratifiedResult:
    """Stratify by text length buckets."""
    return stratify_by_column(
        df, y_pred,
        column='char_len',
        dimension_name='length',
        transform_func=get_length_bucket,
    )


def stratify_by_family(
    df: pd.DataFrame,
    y_pred: List[str],
) -> StratifiedResult:
    """Stratify by license family."""
    return stratify_by_column(
        df, y_pred,
        column='spdx_id',
        dimension_name='family',
        transform_func=get_license_family,
    )


def stratify_by_source(
    df: pd.DataFrame,
    y_pred: List[str],
) -> StratifiedResult:
    """Stratify by data source."""
    return stratify_by_column(
        df, y_pred,
        column='source',
        dimension_name='source',
    )


def stratify_by_method(
    df: pd.DataFrame,
    prediction_methods: List[str],
    y_true: List[str],
    y_pred: List[str],
) -> StratifiedResult:
    """
    Stratify by prediction method (rule vs ML).
    
    Args:
        df: DataFrame with test data
        prediction_methods: List of methods used per sample
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        StratifiedResult with metrics per method
    """
    # Group by method
    method_data = {}
    for i, method in enumerate(prediction_methods):
        if method not in method_data:
            method_data[method] = {'y_true': [], 'y_pred': []}
        method_data[method]['y_true'].append(y_true[i])
        method_data[method]['y_pred'].append(y_pred[i])
    
    strata = []
    weak_segments = []
    
    for method, data in sorted(method_data.items()):
        metrics, is_weak = compute_stratum_metrics(
            data['y_true'],
            data['y_pred'],
            'method',
            method,
        )
        strata.append(metrics)
        if is_weak:
            weak_segments.append(method)
    
    return StratifiedResult(
        dimension='method',
        strata=strata,
        weak_segments=weak_segments,
    )


def run_stratified_analysis(
    model: ModelBundle,
    test_df: pd.DataFrame,
    output_file: Optional[Union[str, Path]] = None,
) -> FullStratifiedAnalysis:
    """
    Run full stratified analysis.
    
    Args:
        model: Loaded model bundle
        test_df: Test DataFrame
        output_file: Optional path to save results
        
    Returns:
        FullStratifiedAnalysis with all dimensions
    """
    logger.info("Running stratified analysis...")
    
    texts = test_df['text'].tolist()
    y_true = test_df['spdx_id'].tolist()
    
    # Run predictions and capture methods
    predictions = []
    methods = []
    
    for text in texts:
        result = model.predict(text)
        predictions.append(result.spdx_id)
        methods.append(result.method.value if hasattr(result, 'method') else 'unknown')
    
    # Stratify by each dimension
    by_length = stratify_by_length(test_df, predictions)
    logger.info(f"Length analysis: {len(by_length.strata)} buckets, {len(by_length.weak_segments)} weak")
    
    by_family = stratify_by_family(test_df, predictions)
    logger.info(f"Family analysis: {len(by_family.strata)} families, {len(by_family.weak_segments)} weak")
    
    by_source = stratify_by_source(test_df, predictions)
    logger.info(f"Source analysis: {len(by_source.strata)} sources, {len(by_source.weak_segments)} weak")
    
    by_method = stratify_by_method(test_df, methods, y_true, predictions)
    logger.info(f"Method analysis: {len(by_method.strata)} methods, {len(by_method.weak_segments)} weak")
    
    result = FullStratifiedAnalysis(
        by_length=by_length,
        by_family=by_family,
        by_source=by_source,
        by_method=by_method,
    )
    
    if output_file:
        result.save(output_file)
    
    return result


def print_stratified_summary(analysis: FullStratifiedAnalysis) -> None:
    """Print a human-readable summary of stratified analysis."""
    print("\n" + "=" * 70)
    print("STRATIFIED ANALYSIS SUMMARY")
    print("=" * 70)
    
    for dimension_result in [analysis.by_length, analysis.by_family, 
                             analysis.by_source, analysis.by_method]:
        if dimension_result is None:
            continue
            
        print(f"\n--- By {dimension_result.dimension.upper()} ---")
        print(f"{'Stratum':<20} {'N':>6} {'Acc':>8} {'F1':>8} {'Unk%':>8}")
        print("-" * 52)
        
        for stratum in dimension_result.strata:
            print(f"{stratum.stratum_value:<20} {stratum.sample_count:>6} "
                  f"{stratum.accuracy:>8.2%} {stratum.f1:>8.2%} "
                  f"{stratum.unknown_rate:>8.2%}")
        
        if dimension_result.weak_segments:
            print(f"\n⚠️  Weak segments (<85% accuracy): {', '.join(dimension_result.weak_segments)}")
    
    print("\n" + "=" * 70)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """Run stratified analysis from command line."""
    import argparse
    from src.config import TEST_FILE, MODEL_VERSION
    from src.evaluation.evaluate import load_test_data
    
    parser = argparse.ArgumentParser(description="Run stratified analysis")
    parser.add_argument('--model', '-m', default=MODEL_VERSION, help="Model version")
    parser.add_argument('--test', '-t', default=str(TEST_FILE), help="Test file path")
    parser.add_argument('--out', '-o', default=None, help="Output JSON file")
    args = parser.parse_args()
    
    # Set default output to versioned directory
    reports_dir = REPORTS_DIR / args.model
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.out or reports_dir / "stratified_analysis.json"
    
    # Load model and data
    model = load_model(args.model)
    test_df = load_test_data(args.test)
    
    # Run analysis
    result = run_stratified_analysis(model, test_df, output_file)
    print_stratified_summary(result)


if __name__ == '__main__':
    main()
