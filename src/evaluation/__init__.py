"""
Evaluation modules for SPDX license classifier.

This package contains:
- Evaluation metrics computation
- Stratified analysis
- Error analysis
- Visualization generation
"""

from src.evaluation.evaluate import (
    run_evaluation,
    load_test_data,
    predict_batch,
    compute_top_k_accuracy,
    compute_per_class_metrics,
    check_targets,
    print_evaluation_summary,
    EvaluationResult,
    AggregateMetrics,
    ConfidenceStats,
    PerClassMetrics,
)

from src.evaluation.stratified import (
    run_stratified_analysis,
    stratify_by_length,
    stratify_by_family,
    stratify_by_source,
    stratify_by_method,
    print_stratified_summary,
    get_license_family,
    get_length_bucket,
    LICENSE_FAMILIES,
    LICENSE_TO_FAMILY,
    StratumMetrics,
    StratifiedResult,
    FullStratifiedAnalysis,
)

from src.evaluation.analyze_errors import (
    run_error_analysis,
    extract_misclassified,
    identify_confusion_pairs,
    categorize_error,
    generate_error_analysis_report,
    print_error_summary,
    MisclassifiedSample,
    ConfusionPair,
    ErrorAnalysisResult,
    ErrorCategory,
)

__all__ = [
    # evaluate.py
    'run_evaluation',
    'load_test_data',
    'predict_batch',
    'compute_top_k_accuracy',
    'compute_per_class_metrics',
    'check_targets',
    'print_evaluation_summary',
    'EvaluationResult',
    'AggregateMetrics',
    'ConfidenceStats',
    'PerClassMetrics',
    # stratified.py
    'run_stratified_analysis',
    'stratify_by_length',
    'stratify_by_family',
    'stratify_by_source',
    'stratify_by_method',
    'print_stratified_summary',
    'get_license_family',
    'get_length_bucket',
    'LICENSE_FAMILIES',
    'LICENSE_TO_FAMILY',
    'StratumMetrics',
    'StratifiedResult',
    'FullStratifiedAnalysis',
    # analyze_errors.py
    'run_error_analysis',
    'extract_misclassified',
    'identify_confusion_pairs',
    'categorize_error',
    'generate_error_analysis_report',
    'print_error_summary',
    'MisclassifiedSample',
    'ConfusionPair',
    'ErrorAnalysisResult',
    'ErrorCategory',
]
