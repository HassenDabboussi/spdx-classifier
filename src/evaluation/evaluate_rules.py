"""Evaluate rule-based matcher on test set and establish baseline metrics."""
import json
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.models.rule_matcher import RuleMatcher, MatchMethod
from src.config import DATA_PROCESSED_DIR, PROJECT_ROOT

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Output directories
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def load_test_set(test_file: Path = DATA_PROCESSED_DIR / "test.csv") -> pd.DataFrame:
    """
    Load test dataset.
    
    Args:
        test_file: Path to test.csv
        
    Returns:
        DataFrame with test samples
    """
    logger.info(f"Loading test set from {test_file}")
    
    if not test_file.exists():
        raise FileNotFoundError(f"Test file not found: {test_file}")
    
    df = pd.read_csv(test_file)
    logger.info(f"Loaded {len(df)} test samples")
    logger.info(f"Columns: {list(df.columns)}")
    
    # Verify required columns
    required_cols = ['spdx_id', 'text']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return df


def evaluate_rule_matcher(
    matcher: RuleMatcher,
    test_df: pd.DataFrame,
) -> Dict:
    """
    Evaluate rule matcher on test set.
    
    Args:
        matcher: Initialized RuleMatcher
        test_df: Test dataset
        
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("Starting evaluation...")
    
    total_samples = len(test_df)
    matched_samples = 0
    correct_matches = 0
    
    # Track per-method statistics
    method_stats = {
        MatchMethod.EXACT: {'count': 0, 'correct': 0},
        MatchMethod.FUZZY: {'count': 0, 'correct': 0},
        MatchMethod.KEYWORD: {'count': 0, 'correct': 0},
    }
    
    # Track confusion matrix
    confusion = defaultdict(lambda: defaultdict(int))
    
    # Track mismatches
    mismatches = []
    
    # Evaluate each sample
    for idx, row in test_df.iterrows():
        true_label = row['spdx_id']
        text = row['text']
        
        # Get prediction
        result = matcher.match(text)
        
        if result:
            matched_samples += 1
            predicted_label = result.spdx_id
            
            # Update confusion matrix
            confusion[true_label][predicted_label] += 1
            
            # Check if correct
            is_correct = (predicted_label == true_label)
            if is_correct:
                correct_matches += 1
            
            # Update method-specific stats
            method_stats[result.method]['count'] += 1
            if is_correct:
                method_stats[result.method]['correct'] += 1
            
            # Record mismatch
            if not is_correct:
                mismatches.append({
                    'sample_id': row.get('sample_id', idx),
                    'true_label': true_label,
                    'predicted_label': predicted_label,
                    'confidence': result.confidence,
                    'method': result.method.value,
                    'text_preview': text[:200] + '...' if len(text) > 200 else text,
                })
        else:
            # No match found
            confusion[true_label]['NO_MATCH'] += 1
            mismatches.append({
                'sample_id': row.get('sample_id', idx),
                'true_label': true_label,
                'predicted_label': 'NO_MATCH',
                'confidence': 0.0,
                'method': 'NONE',
                'text_preview': text[:200] + '...' if len(text) > 200 else text,
            })
        
        # Progress logging
        if (idx + 1) % 1000 == 0:
            logger.info(f"Processed {idx + 1}/{total_samples} samples...")
    
    # Compute metrics
    coverage = matched_samples / total_samples if total_samples > 0 else 0.0
    accuracy = correct_matches / matched_samples if matched_samples > 0 else 0.0
    overall_accuracy = correct_matches / total_samples if total_samples > 0 else 0.0
    
    # Compute per-method precision
    method_precision = {}
    for method, stats in method_stats.items():
        if stats['count'] > 0:
            precision = stats['correct'] / stats['count']
            method_precision[method.value] = {
                'precision': precision,
                'count': stats['count'],
                'correct': stats['correct'],
            }
        else:
            method_precision[method.value] = {
                'precision': 0.0,
                'count': 0,
                'correct': 0,
            }
    
    # Build results
    results = {
        'total_samples': total_samples,
        'matched_samples': matched_samples,
        'correct_matches': correct_matches,
        'coverage': coverage,
        'accuracy_on_matched': accuracy,
        'overall_accuracy': overall_accuracy,
        'method_precision': method_precision,
        'confusion_matrix': dict(confusion),
        'mismatches': mismatches,
    }
    
    logger.info("Evaluation complete!")
    logger.info(f"  Total samples: {total_samples}")
    logger.info(f"  Matched samples: {matched_samples} ({coverage:.1%})")
    logger.info(f"  Correct matches: {correct_matches}")
    logger.info(f"  Accuracy (matched only): {accuracy:.1%}")
    logger.info(f"  Overall accuracy: {overall_accuracy:.1%}")
    
    return results


def save_results(results: Dict, output_file: Path = REPORTS_DIR / "rule_baseline.json"):
    """
    Save evaluation results to JSON file.
    
    Args:
        results: Evaluation results dictionary
        output_file: Output file path
    """
    logger.info(f"Saving results to {output_file}")
    
    # Create a copy without mismatches for main report
    report = {k: v for k, v in results.items() if k != 'mismatches'}
    
    with open(output_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Results saved to {output_file}")


def save_mismatches(
    mismatches: List[Dict],
    output_file: Path = REPORTS_DIR / "rule_mismatches.csv"
):
    """
    Save mismatches to CSV file for analysis.
    
    Args:
        mismatches: List of mismatch records
        output_file: Output CSV file path
    """
    logger.info(f"Saving {len(mismatches)} mismatches to {output_file}")
    
    df_mismatches = pd.DataFrame(mismatches)
    df_mismatches.to_csv(output_file, index=False)
    
    logger.info(f"Mismatches saved to {output_file}")


def print_summary(results: Dict):
    """
    Print evaluation summary to console.
    
    Args:
        results: Evaluation results dictionary
    """
    print("\n" + "=" * 70)
    print("RULE-BASED MATCHER - BASELINE EVALUATION RESULTS")
    print("=" * 70)
    
    print(f"\nOverall Metrics:")
    print(f"  Total samples: {results['total_samples']:,}")
    print(f"  Matched samples: {results['matched_samples']:,} ({results['coverage']:.1%})")
    print(f"  Correct matches: {results['correct_matches']:,}")
    print(f"  Accuracy (matched only): {results['accuracy_on_matched']:.1%}")
    print(f"  Overall accuracy: {results['overall_accuracy']:.1%}")
    
    print(f"\nPer-Method Performance:")
    for method, stats in results['method_precision'].items():
        print(f"  {method}:")
        print(f"    Count: {stats['count']:,}")
        print(f"    Correct: {stats['correct']:,}")
        print(f"    Precision: {stats['precision']:.1%}")
    
    print(f"\nMismatches: {len(results['mismatches']):,}")
    
    print("\n" + "=" * 70)


def main():
    """Main evaluation script."""
    logger.info("Starting rule-based matcher baseline evaluation")
    
    # Load test set
    test_df = load_test_set()
    
    # Initialize rule matcher
    logger.info("Initializing RuleMatcher...")
    matcher = RuleMatcher(
        exact_match=True,
        fuzzy_match=True,
        keyword_match=True,
        fuzzy_threshold=0.95,
        keyword_threshold=0.70,
    )
    
    # Run evaluation
    results = evaluate_rule_matcher(matcher, test_df)
    
    # Save results
    save_results(results)
    save_mismatches(results['mismatches'])
    
    # Print summary
    print_summary(results)
    
    logger.info("Evaluation complete!")
    
    return results


if __name__ == "__main__":
    results = main()
