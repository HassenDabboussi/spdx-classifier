"""
Data Quality Validation Module

Validates dataset quality, consistency, and readiness for training.
Generates comprehensive validation reports.
"""

import logging
import json
import hashlib
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import Counter

import pandas as pd
import numpy as np

from src.config import (
    DATA_PROCESSED_DIR,
    TARGET_SPDX_FILE,
    REPORTS_DIR,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_target_licenses() -> List[str]:
    """
    Load target SPDX license IDs from configuration file.
    
    Returns:
        List of target SPDX license IDs
    """
    with open(TARGET_SPDX_FILE, 'r', encoding='utf-8') as f:
        licenses = [line.strip() for line in f if line.strip()]
    return licenses


def validate_spdx_ids(df: pd.DataFrame, target_licenses: List[str]) -> Dict[str, Any]:
    """
    Validate that all SPDX IDs are in the target list.
    
    Args:
        df: Dataset DataFrame
        target_licenses: List of valid SPDX license IDs
        
    Returns:
        Validation result dictionary
    """
    all_spdx_ids = set(df['spdx_id'].unique())
    target_set = set(target_licenses)
    
    unknown_ids = all_spdx_ids - target_set
    missing_ids = target_set - all_spdx_ids
    
    result = {
        'passed': len(unknown_ids) == 0,
        'total_unique_spdx_ids': len(all_spdx_ids),
        'expected_spdx_ids': len(target_set),
        'unknown_spdx_ids': list(unknown_ids),
        'missing_spdx_ids': list(missing_ids),
    }
    
    if result['passed']:
        logger.info("✓ All SPDX IDs are valid")
    else:
        logger.error(f"✗ Found {len(unknown_ids)} unknown SPDX IDs: {unknown_ids}")
    
    return result


def validate_no_empty_texts(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate that no texts are empty or whitespace-only.
    
    Args:
        df: Dataset DataFrame
        
    Returns:
        Validation result dictionary
    """
    # Check for null values
    null_count = df['text'].isna().sum()
    
    # Check for empty strings
    empty_count = (df['text'].str.strip() == '').sum()
    
    total_invalid = null_count + empty_count
    
    result = {
        'passed': total_invalid == 0,
        'null_count': int(null_count),
        'empty_count': int(empty_count),
        'total_invalid': int(total_invalid),
    }
    
    if result['passed']:
        logger.info("✓ No empty or null texts")
    else:
        logger.error(f"✗ Found {total_invalid} empty/null texts (null: {null_count}, empty: {empty_count})")
    
    return result


def validate_text_length_distribution(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate text length distribution and flag outliers.
    
    Args:
        df: Dataset DataFrame
        
    Returns:
        Validation result dictionary with statistics
    """
    text_lengths = df['text'].str.len()
    
    result = {
        'min_length': int(text_lengths.min()),
        'max_length': int(text_lengths.max()),
        'mean_length': float(text_lengths.mean()),
        'median_length': float(text_lengths.median()),
        'std_length': float(text_lengths.std()),
        'q25_length': float(text_lengths.quantile(0.25)),
        'q75_length': float(text_lengths.quantile(0.75)),
    }
    
    # Flag outliers (< Q1 - 1.5*IQR or > Q3 + 1.5*IQR)
    q1 = result['q25_length']
    q3 = result['q75_length']
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = (text_lengths < lower_bound) | (text_lengths > upper_bound)
    result['outlier_count'] = int(outliers.sum())
    result['outlier_percentage'] = float(outliers.sum() / len(df) * 100)
    
    logger.info(f"✓ Text length stats: min={result['min_length']}, "
                f"max={result['max_length']}, mean={result['mean_length']:.0f}")
    logger.info(f"  Outliers: {result['outlier_count']} ({result['outlier_percentage']:.1f}%)")
    
    return result


def check_class_balance(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Check class balance and report imbalance ratio.
    
    Args:
        df: Dataset DataFrame
        
    Returns:
        Validation result dictionary with balance metrics
    """
    class_counts = df['spdx_id'].value_counts()
    
    result = {
        'class_distribution': class_counts.to_dict(),
        'min_samples': int(class_counts.min()),
        'max_samples': int(class_counts.max()),
        'mean_samples': float(class_counts.mean()),
        'median_samples': float(class_counts.median()),
        'imbalance_ratio': float(class_counts.max() / class_counts.min()),
    }
    
    # Flag classes with very few samples
    min_threshold = 10
    low_sample_classes = class_counts[class_counts < min_threshold]
    result['low_sample_classes'] = low_sample_classes.to_dict()
    
    logger.info(f"✓ Class balance: min={result['min_samples']}, "
                f"max={result['max_samples']}, imbalance_ratio={result['imbalance_ratio']:.2f}")
    
    if len(low_sample_classes) > 0:
        logger.warning(f"⚠ {len(low_sample_classes)} classes have < {min_threshold} samples")
    
    return result


def compute_text_hash(text: str) -> str:
    """
    Compute SHA256 hash of text.
    
    Args:
        text: Input text
        
    Returns:
        Hexadecimal hash string
    """
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def verify_no_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Verify no text overlap between train/val/test splits using hashes.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        
    Returns:
        Validation result dictionary
    """
    # Compute hashes
    train_hashes = set(train_df['text'].apply(compute_text_hash))
    val_hashes = set(val_df['text'].apply(compute_text_hash))
    test_hashes = set(test_df['text'].apply(compute_text_hash))
    
    # Check for overlaps
    train_val_overlap = train_hashes & val_hashes
    train_test_overlap = train_hashes & test_hashes
    val_test_overlap = val_hashes & test_hashes
    
    total_overlap = len(train_val_overlap) + len(train_test_overlap) + len(val_test_overlap)
    
    result = {
        'passed': total_overlap == 0,
        'train_val_overlap': len(train_val_overlap),
        'train_test_overlap': len(train_test_overlap),
        'val_test_overlap': len(val_test_overlap),
        'total_overlaps': total_overlap,
    }
    
    if result['passed']:
        logger.info("✓ No data leakage between splits")
    else:
        logger.error(f"✗ Found {total_overlap} text overlaps between splits")
        logger.error(f"  Train-Val: {len(train_val_overlap)}, "
                     f"Train-Test: {len(train_test_overlap)}, "
                     f"Val-Test: {len(val_test_overlap)}")
    
    return result


def validate_split_stratification(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Validate that all classes are represented in all splits.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        
    Returns:
        Validation result dictionary
    """
    train_classes = set(train_df['spdx_id'].unique())
    val_classes = set(val_df['spdx_id'].unique())
    test_classes = set(test_df['spdx_id'].unique())
    
    all_classes = train_classes | val_classes | test_classes
    
    missing_in_train = all_classes - train_classes
    missing_in_val = all_classes - val_classes
    missing_in_test = all_classes - test_classes
    
    passed = len(missing_in_train) == 0 and len(missing_in_val) == 0 and len(missing_in_test) == 0
    
    result = {
        'passed': passed,
        'total_classes': len(all_classes),
        'train_classes': len(train_classes),
        'val_classes': len(val_classes),
        'test_classes': len(test_classes),
        'missing_in_train': list(missing_in_train),
        'missing_in_val': list(missing_in_val),
        'missing_in_test': list(missing_in_test),
    }
    
    if result['passed']:
        logger.info(f"✓ All {len(all_classes)} classes represented in all splits")
    else:
        logger.warning(f"⚠ Some classes missing from splits")
        if missing_in_train:
            logger.warning(f"  Missing in train: {missing_in_train}")
        if missing_in_val:
            logger.warning(f"  Missing in val: {missing_in_val}")
        if missing_in_test:
            logger.warning(f"  Missing in test: {missing_in_test}")
    
    return result


def run_all_validations(
    dataset_path: Path = DATA_PROCESSED_DIR / 'dataset.csv',
    train_path: Path = DATA_PROCESSED_DIR / 'train.csv',
    val_path: Path = DATA_PROCESSED_DIR / 'val.csv',
    test_path: Path = DATA_PROCESSED_DIR / 'test.csv',
) -> Dict[str, Any]:
    """
    Run all validation checks on the dataset.
    
    Args:
        dataset_path: Path to full dataset CSV
        train_path: Path to training set CSV
        val_path: Path to validation set CSV
        test_path: Path to test set CSV
        
    Returns:
        Complete validation report dictionary
    """
    logger.info("=" * 60)
    logger.info("Data Quality Validation")
    logger.info("=" * 60)
    
    # Load datasets
    logger.info("Loading datasets...")
    df = pd.read_csv(dataset_path)
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    logger.info(f"Dataset: {len(df)} samples")
    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Load target licenses
    target_licenses = load_target_licenses()
    
    # Run validations
    logger.info("\n" + "=" * 60)
    logger.info("Running Validations")
    logger.info("=" * 60)
    
    report = {
        'validation_timestamp': pd.Timestamp.now().isoformat(),
        'dataset_info': {
            'total_samples': len(df),
            'train_samples': len(train_df),
            'val_samples': len(val_df),
            'test_samples': len(test_df),
        },
        'validations': {}
    }
    
    # V1: SPDX IDs
    logger.info("\n1. Validating SPDX IDs...")
    report['validations']['spdx_ids'] = validate_spdx_ids(df, target_licenses)
    
    # V2: Empty texts
    logger.info("\n2. Validating text content...")
    report['validations']['empty_texts'] = validate_no_empty_texts(df)
    
    # V3: Text length distribution
    logger.info("\n3. Analyzing text length distribution...")
    report['validations']['text_length'] = validate_text_length_distribution(df)
    
    # V4: Class balance
    logger.info("\n4. Checking class balance...")
    report['validations']['class_balance'] = check_class_balance(df)
    
    # V5: Split leakage
    logger.info("\n5. Verifying no split leakage...")
    report['validations']['split_leakage'] = verify_no_split_leakage(train_df, val_df, test_df)
    
    # V6: Split stratification
    logger.info("\n6. Validating split stratification...")
    report['validations']['split_stratification'] = validate_split_stratification(
        train_df, val_df, test_df
    )
    
    # Overall status
    all_checks_passed = all(
        bool(v.get('passed', True))
        for v in report['validations'].values() 
        if 'passed' in v
    )
    
    report['overall_status'] = 'PASSED' if all_checks_passed else 'FAILED'
    
    logger.info("\n" + "=" * 60)
    if all_checks_passed:
        logger.info("✅ ALL VALIDATIONS PASSED")
    else:
        logger.error("❌ SOME VALIDATIONS FAILED")
    logger.info("=" * 60)
    
    return report


def save_validation_report(report: Dict[str, Any], output_path: Path) -> None:
    """
    Save validation report to JSON file.
    
    Args:
        report: Validation report dictionary
        output_path: Path to save JSON file
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python native types for JSON serialization
    def convert_to_json_serializable(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json_serializable(item) for item in obj]
        else:
            return obj
    
    report_serializable = convert_to_json_serializable(report)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report_serializable, f, indent=2)
    
    logger.info(f"\n✓ Validation report saved to {output_path}")


def main():
    """Main function to run dataset validation."""
    parser = argparse.ArgumentParser(
        description="Validate dataset quality and readiness for training"
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=str(DATA_PROCESSED_DIR / 'dataset.csv'),
        help='Path to full dataset CSV'
    )
    parser.add_argument(
        '--train',
        type=str,
        default=str(DATA_PROCESSED_DIR / 'train.csv'),
        help='Path to training set CSV'
    )
    parser.add_argument(
        '--val',
        type=str,
        default=str(DATA_PROCESSED_DIR / 'val.csv'),
        help='Path to validation set CSV'
    )
    parser.add_argument(
        '--test',
        type=str,
        default=str(DATA_PROCESSED_DIR / 'test.csv'),
        help='Path to test set CSV'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=str(REPORTS_DIR / 'data_validation.json'),
        help='Path to save validation report'
    )
    
    args = parser.parse_args()
    
    # Run validations
    report = run_all_validations(
        dataset_path=Path(args.dataset),
        train_path=Path(args.train),
        val_path=Path(args.val),
        test_path=Path(args.test),
    )
    
    # Save report
    save_validation_report(report, Path(args.output))
    
    # Exit with error code if validations failed
    if report['overall_status'] != 'PASSED':
        exit(1)


if __name__ == "__main__":
    main()
