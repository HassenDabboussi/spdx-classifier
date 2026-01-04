"""
Train/Validation/Test Split Module

Splits the dataset into train/validation/test sets with stratification.

Split ratios: 70% train / 15% validation / 15% test
Random seed: 42 (for reproducibility)
"""

import logging
import json
import argparse
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RANDOM_SEED,
    DATA_DIR,
    DATA_PROCESSED_DIR,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Validate dataset before splitting.
    
    Args:
        df: Input dataset DataFrame
        
    Raises:
        ValueError: If dataset validation fails
    """
    required_columns = ['sample_id', 'spdx_id', 'text']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    if df.empty:
        raise ValueError("Dataset is empty")
    
    if df['text'].isna().any():
        raise ValueError("Dataset contains null text values")
    
    # Check for minimum samples per class
    label_counts = df['spdx_id'].value_counts()
    min_samples = label_counts.min()
    
    if min_samples < 2:
        problematic_classes = label_counts[label_counts < 2].index.tolist()
        raise ValueError(
            f"Some classes have fewer than 2 samples: {problematic_classes}. "
            "Cannot perform stratified split."
        )
    
    logger.info(f"✓ Dataset validation passed")
    logger.info(f"  Total samples: {len(df)}")
    logger.info(f"  Unique labels: {df['spdx_id'].nunique()}")
    logger.info(f"  Samples per class: {min_samples} - {label_counts.max()}")


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Perform stratified train/validation/test split.
    
    Ensures each license class is proportionally represented in all splits.
    
    Args:
        df: Input dataset DataFrame
        train_ratio: Proportion for training set (default: 0.70)
        val_ratio: Proportion for validation set (default: 0.15)
        test_ratio: Proportion for test set (default: 0.15)
        random_seed: Random seed for reproducibility (default: 42)
        
    Returns:
        Tuple of (train_df, val_df, test_df)
        
    Raises:
        ValueError: If ratios don't sum to 1.0 or dataset has insufficient samples
    """
    # Validate ratios
    if not abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        )
    
    # Validate dataset
    validate_dataset(df)
    
    # First split: separate test set
    train_val_ratio = train_ratio + val_ratio
    test_size = test_ratio
    
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['spdx_id'],
        random_state=random_seed,
        shuffle=True,
    )
    
    # Second split: separate validation from train
    val_size_adjusted = val_ratio / train_val_ratio  # Adjust for reduced dataset
    
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size_adjusted,
        stratify=train_val_df['spdx_id'],
        random_state=random_seed,
        shuffle=True,
    )
    
    logger.info(f"✓ Split completed:")
    logger.info(f"  Train: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"  Val:   {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%)")
    logger.info(f"  Test:  {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df


def verify_split_stratification(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """
    Verify that split maintains class distribution.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        
    Returns:
        Dictionary with stratification verification results
    """
    verification_results = {
        'train_class_distribution': train_df['spdx_id'].value_counts().to_dict(),
        'val_class_distribution': val_df['spdx_id'].value_counts().to_dict(),
        'test_class_distribution': test_df['spdx_id'].value_counts().to_dict(),
        'total_classes': train_df['spdx_id'].nunique(),
        'is_stratified': True,
    }
    
    # Check if all classes present in all splits
    train_classes = set(train_df['spdx_id'].unique())
    val_classes = set(val_df['spdx_id'].unique())
    test_classes = set(test_df['spdx_id'].unique())
    
    all_classes = train_classes | val_classes | test_classes
    
    if not (train_classes == val_classes == test_classes == all_classes):
        verification_results['is_stratified'] = False
        verification_results['missing_in_train'] = list(all_classes - train_classes)
        verification_results['missing_in_val'] = list(all_classes - val_classes)
        verification_results['missing_in_test'] = list(all_classes - test_classes)
        logger.warning("⚠ Not all classes present in all splits")
    else:
        logger.info("✓ All classes present in all splits")
    
    return verification_results


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> None:
    """
    Save split datasets to CSV files.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        output_dir: Directory to save CSV files (default: DATA_PROCESSED_DIR)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save CSV files
    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    logger.info(f"✓ Saved train.csv ({len(train_df)} samples)")
    logger.info(f"✓ Saved val.csv ({len(val_df)} samples)")
    logger.info(f"✓ Saved test.csv ({len(test_df)} samples)")


def save_split_info(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    verification_results: dict,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> None:
    """
    Save split information and statistics to JSON.
    
    Args:
        train_df: Training set DataFrame
        val_df: Validation set DataFrame
        test_df: Test set DataFrame
        verification_results: Results from verify_split_stratification()
        output_dir: Directory to save JSON file (default: DATA_PROCESSED_DIR)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    split_info = {
        'random_seed': RANDOM_SEED,
        'split_ratios': {
            'train': TRAIN_RATIO,
            'val': VAL_RATIO,
            'test': TEST_RATIO,
        },
        'split_sizes': {
            'train': len(train_df),
            'val': len(val_df),
            'test': len(test_df),
            'total': len(train_df) + len(val_df) + len(test_df),
        },
        'split_percentages': {
            'train': len(train_df) / (len(train_df) + len(val_df) + len(test_df)) * 100,
            'val': len(val_df) / (len(train_df) + len(val_df) + len(test_df)) * 100,
            'test': len(test_df) / (len(train_df) + len(val_df) + len(test_df)) * 100,
        },
        'verification': verification_results,
    }
    
    split_info_path = output_dir / "split_info.json"
    with open(split_info_path, 'w', encoding='utf-8') as f:
        json.dump(split_info, f, indent=2)
    
    logger.info(f"✓ Saved split_info.json")


def main():
    """Main function to perform dataset splitting."""
    parser = argparse.ArgumentParser(
        description="Split dataset into train/validation/test sets"
    )
    parser.add_argument(
        '--input',
        type=str,
        default=str(DATA_PROCESSED_DIR / 'dataset.csv'),
        help='Path to input dataset CSV'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(DATA_PROCESSED_DIR),
        help='Directory to save split CSV files'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=TRAIN_RATIO,
        help='Training set ratio (default: 0.70)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=VAL_RATIO,
        help='Validation set ratio (default: 0.15)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=TEST_RATIO,
        help='Test set ratio (default: 0.15)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=RANDOM_SEED,
        help='Random seed for reproducibility (default: 42)'
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("Dataset Splitting")
    logger.info("=" * 60)
    
    # Load dataset
    logger.info(f"Loading dataset from {args.input}...")
    df = pd.read_csv(args.input)
    logger.info(f"Loaded {len(df)} samples")
    
    # Perform split
    logger.info(f"Splitting with ratios: {args.train_ratio}/{args.val_ratio}/{args.test_ratio}...")
    train_df, val_df, test_df = stratified_split(
        df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )
    
    # Verify stratification
    logger.info("Verifying stratification...")
    verification_results = verify_split_stratification(train_df, val_df, test_df)
    
    # Save splits
    logger.info("Saving splits...")
    save_splits(train_df, val_df, test_df, output_dir=Path(args.output_dir))
    
    # Save split info
    logger.info("Saving split information...")
    save_split_info(train_df, val_df, test_df, verification_results, output_dir=Path(args.output_dir))
    
    logger.info("=" * 60)
    logger.info("✅ Split complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
