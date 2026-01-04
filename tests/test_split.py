"""
Tests for Train/Val/Test Split Module

Tests stratified splitting, validation, and split information saving.
"""

import pytest
import pandas as pd
import json
from pathlib import Path
from unittest.mock import patch
import tempfile
import shutil

from src.data.split import (
    validate_dataset,
    stratified_split,
    verify_split_stratification,
    save_splits,
    save_split_info,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_dataset():
    """Create a small sample dataset for testing."""
    data = {
        'sample_id': [f'sample_{i}' for i in range(100)],
        'spdx_id': ['MIT'] * 25 + ['Apache-2.0'] * 25 + ['GPL-3.0-only'] * 25 + ['BSD-3-Clause'] * 25,
        'text': [f'License text {i}' for i in range(100)],
    }
    return pd.DataFrame(data)


@pytest.fixture
def temp_output_dir():
    """Create a temporary directory for output files."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    # Cleanup
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


# =============================================================================
# Dataset Validation Tests
# =============================================================================

def test_validate_dataset_success(sample_dataset):
    """Test validation of a valid dataset."""
    # Should not raise any exceptions
    validate_dataset(sample_dataset)


def test_validate_dataset_missing_columns():
    """Test validation fails with missing columns."""
    df = pd.DataFrame({'sample_id': [1, 2, 3]})
    
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(df)


def test_validate_dataset_empty():
    """Test validation fails with empty dataset."""
    df = pd.DataFrame(columns=['sample_id', 'spdx_id', 'text'])
    
    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_dataset(df)


def test_validate_dataset_null_text():
    """Test validation fails with null text values."""
    df = pd.DataFrame({
        'sample_id': ['1', '2', '3'],
        'spdx_id': ['MIT', 'MIT', 'MIT'],
        'text': ['text1', None, 'text3'],
    })
    
    with pytest.raises(ValueError, match="null text values"):
        validate_dataset(df)


def test_validate_dataset_insufficient_samples():
    """Test validation fails when class has fewer than 2 samples."""
    df = pd.DataFrame({
        'sample_id': ['1', '2'],
        'spdx_id': ['MIT', 'Apache-2.0'],
        'text': ['text1', 'text2'],
    })
    
    with pytest.raises(ValueError, match="fewer than 2 samples"):
        validate_dataset(df)


# =============================================================================
# Stratified Split Tests
# =============================================================================

def test_stratified_split_default_ratios(sample_dataset):
    """Test stratified split with default ratios."""
    train_df, val_df, test_df = stratified_split(sample_dataset)
    
    # Check sizes (approximately 70/15/15 - allow for rounding)
    total = len(sample_dataset)
    assert abs(len(train_df) - 0.70 * total) <= 1  # Within 1 of expected
    assert abs(len(val_df) - 0.15 * total) <= 1
    assert abs(len(test_df) - 0.15 * total) <= 1
    
    # Check total
    assert len(train_df) + len(val_df) + len(test_df) == len(sample_dataset)
    
    # Check no overlap
    all_ids = set(train_df['sample_id']) | set(val_df['sample_id']) | set(test_df['sample_id'])
    assert len(all_ids) == len(sample_dataset)


def test_stratified_split_custom_ratios(sample_dataset):
    """Test stratified split with custom ratios."""
    train_df, val_df, test_df = stratified_split(
        sample_dataset,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
    )
    
    # Check sizes (approximately 80/10/10)
    assert len(train_df) == 80
    assert len(val_df) == 10
    assert len(test_df) == 10


def test_stratified_split_invalid_ratios(sample_dataset):
    """Test stratified split fails with invalid ratios."""
    with pytest.raises(ValueError, match="must sum to 1.0"):
        stratified_split(
            sample_dataset,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.2,  # Sum = 1.1
        )


def test_stratified_split_preserves_class_distribution(sample_dataset):
    """Test that stratified split preserves class distribution."""
    train_df, val_df, test_df = stratified_split(sample_dataset, random_seed=42)
    
    # Check that all classes present in all splits
    train_classes = set(train_df['spdx_id'].unique())
    val_classes = set(val_df['spdx_id'].unique())
    test_classes = set(test_df['spdx_id'].unique())
    
    original_classes = set(sample_dataset['spdx_id'].unique())
    
    assert train_classes == original_classes
    assert val_classes == original_classes
    assert test_classes == original_classes


def test_stratified_split_reproducibility(sample_dataset):
    """Test that split is reproducible with same random seed."""
    train1, val1, test1 = stratified_split(sample_dataset, random_seed=42)
    train2, val2, test2 = stratified_split(sample_dataset, random_seed=42)
    
    # Check same samples in each split
    assert set(train1['sample_id']) == set(train2['sample_id'])
    assert set(val1['sample_id']) == set(val2['sample_id'])
    assert set(test1['sample_id']) == set(test2['sample_id'])


def test_stratified_split_different_seeds(sample_dataset):
    """Test that different seeds produce different splits."""
    train1, val1, test1 = stratified_split(sample_dataset, random_seed=42)
    train2, val2, test2 = stratified_split(sample_dataset, random_seed=123)
    
    # Different seeds should produce different splits
    assert set(train1['sample_id']) != set(train2['sample_id'])


# =============================================================================
# Verification Tests
# =============================================================================

def test_verify_split_stratification(sample_dataset):
    """Test verification of stratified splits."""
    train_df, val_df, test_df = stratified_split(sample_dataset, random_seed=42)
    
    results = verify_split_stratification(train_df, val_df, test_df)
    
    assert results['is_stratified'] is True
    assert results['total_classes'] == 4
    assert 'train_class_distribution' in results
    assert 'val_class_distribution' in results
    assert 'test_class_distribution' in results


def test_verify_split_stratification_missing_class():
    """Test verification detects missing classes in splits."""
    # Create splits where one class is missing from validation
    train_df = pd.DataFrame({
        'sample_id': ['1', '2', '3'],
        'spdx_id': ['MIT', 'Apache-2.0', 'GPL-3.0-only'],
        'text': ['t1', 't2', 't3'],
    })
    
    val_df = pd.DataFrame({
        'sample_id': ['4'],
        'spdx_id': ['MIT'],
        'text': ['t4'],
    })
    
    test_df = pd.DataFrame({
        'sample_id': ['5', '6'],
        'spdx_id': ['MIT', 'Apache-2.0'],
        'text': ['t5', 't6'],
    })
    
    results = verify_split_stratification(train_df, val_df, test_df)
    
    assert results['is_stratified'] is False
    assert 'GPL-3.0-only' in results['missing_in_val']


# =============================================================================
# Save Functions Tests
# =============================================================================

def test_save_splits(sample_dataset, temp_output_dir):
    """Test saving splits to CSV files."""
    train_df, val_df, test_df = stratified_split(sample_dataset, random_seed=42)
    
    save_splits(train_df, val_df, test_df, output_dir=temp_output_dir)
    
    # Check files exist
    assert (temp_output_dir / "train.csv").exists()
    assert (temp_output_dir / "val.csv").exists()
    assert (temp_output_dir / "test.csv").exists()
    
    # Check file contents
    loaded_train = pd.read_csv(temp_output_dir / "train.csv")
    assert len(loaded_train) == len(train_df)
    assert set(loaded_train.columns) == set(train_df.columns)


def test_save_split_info(sample_dataset, temp_output_dir):
    """Test saving split information to JSON."""
    train_df, val_df, test_df = stratified_split(sample_dataset, random_seed=42)
    verification_results = verify_split_stratification(train_df, val_df, test_df)
    
    save_split_info(train_df, val_df, test_df, verification_results, output_dir=temp_output_dir)
    
    # Check file exists
    split_info_path = temp_output_dir / "split_info.json"
    assert split_info_path.exists()
    
    # Check file contents
    with open(split_info_path, 'r') as f:
        split_info = json.load(f)
    
    assert 'random_seed' in split_info
    assert 'split_ratios' in split_info
    assert 'split_sizes' in split_info
    assert 'split_percentages' in split_info
    assert 'verification' in split_info
    
    assert split_info['split_sizes']['train'] == len(train_df)
    assert split_info['split_sizes']['val'] == len(val_df)
    assert split_info['split_sizes']['test'] == len(test_df)


# =============================================================================
# Edge Cases
# =============================================================================

def test_split_with_minimal_samples():
    """Test split with minimal number of samples per class."""
    # Need enough samples to ensure each split has at least one of each class
    # With 3 classes and 50/25/25 split, need at least 3*4 = 12 samples
    df = pd.DataFrame({
        'sample_id': [f'{i}' for i in range(12)],
        'spdx_id': ['MIT'] * 4 + ['Apache-2.0'] * 4 + ['GPL-3.0-only'] * 4,
        'text': [f't{i}' for i in range(12)],
    })
    
    # This should work with custom ratios
    train_df, val_df, test_df = stratified_split(
        df,
        train_ratio=0.50,
        val_ratio=0.25,
        test_ratio=0.25,
        random_seed=42,
    )
    
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_split_large_imbalance():
    """Test split with highly imbalanced classes."""
    # 90 samples of one class, 5 samples each of two others
    df = pd.DataFrame({
        'sample_id': [f'sample_{i}' for i in range(100)],
        'spdx_id': ['MIT'] * 90 + ['Apache-2.0'] * 5 + ['GPL-3.0-only'] * 5,
        'text': [f'text {i}' for i in range(100)],
    })
    
    train_df, val_df, test_df = stratified_split(df, random_seed=42)
    
    # All classes should still be present in all splits
    assert 'Apache-2.0' in train_df['spdx_id'].values
    assert 'Apache-2.0' in val_df['spdx_id'].values
    assert 'Apache-2.0' in test_df['spdx_id'].values
    assert 'GPL-3.0-only' in train_df['spdx_id'].values
    assert 'GPL-3.0-only' in val_df['spdx_id'].values
    assert 'GPL-3.0-only' in test_df['spdx_id'].values
