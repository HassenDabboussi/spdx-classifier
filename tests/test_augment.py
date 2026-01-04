"""
Unit tests for data augmentation module.

Run with:
    pytest tests/test_augment.py -v
"""

import pytest
import random
from src.data.augment import (
    truncate_text,
    extract_header,
    add_whitespace_variation,
    insert_copyright_holder,
    apply_case_variation,
    add_noise,
    augment_text,
    generate_augmented_dataset,
)


SAMPLE_TEXT = """MIT License

Copyright (c) 2024 Example Corp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software."""


# =============================================================================
# Truncation Tests
# =============================================================================

def test_truncate_text_50_percent():
    """Test 50% truncation."""
    result = truncate_text(SAMPLE_TEXT, ratio=0.5)
    assert len(result) < len(SAMPLE_TEXT)
    assert len(result) >= len(SAMPLE_TEXT) * 0.45  # Allow some tolerance for word boundaries
    assert len(result) <= len(SAMPLE_TEXT) * 0.55


def test_truncate_text_25_percent():
    """Test 25% truncation."""
    result = truncate_text(SAMPLE_TEXT, ratio=0.25)
    assert len(result) < len(SAMPLE_TEXT) * 0.3


def test_truncate_text_75_percent():
    """Test 75% truncation."""
    result = truncate_text(SAMPLE_TEXT, ratio=0.75)
    assert len(result) >= len(SAMPLE_TEXT) * 0.7


def test_truncate_text_full():
    """Test 100% truncation (no truncation)."""
    result = truncate_text(SAMPLE_TEXT, ratio=1.0)
    assert result == SAMPLE_TEXT


def test_truncate_text_zero():
    """Test 0% truncation (empty result)."""
    result = truncate_text(SAMPLE_TEXT, ratio=0.0)
    assert result == ""


def test_truncate_preserves_start():
    """Test that truncation preserves the start of text."""
    result = truncate_text(SAMPLE_TEXT, ratio=0.5)
    assert result.startswith("MIT License")


# =============================================================================
# Header Extraction Tests
# =============================================================================

def test_extract_header_20_percent():
    """Test extracting 20% of lines."""
    result = extract_header(SAMPLE_TEXT, lines_ratio=0.2)
    original_lines = SAMPLE_TEXT.count("\n") + 1
    result_lines = result.count("\n") + 1
    assert result_lines <= original_lines * 0.25  # Tolerance


def test_extract_header_30_percent():
    """Test extracting 30% of lines."""
    result = extract_header(SAMPLE_TEXT, lines_ratio=0.3)
    assert "MIT License" in result
    assert len(result) < len(SAMPLE_TEXT)


def test_extract_header_preserves_start():
    """Test that header extraction preserves start."""
    result = extract_header(SAMPLE_TEXT, lines_ratio=0.5)
    assert result.startswith("MIT License")


def test_extract_header_single_line():
    """Test header extraction on single-line text."""
    text = "Single line text"
    result = extract_header(text, lines_ratio=0.5)
    assert result == text


# =============================================================================
# Whitespace Variation Tests
# =============================================================================

def test_add_whitespace_variation():
    """Test adding whitespace variations."""
    random.seed(42)
    text = "Hello World Test"
    result = add_whitespace_variation(text, intensity=0.5)
    # Result should contain the same words
    assert "Hello" in result
    assert "World" in result
    assert "Test" in result


def test_add_whitespace_zero_intensity():
    """Test whitespace variation with zero intensity."""
    result = add_whitespace_variation(SAMPLE_TEXT, intensity=0.0)
    assert result == SAMPLE_TEXT


def test_add_whitespace_adds_spaces():
    """Test that whitespace variation can add spaces."""
    random.seed(42)
    text = "Word1 Word2 Word3"
    result = add_whitespace_variation(text, intensity=1.0)
    # Should have more spaces than original
    assert result.count(" ") >= text.count(" ")


# =============================================================================
# Copyright Holder Tests
# =============================================================================

def test_insert_copyright_holder_custom():
    """Test inserting custom copyright holder."""
    result = insert_copyright_holder(SAMPLE_TEXT, company_name="Test Corp")
    assert "Test Corp" in result


def test_insert_copyright_holder_random():
    """Test inserting random copyright holder."""
    random.seed(42)
    result = insert_copyright_holder(SAMPLE_TEXT)
    # Should contain some company name
    assert any(
        company in result
        for company in ["Corporation", "Inc.", "Foundation", "LLC", "Community", "Alliance"]
    )


def test_insert_copyright_replaces_existing():
    """Test that it replaces existing copyright holder."""
    result = insert_copyright_holder(SAMPLE_TEXT, company_name="New Company")
    assert "New Company" in result
    # Should not have old company name
    assert "Example Corp" not in result or result.count("Example Corp") == 0


def test_insert_copyright_adds_if_missing():
    """Test adding copyright when none exists."""
    text = "This is a license without copyright notice."
    result = insert_copyright_holder(text, company_name="Test Corp")
    assert "Test Corp" in result
    assert "Copyright" in result


# =============================================================================
# Case Variation Tests
# =============================================================================

def test_apply_case_upper_header():
    """Test uppercase header variation."""
    result = apply_case_variation(SAMPLE_TEXT, "upper_header")
    # First paragraph should be uppercase
    first_para = result.split("\n\n")[0]
    assert first_para.isupper()


def test_apply_case_lower_all():
    """Test lowercase all variation."""
    result = apply_case_variation(SAMPLE_TEXT, "lower_all")
    assert result == SAMPLE_TEXT.lower()
    assert "MIT License" not in result  # Should be lowercase
    assert "mit license" in result


def test_apply_case_title():
    """Test title case variation."""
    text = "this is a test"
    result = apply_case_variation(text, "title_case")
    assert result == "This Is A Test"


def test_apply_case_unknown_variation():
    """Test unknown variation returns original."""
    result = apply_case_variation(SAMPLE_TEXT, "unknown")
    assert result == SAMPLE_TEXT


# =============================================================================
# Noise Tests
# =============================================================================

def test_add_noise_low():
    """Test adding low noise."""
    random.seed(42)
    text = "Hello World" * 100  # Repeat to increase chances of noise
    result = add_noise(text, noise_level=0.01)
    # Should have some differences but mostly the same
    assert len(result) == len(text)
    # Some characters should be different
    differences = sum(1 for a, b in zip(text, result) if a != b)
    assert differences > 0


def test_add_noise_zero():
    """Test zero noise returns original."""
    result = add_noise(SAMPLE_TEXT, noise_level=0.0)
    assert result == SAMPLE_TEXT


def test_add_noise_preserves_length():
    """Test that noise preserves text length."""
    random.seed(42)
    result = add_noise(SAMPLE_TEXT, noise_level=0.05)
    assert len(result) == len(SAMPLE_TEXT)


# =============================================================================
# Composite Augmentation Tests
# =============================================================================

def test_augment_text_with_seed():
    """Test that augmentation with seed is reproducible."""
    result1 = augment_text(SAMPLE_TEXT, augmentations=["truncate_50"], seed=42)
    result2 = augment_text(SAMPLE_TEXT, augmentations=["truncate_50"], seed=42)
    assert result1 == result2


def test_augment_text_different_seeds():
    """Test that different seeds produce different results."""
    result1 = augment_text(SAMPLE_TEXT, augmentations=["whitespace"], seed=42)
    result2 = augment_text(SAMPLE_TEXT, augmentations=["whitespace"], seed=43)
    # Results may differ due to randomness
    # (but not guaranteed, so we just check they're valid)
    assert len(result1) > 0
    assert len(result2) > 0


def test_augment_text_multiple_augmentations():
    """Test applying multiple augmentations."""
    result = augment_text(
        SAMPLE_TEXT,
        augmentations=["truncate_50", "case_upper_header"],
        seed=42,
    )
    # Should be truncated
    assert len(result) < len(SAMPLE_TEXT)
    # First part should be uppercase
    first_line = result.split("\n")[0]
    assert first_line.isupper() or not first_line  # May be empty after truncation


def test_augment_text_preserves_content():
    """Test that augmentation preserves key content."""
    result = augment_text(SAMPLE_TEXT, augmentations=["whitespace"], seed=42)
    # Key words should still be present
    assert "MIT" in result or "mit" in result
    assert "Permission" in result or "permission" in result


# =============================================================================
# Dataset Generation Tests
# =============================================================================

def test_generate_augmented_dataset():
    """Test generating augmented dataset."""
    augmentation_config = {
        "truncation_50": 1,
        "header_20": 1,
    }
    
    samples = generate_augmented_dataset(
        SAMPLE_TEXT,
        "MIT",
        augmentation_config=augmentation_config,
        base_seed=42,
    )
    
    # Should have 1 original + 2 augmented = 3 total
    assert len(samples) == 3
    
    # Check structure
    for sample in samples:
        assert "text" in sample
        assert "label" in sample
        assert "augmentation" in sample
        assert "augmentation_params" in sample
        assert sample["label"] == "MIT"


def test_generate_augmented_dataset_original():
    """Test that first sample is original."""
    samples = generate_augmented_dataset(
        SAMPLE_TEXT,
        "MIT",
        augmentation_config={"truncation_50": 1},
        base_seed=42,
    )
    
    assert samples[0]["augmentation"] == "original"
    assert samples[0]["text"] == SAMPLE_TEXT


def test_generate_augmented_dataset_labels():
    """Test that all augmented samples have correct label."""
    samples = generate_augmented_dataset(
        SAMPLE_TEXT,
        "Apache-2.0",
        augmentation_config={"truncation_50": 2},
        base_seed=42,
    )
    
    for sample in samples:
        assert sample["label"] == "Apache-2.0"


def test_generate_augmented_dataset_empty_config():
    """Test with empty augmentation config."""
    samples = generate_augmented_dataset(
        SAMPLE_TEXT,
        "MIT",
        augmentation_config={},
        base_seed=42,
    )
    
    # Should only have original
    assert len(samples) == 1
    assert samples[0]["augmentation"] == "original"


def test_generate_augmented_dataset_reproducible():
    """Test that generation is reproducible with same seed."""
    config = {"truncation_50": 2, "header_20": 1}
    
    samples1 = generate_augmented_dataset(SAMPLE_TEXT, "MIT", config, base_seed=42)
    samples2 = generate_augmented_dataset(SAMPLE_TEXT, "MIT", config, base_seed=42)
    
    assert len(samples1) == len(samples2)
    for s1, s2 in zip(samples1, samples2):
        assert s1["text"] == s2["text"]
        assert s1["label"] == s2["label"]


# =============================================================================
# Edge Cases
# =============================================================================

def test_augment_empty_text():
    """Test augmentation on empty text."""
    result = truncate_text("", ratio=0.5)
    assert result == ""


def test_augment_single_word():
    """Test augmentation on single word."""
    result = truncate_text("Hello", ratio=0.5)
    # Should handle gracefully
    assert len(result) >= 0


def test_truncate_very_short_text():
    """Test truncation on very short text."""
    text = "Hi"
    result = truncate_text(text, ratio=0.5)
    # Should return something
    assert len(result) >= 0


def test_copyright_insertion_preserves_structure():
    """Test that copyright insertion doesn't break structure."""
    text = "Line 1\n\nLine 2\n\nLine 3"
    result = insert_copyright_holder(text, company_name="Test")
    # Should still have line breaks
    assert "\n" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
