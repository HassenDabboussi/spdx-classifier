"""
Unit tests for preprocessing module.

Run with:
    pytest tests/test_preprocess.py -v
    pytest tests/test_preprocess.py --cov=src.data.preprocess
"""

import pytest
import tempfile
from pathlib import Path
from src.data.preprocess import (
    detect_and_decode,
    normalize_unicode,
    normalize_line_endings,
    normalize_urls,
    normalize_emails,
    normalize_years,
    normalize_whitespace,
    normalize_license_text,
    preprocess_file,
    preprocess_batch,
)


# =============================================================================
# Test Data
# =============================================================================

SAMPLE_LICENSE_TEXT = """MIT License

Copyright (c) 2024 Example Corp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction.

For more information, visit https://example.com or contact support@example.com
"""


# =============================================================================
# Encoding Detection Tests
# =============================================================================

def test_detect_and_decode_utf8():
    """Test detection and decoding of UTF-8 file."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as f:
        f.write("Hello World! 你好世界")
        temp_path = Path(f.name)
    
    try:
        text, encoding, confidence = detect_and_decode(temp_path)
        assert "Hello World" in text
        assert "你好世界" in text
        assert encoding.lower() in ["utf-8", "utf8", "ascii"]
        assert confidence > 0.5
    finally:
        temp_path.unlink()


def test_detect_and_decode_latin1():
    """Test detection and decoding of Latin-1 file."""
    with tempfile.NamedTemporaryFile(mode="wb", delete=False, suffix=".txt") as f:
        f.write("Café résumé".encode("latin-1"))
        temp_path = Path(f.name)
    
    try:
        text, encoding, confidence = detect_and_decode(temp_path)
        assert "Café" in text or "Caf" in text  # May be detected differently
        assert encoding is not None
    finally:
        temp_path.unlink()


def test_detect_and_decode_empty_file():
    """Test handling of empty file."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as f:
        temp_path = Path(f.name)
    
    try:
        text, encoding, confidence = detect_and_decode(temp_path)
        assert text == ""
    finally:
        temp_path.unlink()


# =============================================================================
# Unicode Normalization Tests
# =============================================================================

def test_normalize_unicode_nfkc():
    """Test NFKC Unicode normalization."""
    # Ligature fi (U+FB01) should decompose to f + i
    text = "\ufb01le"  # "ﬁle" with ligature
    normalized = normalize_unicode(text)
    assert normalized == "file"


def test_normalize_unicode_compatibility():
    """Test compatibility character normalization."""
    # Full-width digits should normalize to ASCII
    text = "１２３４５"  # Full-width numbers
    normalized = normalize_unicode(text)
    assert normalized == "12345"


def test_normalize_unicode_idempotent():
    """Test that normalization is idempotent."""
    text = "Hello World 123"
    normalized1 = normalize_unicode(text)
    normalized2 = normalize_unicode(normalized1)
    assert normalized1 == normalized2


# =============================================================================
# Line Ending Normalization Tests
# =============================================================================

def test_normalize_line_endings_crlf():
    """Test conversion of CRLF to LF."""
    text = "Line 1\r\nLine 2\r\nLine 3"
    normalized = normalize_line_endings(text)
    assert normalized == "Line 1\nLine 2\nLine 3"
    assert "\r" not in normalized


def test_normalize_line_endings_cr():
    """Test conversion of CR to LF."""
    text = "Line 1\rLine 2\rLine 3"
    normalized = normalize_line_endings(text)
    assert normalized == "Line 1\nLine 2\nLine 3"


def test_normalize_line_endings_mixed():
    """Test conversion of mixed line endings."""
    text = "Line 1\r\nLine 2\rLine 3\nLine 4"
    normalized = normalize_line_endings(text)
    assert normalized == "Line 1\nLine 2\nLine 3\nLine 4"


# =============================================================================
# URL Normalization Tests
# =============================================================================

def test_normalize_urls_http():
    """Test HTTP URL replacement."""
    text = "Visit http://example.com for details"
    normalized = normalize_urls(text)
    assert normalized == "Visit <URL> for details"


def test_normalize_urls_https():
    """Test HTTPS URL replacement."""
    text = "Visit https://example.com/path/to/page for details"
    normalized = normalize_urls(text)
    assert normalized == "Visit <URL> for details"


def test_normalize_urls_www():
    """Test www. URL replacement."""
    text = "Visit www.example.com for details"
    normalized = normalize_urls(text)
    assert normalized == "Visit <URL> for details"


def test_normalize_urls_multiple():
    """Test multiple URL replacement."""
    text = "See http://a.com and https://b.com and www.c.com"
    normalized = normalize_urls(text)
    assert normalized == "See <URL> and <URL> and <URL>"


# =============================================================================
# Email Normalization Tests
# =============================================================================

def test_normalize_emails_simple():
    """Test simple email replacement."""
    text = "Contact us at support@example.com"
    normalized = normalize_emails(text)
    assert normalized == "Contact us at <EMAIL>"


def test_normalize_emails_complex():
    """Test complex email replacement."""
    text = "Email: user.name+tag@sub.example.co.uk"
    normalized = normalize_emails(text)
    assert normalized == "Email: <EMAIL>"


def test_normalize_emails_multiple():
    """Test multiple email replacement."""
    text = "Contact alice@a.com or bob@b.com"
    normalized = normalize_emails(text)
    assert normalized == "Contact <EMAIL> or <EMAIL>"


# =============================================================================
# Year Normalization Tests
# =============================================================================

def test_normalize_years_single():
    """Test single year replacement."""
    text = "Copyright 2024 Example Corp"
    normalized = normalize_years(text)
    assert normalized == "Copyright <YEAR> Example Corp"


def test_normalize_years_range():
    """Test year range replacement."""
    text = "Copyright 2020-2024 Example Corp"
    normalized = normalize_years(text)
    assert normalized == "Copyright <YEAR>-<YEAR> Example Corp"


def test_normalize_years_historical():
    """Test historical year (1900s)."""
    text = "Founded in 1995"
    normalized = normalize_years(text)
    assert normalized == "Founded in <YEAR>"


def test_normalize_years_preserve_non_years():
    """Test that non-year 4-digit numbers are preserved."""
    text = "Version 1234"
    normalized = normalize_years(text)
    assert normalized == "Version 1234"  # Not in year range


# =============================================================================
# Whitespace Normalization Tests
# =============================================================================

def test_normalize_whitespace_collapse_spaces():
    """Test collapsing multiple spaces."""
    text = "Hello    World     Test"
    normalized = normalize_whitespace(text)
    assert normalized == "Hello World Test"


def test_normalize_whitespace_preserve_structure():
    """Test preserving paragraph structure."""
    text = "Para 1\n\nPara 2\n\n\n\nPara 3"
    normalized = normalize_whitespace(text, preserve_structure=True)
    assert normalized == "Para 1\n\nPara 2\n\nPara 3"


def test_normalize_whitespace_remove_structure():
    """Test removing paragraph structure."""
    text = "Line 1\n\nLine 2\n\nLine 3"
    normalized = normalize_whitespace(text, preserve_structure=False)
    assert normalized == "Line 1\nLine 2\nLine 3"


def test_normalize_whitespace_trailing():
    """Test removal of trailing whitespace."""
    text = "Line 1   \nLine 2  \n  Line 3  "
    normalized = normalize_whitespace(text)
    assert "   \n" not in normalized
    assert normalized.strip() == normalized


# =============================================================================
# Complete Pipeline Tests
# =============================================================================

def test_normalize_license_text_complete():
    """Test complete normalization pipeline."""
    text = """MIT License\r\n\r\nCopyright (c) 2024 Example Corp\r\n\r\nContact: support@example.com\r\nWebsite: https://example.com"""
    
    normalized = normalize_license_text(text)
    
    # Check all transformations applied
    assert "<EMAIL>" in normalized
    assert "<URL>" in normalized
    assert "<YEAR>" in normalized
    assert "\r" not in normalized
    assert "  " not in normalized  # No double spaces


def test_normalize_license_text_flags():
    """Test normalization with flags disabled."""
    text = "Copyright 2024, email: test@example.com, site: https://example.com"
    
    # Disable all optional normalizations
    normalized = normalize_license_text(
        text,
        normalize_urls_flag=False,
        normalize_emails_flag=False,
        normalize_years_flag=False,
    )
    
    assert "2024" in normalized
    assert "test@example.com" in normalized
    assert "https://example.com" in normalized


def test_normalize_license_text_deterministic():
    """Test that normalization is deterministic."""
    text = SAMPLE_LICENSE_TEXT
    
    result1 = normalize_license_text(text)
    result2 = normalize_license_text(text)
    result3 = normalize_license_text(text)
    
    assert result1 == result2 == result3


# =============================================================================
# File Processing Tests
# =============================================================================

def test_preprocess_file_success():
    """Test successful file preprocessing."""
    # Create temp input file
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as f:
        f.write(SAMPLE_LICENSE_TEXT)
        input_path = Path(f.name)
    
    # Create temp output file
    output_path = Path(tempfile.mktemp(suffix=".txt"))
    
    try:
        metadata = preprocess_file(input_path, output_path)
        
        # Check metadata
        assert metadata["success"] is True
        assert metadata["original_encoding"] in ["utf-8", "UTF-8", "ascii", "ASCII"]
        assert metadata["original_size"] > 0
        assert metadata["processed_size"] > 0
        assert metadata["original_lines"] > 0
        
        # Check output file exists
        assert output_path.exists()
        
        # Check output content
        with open(output_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "<EMAIL>" in content
            assert "<URL>" in content
            assert "<YEAR>" in content
    
    finally:
        input_path.unlink()
        if output_path.exists():
            output_path.unlink()


def test_preprocess_file_no_output():
    """Test preprocessing without saving to file."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, suffix=".txt") as f:
        f.write("Hello World")
        input_path = Path(f.name)
    
    try:
        metadata = preprocess_file(input_path)
        
        assert metadata["success"] is True
        assert "output_path" not in metadata
    
    finally:
        input_path.unlink()


def test_preprocess_batch():
    """Test batch preprocessing."""
    # Create temp directory with multiple files
    with tempfile.TemporaryDirectory() as temp_dir:
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        
        # Create test files
        for i in range(3):
            with open(input_dir / f"license_{i}.txt", "w", encoding="utf-8") as f:
                f.write(f"License {i}\nCopyright 2024")
        
        # Process batch
        summary = preprocess_batch(input_dir, output_dir, file_pattern="*.txt")
        
        # Check summary
        assert summary["total_files"] == 3
        assert summary["successful"] == 3
        assert summary["failed"] == 0
        assert len(summary["results"]) == 3
        
        # Check output files exist
        output_files = list(output_dir.glob("*.txt"))
        assert len(output_files) == 3


def test_preprocess_batch_empty_directory():
    """Test batch processing with empty directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        input_dir = Path(temp_dir) / "input"
        output_dir = Path(temp_dir) / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        
        summary = preprocess_batch(input_dir, output_dir)
        
        assert summary["total_files"] == 0
        assert summary["successful"] == 0


# =============================================================================
# Edge Case Tests
# =============================================================================

def test_normalize_empty_text():
    """Test normalization of empty text."""
    result = normalize_license_text("")
    assert result == ""


def test_normalize_whitespace_only():
    """Test normalization of whitespace-only text."""
    result = normalize_license_text("   \n\n\t\t  \n  ")
    assert result == ""


def test_normalize_unicode_edge_cases():
    """Test Unicode normalization edge cases."""
    # Zero-width characters
    text = "Hello\u200bWorld"  # Zero-width space
    normalized = normalize_unicode(text)
    assert normalized == "HelloWorld"


def test_url_in_license_header():
    """Test URL normalization in typical license header."""
    text = """Apache License 2.0
http://www.apache.org/licenses/LICENSE-2.0"""
    
    normalized = normalize_license_text(text)
    assert "<URL>" in normalized
    assert "http://" not in normalized


def test_multiple_copyright_years():
    """Test multiple copyright year handling."""
    text = "Copyright 2020, 2021, 2022, 2023, 2024"
    normalized = normalize_license_text(text)
    expected = "Copyright <YEAR>, <YEAR>, <YEAR>, <YEAR>, <YEAR>"
    assert normalized == expected


# =============================================================================
# Regression Tests
# =============================================================================

def test_preserve_license_structure():
    """Test that license structure is preserved."""
    text = """Section 1.

This is paragraph one.

Section 2.

This is paragraph two."""
    
    normalized = normalize_license_text(text, preserve_structure=True)
    
    # Should have paragraph breaks
    assert "\n\n" in normalized
    # Should not have triple newlines
    assert "\n\n\n" not in normalized


def test_no_data_loss():
    """Test that normalization doesn't lose important content."""
    text = "MIT License - Permission is hereby granted"
    normalized = normalize_license_text(text)
    
    # Key words should still be present
    assert "MIT" in normalized
    assert "Permission" in normalized
    assert "granted" in normalized


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--cov=src.data.preprocess"])
