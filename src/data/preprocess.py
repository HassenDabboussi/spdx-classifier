"""
License text preprocessing pipeline.

This module provides comprehensive text preprocessing for license files,
including encoding detection, normalization, and cleaning operations.
"""

import re
import logging
import unicodedata
from pathlib import Path
from typing import Optional, Dict, Tuple
import chardet

logger = logging.getLogger(__name__)


# =============================================================================
# Encoding Detection & Decoding
# =============================================================================

def detect_and_decode(
    file_path: Path,
    sample_size: int = 100000,
    confidence_threshold: float = 0.7,
) -> Tuple[str, str, float]:
    """
    Detect encoding of a file and decode its contents.
    
    Args:
        file_path: Path to the file to decode (str or Path object)
        sample_size: Number of bytes to sample for encoding detection
        confidence_threshold: Minimum confidence required for encoding detection
    
    Returns:
        Tuple of (decoded_text, detected_encoding, confidence)
    
    Raises:
        UnicodeDecodeError: If file cannot be decoded
        ValueError: If encoding confidence is too low
    """
    # Convert to Path object if string
    if isinstance(file_path, str):
        file_path = Path(file_path)
    
    # Read raw bytes
    with open(file_path, "rb") as f:
        raw_data = f.read()
    
# Handle empty files
    if len(raw_data) == 0:
        logger.warning(f"Empty file: {file_path}")
        return "", "utf-8", 1.0
    
    # Detect encoding
    detection_result = chardet.detect(raw_data[:sample_size])
    encoding = detection_result.get("encoding")
    confidence = detection_result.get("confidence", 0.0)
    
    if not encoding:
        raise ValueError(f"Could not detect encoding for {file_path}")
    
    if confidence < confidence_threshold:
        logger.warning(
            f"{file_path.name}: Low confidence encoding detection "
            f"({encoding}, {confidence:.2f})"
        )
    
    # Try to decode with detected encoding
    try:
        text = raw_data.decode(encoding)
        logger.debug(f"{file_path.name}: Decoded as {encoding} (confidence: {confidence:.2f})")
        return text, encoding, confidence
    except UnicodeDecodeError as e:
        # Fallback to UTF-8 with error handling
        logger.warning(f"{file_path.name}: Failed to decode as {encoding}, trying UTF-8")
        try:
            text = raw_data.decode("utf-8", errors="replace")
            return text, "utf-8", 0.5
        except Exception as fallback_error:
            raise UnicodeDecodeError(
                encoding,
                raw_data,
                0,
                len(raw_data),
                f"Failed to decode {file_path}: {e}",
            ) from fallback_error


# =============================================================================
# Text Normalization Functions
# =============================================================================

def normalize_unicode(text: str) -> str:
    """
    Apply Unicode normalization (NFKC) to text and remove zero-width characters.
    
    NFKC normalization:
    - Compatibility decomposition followed by canonical composition
    - Converts variant forms to standard forms (e.g., ﬁ → fi)
    - Recommended for text comparison and matching
    
    Args:
        text: Input text
    
    Returns:
        Unicode-normalized text with zero-width chars removed
    """
    # Normalize to NFKC
    normalized = unicodedata.normalize("NFKC", text)
    
    # Remove zero-width characters
    zero_width_chars = [
        '\u200b',  # Zero-width space
        '\u200c',  # Zero-width non-joiner
        '\u200d',  # Zero-width joiner
        '\ufeff',  # Zero-width no-break space (BOM)
    ]
    for char in zero_width_chars:
        normalized = normalized.replace(char, '')
    
    return normalized


def normalize_line_endings(text: str) -> str:
    """
    Normalize all line endings to Unix-style (LF).
    
    Converts:
    - Windows (CRLF, \\r\\n) → LF (\\n)
    - Old Mac (CR, \\r) → LF (\\n)
    
    Args:
        text: Input text
    
    Returns:
        Text with normalized line endings
    """
    # Replace CRLF with LF
    text = text.replace("\r\n", "\n")
    # Replace remaining CR with LF
    text = text.replace("\r", "\n")
    return text


def normalize_urls(text: str) -> str:
    """
    Replace URLs with a placeholder token.
    
    Matches:
    - http:// and https:// URLs
    - www. prefixed URLs
    - Common TLDs without protocol
    
    Args:
        text: Input text
    
    Returns:
        Text with URLs replaced by <URL>
    """
    # Pattern for HTTP/HTTPS URLs
    url_pattern = r'https?://[^\s<>"\']+'
    text = re.sub(url_pattern, "<URL>", text, flags=re.IGNORECASE)
    
    # Pattern for www. URLs
    www_pattern = r'www\.[^\s<>"\']+'
    text = re.sub(www_pattern, "<URL>", text, flags=re.IGNORECASE)
    
    return text


def normalize_emails(text: str) -> str:
    """
    Replace email addresses with a placeholder token.
    
    Args:
        text: Input text
    
    Returns:
        Text with emails replaced by <EMAIL>
    """
    # Email pattern (simplified but covers most cases)
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    text = re.sub(email_pattern, "<EMAIL>", text)
    return text


def normalize_years(text: str) -> str:
    """
    Replace 4-digit years with a placeholder token.
    
    Replaces years in common ranges (1900-2099) to handle:
    - Copyright years: "Copyright 2024"
    - Year ranges: "2020-2024"
    - Standalone years in legal text
    
    Args:
        text: Input text
    
    Returns:
        Text with years replaced by <YEAR>
    """
    # Match 4-digit years in range 1900-2099
    year_pattern = r'\b(19\d{2}|20\d{2})\b'
    text = re.sub(year_pattern, "<YEAR>", text)
    return text


def normalize_whitespace(text: str, preserve_structure: bool = True) -> str:
    """
    Normalize whitespace in text.
    
    Operations:
    - Collapse multiple spaces to single space
    - Optionally preserve paragraph structure (double newlines)
    - Remove trailing whitespace from lines
    - Remove leading/trailing whitespace from text
    
    Args:
        text: Input text
        preserve_structure: If True, preserve paragraph breaks (double newlines)
    
    Returns:
        Text with normalized whitespace
    """
    # Remove trailing whitespace from each line
    lines = text.split("\n")
    lines = [line.rstrip() for line in lines]
    text = "\n".join(lines)
    
    # Collapse multiple spaces to single space
    text = re.sub(r" {2,}", " ", text)
    
    # Collapse multiple tabs to single space
    text = re.sub(r"\t+", " ", text)
    
    if preserve_structure:
        # Preserve paragraph breaks (double newlines)
        # Collapse 3+ newlines to 2 newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
    else:
        # Collapse all multiple newlines to single newline
        text = re.sub(r"\n{2,}", "\n", text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text


# =============================================================================
# Complete Normalization Pipeline
# =============================================================================

def normalize_license_text(
    text: str,
    normalize_urls_flag: bool = True,
    normalize_emails_flag: bool = True,
    normalize_years_flag: bool = True,
    preserve_structure: bool = True,
) -> str:
    """
    Apply complete normalization pipeline to license text.
    
    Pipeline steps (in order):
    1. Unicode normalization (NFKC)
    2. Line ending normalization (→ LF)
    3. URL replacement (→ <URL>)
    4. Email replacement (→ <EMAIL>)
    5. Year replacement (→ <YEAR>)
    6. Whitespace normalization
    
    Args:
        text: Input license text
        normalize_urls_flag: Whether to replace URLs with placeholder
        normalize_emails_flag: Whether to replace emails with placeholder
        normalize_years_flag: Whether to replace years with placeholder
        preserve_structure: Whether to preserve paragraph breaks
    
    Returns:
        Fully normalized license text
    """
    # Step 1: Unicode normalization
    text = normalize_unicode(text)
    
    # Step 2: Line ending normalization
    text = normalize_line_endings(text)
    
    # Step 3: URL normalization
    if normalize_urls_flag:
        text = normalize_urls(text)
    
    # Step 4: Email normalization
    if normalize_emails_flag:
        text = normalize_emails(text)
    
    # Step 5: Year normalization
    if normalize_years_flag:
        text = normalize_years(text)
    
    # Step 6: Whitespace normalization
    text = normalize_whitespace(text, preserve_structure=preserve_structure)
    
    return text


# =============================================================================
# File Processing Functions
# =============================================================================

def preprocess_file(
    input_path: Path,
    output_path: Optional[Path] = None,
    encoding_confidence_threshold: float = 0.7,
    **normalize_kwargs,
) -> Dict:
    """
    Preprocess a single license file.
    
    Args:
        input_path: Path to input license file
        output_path: Optional path to save preprocessed text (if None, returns only)
        encoding_confidence_threshold: Minimum confidence for encoding detection
        **normalize_kwargs: Additional arguments passed to normalize_license_text
    
    Returns:
        Dictionary with preprocessing metadata:
        - original_encoding: Detected encoding
        - encoding_confidence: Detection confidence
        - original_size: Original file size in bytes
        - processed_size: Processed text size in bytes
        - original_lines: Number of lines in original
        - processed_lines: Number of lines in processed
        - success: Whether preprocessing succeeded
    """
    metadata = {
        "input_path": str(input_path),
        "success": False,
    }
    
    try:
        # Detect and decode
        text, encoding, confidence = detect_and_decode(
            input_path,
            confidence_threshold=encoding_confidence_threshold,
        )
        
        metadata["original_encoding"] = encoding
        metadata["encoding_confidence"] = confidence
        metadata["original_size"] = len(text.encode("utf-8"))
        metadata["original_lines"] = text.count("\n") + 1
        
        # Normalize
        normalized_text = normalize_license_text(text, **normalize_kwargs)
        
        metadata["processed_size"] = len(normalized_text.encode("utf-8"))
        metadata["processed_lines"] = normalized_text.count("\n") + 1
        
        # Save if output path provided
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(normalized_text)
            metadata["output_path"] = str(output_path)
            logger.info(f"✓ Preprocessed {input_path.name} → {output_path.name}")
        
        metadata["success"] = True
        return metadata
        
    except Exception as e:
        logger.error(f"✗ Failed to preprocess {input_path.name}: {e}")
        metadata["error"] = str(e)
        return metadata


def preprocess_batch(
    input_dir: Path,
    output_dir: Path,
    file_pattern: str = "*.txt",
    encoding_confidence_threshold: float = 0.7,
    **normalize_kwargs,
) -> Dict:
    """
    Preprocess all license files in a directory.
    
    Args:
        input_dir: Directory containing input license files
        output_dir: Directory to save preprocessed files
        file_pattern: Glob pattern for input files
        encoding_confidence_threshold: Minimum confidence for encoding detection
        **normalize_kwargs: Additional arguments passed to normalize_license_text
    
    Returns:
        Dictionary with batch processing summary:
        - total_files: Total number of files found
        - successful: Number of successfully processed files
        - failed: Number of failed files
        - results: List of per-file metadata dictionaries
    """
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Find all matching files
    files = list(input_dir.glob(file_pattern))
    
    logger.info(f"Found {len(files)} files matching pattern '{file_pattern}' in {input_dir}")
    
    results = []
    successful = 0
    failed = 0
    
    for file_path in files:
        # Generate output path (preserve filename)
        output_path = output_dir / file_path.name
        
        # Process file
        metadata = preprocess_file(
            file_path,
            output_path,
            encoding_confidence_threshold=encoding_confidence_threshold,
            **normalize_kwargs,
        )
        
        results.append(metadata)
        
        if metadata["success"]:
            successful += 1
        else:
            failed += 1
    
    summary = {
        "total_files": len(files),
        "successful": successful,
        "failed": failed,
        "results": results,
    }
    
    logger.info(f"Batch processing complete: {successful}/{len(files)} successful, {failed} failed")
    
    return summary


# =============================================================================
# CLI Interface
# =============================================================================

def main():
    """Command-line interface for preprocessing."""
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="Preprocess license text files")
    parser.add_argument(
        "input",
        type=Path,
        help="Input file or directory",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output file or directory",
    )
    parser.add_argument(
        "--pattern",
        default="*.txt",
        help="File pattern for batch processing (default: *.txt)",
    )
    parser.add_argument(
        "--no-urls",
        action="store_true",
        help="Don't normalize URLs",
    )
    parser.add_argument(
        "--no-emails",
        action="store_true",
        help="Don't normalize emails",
    )
    parser.add_argument(
        "--no-years",
        action="store_true",
        help="Don't normalize years",
    )
    parser.add_argument(
        "--no-structure",
        action="store_true",
        help="Don't preserve paragraph structure",
    )
    parser.add_argument(
        "--json",
        type=Path,
        help="Save processing metadata to JSON file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    
    # Prepare normalization kwargs
    normalize_kwargs = {
        "normalize_urls_flag": not args.no_urls,
        "normalize_emails_flag": not args.no_emails,
        "normalize_years_flag": not args.no_years,
        "preserve_structure": not args.no_structure,
    }
    
    # Process
    if args.input.is_file():
        # Single file
        logger.info(f"Preprocessing single file: {args.input}")
        metadata = preprocess_file(args.input, args.output, **normalize_kwargs)
        
        if args.json:
            with open(args.json, "w") as f:
                json.dump(metadata, f, indent=2)
        
        if metadata["success"]:
            logger.info("✅ Preprocessing complete")
        else:
            logger.error("❌ Preprocessing failed")
            exit(1)
    
    elif args.input.is_dir():
        # Batch processing
        logger.info(f"Preprocessing directory: {args.input}")
        summary = preprocess_batch(
            args.input,
            args.output,
            file_pattern=args.pattern,
            **normalize_kwargs,
        )
        
        if args.json:
            with open(args.json, "w") as f:
                json.dump(summary, f, indent=2)
        
        logger.info(f"✅ Batch preprocessing complete: {summary['successful']}/{summary['total_files']} files")
    
    else:
        logger.error(f"Input path does not exist: {args.input}")
        exit(1)


if __name__ == "__main__":
    main()
