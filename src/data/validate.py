"""
Validate integrity of downloaded license files.

This module provides functions to check encoding, content validity, and
file integrity for downloaded license texts.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import chardet

from src.config import SCANCODE_DB_DIR, SPDX_OFFICIAL_DIR

logger = logging.getLogger(__name__)


def detect_encoding(file_path: Path, sample_size: int = 10000) -> Optional[str]:
    """
    Detect the encoding of a text file.

    Args:
        file_path: Path to the file
        sample_size: Number of bytes to sample for detection

    Returns:
        Detected encoding as string, or None if detection failed
    """
    try:
        with open(file_path, "rb") as f:
            raw_data = f.read(sample_size)

        result = chardet.detect(raw_data)
        encoding = result.get("encoding")
        confidence = result.get("confidence", 0)

        if encoding and confidence > 0.7:
            logger.debug(f"{file_path.name}: {encoding} (confidence: {confidence:.2f})")
            return encoding
        else:
            logger.warning(
                f"{file_path.name}: Low confidence encoding detection "
                f"({encoding}, confidence: {confidence:.2f})"
            )
            return encoding

    except Exception as e:
        logger.error(f"Failed to detect encoding for {file_path}: {e}")
        return None


def validate_file_content(file_path: Path, min_size: int = 100) -> Tuple[bool, str]:
    """
    Validate that a file has valid content.

    Args:
        file_path: Path to the file
        min_size: Minimum file size in bytes

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check file exists
    if not file_path.exists():
        return False, f"File does not exist: {file_path}"

    # Check file size
    file_size = file_path.stat().st_size
    if file_size == 0:
        return False, f"File is empty: {file_path.name}"

    if file_size < min_size:
        return False, f"File too small ({file_size} bytes): {file_path.name}"

    # Detect encoding
    encoding = detect_encoding(file_path)
    if not encoding:
        return False, f"Could not detect encoding: {file_path.name}"

    # Try to read file with detected encoding
    try:
        with open(file_path, "r", encoding=encoding, errors="replace") as f:
            content = f.read()

        # Check content is not all whitespace
        if not content.strip():
            return False, f"File contains only whitespace: {file_path.name}"

        # Check for common license keywords
        content_lower = content.lower()
        license_keywords = [
            "license",
            "copyright",
            "permission",
            "redistribution",
            "warranty",
            "liability",
        ]

        has_keyword = any(keyword in content_lower for keyword in license_keywords)
        if not has_keyword:
            logger.warning(
                f"{file_path.name}: No common license keywords found (may be a false positive)"
            )

        return True, ""

    except Exception as e:
        return False, f"Failed to read file {file_path.name}: {e}"


def validate_directory(
    directory: Path,
    expected_count: Optional[int] = None,
    file_pattern: str = "*",
) -> Dict[str, any]:
    """
    Validate all files in a directory.

    Args:
        directory: Directory to validate
        expected_count: Expected minimum number of files
        file_pattern: Glob pattern for files to validate

    Returns:
        Dictionary with validation results
    """
    if not directory.exists():
        return {
            "success": False,
            "error": f"Directory does not exist: {directory}",
            "files_checked": 0,
            "files_valid": 0,
            "files_invalid": 0,
            "invalid_files": [],
        }

    files = list(directory.glob(file_pattern))
    files_valid = 0
    files_invalid = 0
    invalid_files = []

    logger.info(f"Validating {len(files)} files in {directory}")

    for file_path in files:
        is_valid, error = validate_file_content(file_path)
        if is_valid:
            files_valid += 1
        else:
            files_invalid += 1
            invalid_files.append({"file": file_path.name, "error": error})
            logger.error(error)

    # Check expected count
    count_check_passed = True
    if expected_count is not None and len(files) < expected_count:
        count_check_passed = False
        logger.warning(f"Expected at least {expected_count} files, found {len(files)}")

    success = files_invalid == 0 and count_check_passed

    results = {
        "success": success,
        "files_checked": len(files),
        "files_valid": files_valid,
        "files_invalid": files_invalid,
        "invalid_files": invalid_files,
        "expected_count": expected_count,
        "count_check_passed": count_check_passed,
    }

    # Log summary
    if success:
        logger.info(f"✓ All {files_valid} files passed validation")
    else:
        logger.error(
            f"✗ Validation failed: {files_invalid} invalid files out of {len(files)}"
        )

    return results


def main():
    """Main entry point for validation script."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Validate downloaded license files")
    parser.add_argument(
        "directory",
        choices=["scancode", "spdx", "all"],
        help="Directory to validate",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        help="Expected minimum number of files",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    results = {}

    if args.directory in ["scancode", "all"]:
        logger.info("=" * 60)
        logger.info("Validating ScanCode license files")
        logger.info("=" * 60)
        results["scancode"] = validate_directory(
            SCANCODE_DB_DIR,
            expected_count=args.expected_count,
            file_pattern="*.LICENSE",
        )

    if args.directory in ["spdx", "all"]:
        logger.info("=" * 60)
        logger.info("Validating SPDX license files")
        logger.info("=" * 60)
        results["spdx"] = validate_directory(
            SPDX_OFFICIAL_DIR,
            expected_count=args.expected_count,
            file_pattern="*.txt",
        )

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        logger.info("=" * 60)
        logger.info("Validation Summary")
        logger.info("=" * 60)
        for source, result in results.items():
            logger.info(f"{source.upper()}:")
            logger.info(f"  Files checked: {result['files_checked']}")
            logger.info(f"  Valid: {result['files_valid']}")
            logger.info(f"  Invalid: {result['files_invalid']}")
            logger.info(f"  Success: {result['success']}")

    # Exit with error code if validation failed
    all_success = all(r["success"] for r in results.values())
    exit(0 if all_success else 1)


if __name__ == "__main__":
    main()
