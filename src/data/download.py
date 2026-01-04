"""
Download license texts from ScanCode LicenseDB.

This module provides functionality to download license texts from the ScanCode
LicenseDB API, matching against a predefined list of target SPDX identifiers.

Usage:
    python -m src.data.download scancode
    python -m src.data.download spdx
    python -m src.data.download all
"""

import logging
import os
import sys
from pathlib import Path
from typing import Set, List, Dict, Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    TARGET_SPDX_FILE,
    SCANCODE_DB_DIR,
    SPDX_OFFICIAL_DIR,
    load_target_licenses,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# API URLs
SCANCODE_INDEX_URL = "https://scancode-licensedb.aboutcode.org/index.json"
SCANCODE_LICENSE_URL_TEMPLATE = "https://scancode-licensedb.aboutcode.org/{license_key}.LICENSE"
SPDX_LICENSE_URL_TEMPLATE = "https://raw.githubusercontent.com/spdx/license-list-data/main/text/{spdx_id}.txt"


def create_session_with_retries(
    retries: int = 3,
    backoff_factor: float = 0.3,
    status_forcelist: tuple = (500, 502, 503, 504),
) -> requests.Session:
    """
    Create a requests session with retry logic.

    Args:
        retries: Number of retry attempts
        backoff_factor: Backoff factor for exponential backoff
        status_forcelist: HTTP status codes to retry on

    Returns:
        Configured requests.Session object
    """
    session = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def download_scancode_licenses(
    target_licenses: Set[str], output_dir: Path, session: Optional[requests.Session] = None
) -> Dict[str, bool]:
    """
    Download license texts from ScanCode LicenseDB.

    Args:
        target_licenses: Set of target SPDX license IDs
        output_dir: Directory to save downloaded licenses
        session: Optional requests session (creates new one if None)

    Returns:
        Dictionary mapping license_key to download success status
    """
    if session is None:
        session = create_session_with_retries()

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading ScanCode license index from {SCANCODE_INDEX_URL}")

    try:
        response = session.get(SCANCODE_INDEX_URL, timeout=30)
        response.raise_for_status()
        index_data = response.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to download ScanCode index: {e}")
        return {}

    logger.info(f"ScanCode index contains {len(index_data)} entries")

    # Match target SPDX IDs to ScanCode license keys
    matched_licenses = []
    for entry in index_data:
        spdx_key = entry.get("spdx_license_key")
        license_key = entry.get("license_key")

        if not spdx_key or not license_key:
            continue

        if spdx_key in target_licenses:
            matched_licenses.append((spdx_key, license_key))

    logger.info(f"Matched {len(matched_licenses)} licenses to target list")

    # Download each license text
    download_results = {}
    for spdx_id, license_key in matched_licenses:
        url = SCANCODE_LICENSE_URL_TEMPLATE.format(license_key=license_key)
        output_path = output_dir / f"{license_key}.LICENSE"

        try:
            logger.info(f"Downloading {license_key} (SPDX: {spdx_id})...")
            response = session.get(url, timeout=30)
            response.raise_for_status()

            # Write to file
            with open(output_path, "wb") as f:
                f.write(response.content)

            # Validate file is non-empty
            if output_path.stat().st_size == 0:
                logger.warning(f"Downloaded file is empty: {license_key}")
                download_results[license_key] = False
            else:
                logger.info(f"✓ Successfully downloaded {license_key} ({output_path.stat().st_size} bytes)")
                download_results[license_key] = True

        except requests.exceptions.RequestException as e:
            logger.error(f"✗ Failed to download {license_key}: {e}")
            download_results[license_key] = False

    return download_results


def download_spdx_licenses(
    target_licenses: Set[str], output_dir: Path, session: Optional[requests.Session] = None
) -> Dict[str, bool]:
    """
    Download official SPDX license texts from SPDX GitHub repository.

    Args:
        target_licenses: Set of target SPDX license IDs
        output_dir: Directory to save downloaded licenses
        session: Optional requests session (creates new one if None)

    Returns:
        Dictionary mapping SPDX ID to download success status
    """
    if session is None:
        session = create_session_with_retries()

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Downloading {len(target_licenses)} SPDX official license texts")

    download_results = {}
    for spdx_id in target_licenses:
        url = SPDX_LICENSE_URL_TEMPLATE.format(spdx_id=spdx_id)
        output_path = output_dir / f"{spdx_id}.txt"

        try:
            logger.info(f"Downloading {spdx_id}...")
            response = session.get(url, timeout=30)
            response.raise_for_status()

            # Write to file
            with open(output_path, "wb") as f:
                f.write(response.content)

            # Validate file is non-empty
            if output_path.stat().st_size == 0:
                logger.warning(f"Downloaded file is empty: {spdx_id}")
                download_results[spdx_id] = False
            else:
                logger.info(f"✓ Successfully downloaded {spdx_id} ({output_path.stat().st_size} bytes)")
                download_results[spdx_id] = True

        except requests.exceptions.RequestException as e:
            logger.error(f"✗ Failed to download {spdx_id}: {e}")
            download_results[spdx_id] = False

    return download_results


def validate_downloads(output_dir: Path, expected_count: int) -> bool:
    """
    Validate that downloads completed successfully.

    Args:
        output_dir: Directory containing downloaded files
        expected_count: Minimum expected number of files

    Returns:
        True if validation passed, False otherwise
    """
    if not output_dir.exists():
        logger.error(f"Output directory does not exist: {output_dir}")
        return False

    files = list(output_dir.glob("*"))
    file_count = len(files)

    logger.info(f"Found {file_count} files in {output_dir}")

    if file_count < expected_count:
        logger.warning(f"Expected at least {expected_count} files, found {file_count}")
        return False

    # Check for empty files
    empty_files = [f for f in files if f.stat().st_size == 0]
    if empty_files:
        logger.warning(f"Found {len(empty_files)} empty files:")
        for f in empty_files:
            logger.warning(f"  - {f.name}")
        return False

    logger.info("✓ Download validation passed")
    return True


def main():
    """Main entry point for download script."""
    import argparse

    parser = argparse.ArgumentParser(description="Download license texts from various sources")
    parser.add_argument(
        "source",
        choices=["scancode", "spdx", "all"],
        help="Data source to download from",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate downloads after completion",
    )

    args = parser.parse_args()

    # Load target licenses
    target_licenses = load_target_licenses()
    logger.info(f"Loaded {len(target_licenses)} target SPDX license IDs")

    # Create session with retries
    session = create_session_with_retries()

    # Download based on source
    if args.source in ["scancode", "all"]:
        logger.info("=" * 60)
        logger.info("Downloading ScanCode LicenseDB texts")
        logger.info("=" * 60)
        scancode_results = download_scancode_licenses(
            target_licenses, SCANCODE_DB_DIR, session
        )
        success_count = sum(1 for v in scancode_results.values() if v)
        logger.info(f"ScanCode: {success_count}/{len(scancode_results)} downloads successful")

        if args.validate:
            validate_downloads(SCANCODE_DB_DIR, len(target_licenses))

    if args.source in ["spdx", "all"]:
        logger.info("=" * 60)
        logger.info("Downloading SPDX official license texts")
        logger.info("=" * 60)
        spdx_results = download_spdx_licenses(
            target_licenses, SPDX_OFFICIAL_DIR, session
        )
        success_count = sum(1 for v in spdx_results.values() if v)
        logger.info(f"SPDX: {success_count}/{len(spdx_results)} downloads successful")

        if args.validate:
            validate_downloads(SPDX_OFFICIAL_DIR, len(target_licenses))

    logger.info("=" * 60)
    logger.info("✅ Download process complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
