"""
Build licenses manifest CSV from raw license files.

This module scans all license directories and creates a comprehensive
manifest CSV file with metadata for each license file.
"""

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import csv

import chardet

from src.config import (
    SPDX_OFFICIAL_DIR,
    SCANCODE_DB_DIR,
    GITHUB_COLLECTED_DIR,
    LICENSES_MANIFEST_FILE,
    load_target_licenses,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def detect_encoding(file_path: Path, sample_size: int = 10000) -> str:
    """Detect file encoding using chardet."""
    with open(file_path, "rb") as f:
        raw_data = f.read(sample_size)
    result = chardet.detect(raw_data)
    return result.get("encoding", "unknown")


def extract_spdx_id_from_filename(filename: str, source: str) -> Optional[str]:
    """
    Extract SPDX ID from filename.
    
    Args:
        filename: Name of the license file
        source: Data source (spdx_official or scancode_db)
    
    Returns:
        SPDX ID or None if not extractable
    """
    if source == "spdx_official":
        # SPDX files: MIT.txt -> MIT
        return filename.replace(".txt", "")
    elif source == "scancode_db":
        # ScanCode files: mit.LICENSE -> need to look up in mapping
        # For now, we'll use the filename without extension
        return filename.replace(".LICENSE", "").upper()
    return None


def load_scancode_license_mapping() -> Dict[str, str]:
    """
    Load mapping of ScanCode license keys to SPDX IDs.
    
    This would ideally come from the ScanCode index, but for now
    we'll create a basic mapping based on common patterns.
    """
    # Comprehensive mapping based on ScanCode key patterns
    mapping = {
        # MIT variants
        "mit": "MIT",
        "mit-0": "MIT-0",
        
        # Apache
        "apache-2.0": "Apache-2.0",
        
        # GPL family
        "gpl-2.0": "GPL-2.0-only",
        "gpl-2.0-plus": "GPL-2.0-or-later",
        "gpl-3.0": "GPL-3.0-only",
        "gpl-3.0-plus": "GPL-3.0-or-later",
        
        # LGPL family
        "lgpl-2.1": "LGPL-2.1-only",
        "lgpl-2.1-plus": "LGPL-2.1-or-later",
        "lgpl-3.0": "LGPL-3.0-only",
        "lgpl-3.0-plus": "LGPL-3.0-or-later",
        
        # AGPL
        "agpl-3.0": "AGPL-3.0-only",
        "agpl-3.0-plus": "AGPL-3.0-or-later",
        
        # BSD family
        "bsd-1-clause": "BSD-1-Clause",
        "bsd-2-clause": "BSD-2-Clause",
        "bsd-simplified": "BSD-2-Clause",
        "bsd-3-clause": "BSD-3-Clause",
        "bsd-new": "BSD-3-Clause",
        "bsd-3-clause-clear": "BSD-3-Clause-Clear",
        "bsd-zero": "0BSD",
        
        # ISC
        "isc": "ISC",
        
        # Mozilla family
        "mpl-1.1": "MPL-1.1",
        "mpl-2.0": "MPL-2.0",
        
        # Eclipse
        "epl-2.0": "EPL-2.0",
        
        # Creative Commons
        "cc0-1.0": "CC0-1.0",
        "cc-by-3.0": "CC-BY-3.0",
        "cc-by-4.0": "CC-BY-4.0",
        "cc-by-sa-4.0": "CC-BY-SA-4.0",
        
        # Unlicense / Public Domain
        "unlicense": "Unlicense",
        "wtfpl-2.0": "WTFPL",
        
        # Python
        "python": "Python-2.0",
        "python-2.0": "Python-2.0",
        
        # Other permissive
        "zlib": "Zlib",
        "bsl-1.0": "BSL-1.0",
        "boost-1.0": "BSL-1.0",
        "postgresql": "PostgreSQL",
        "blueoak-1.0.0": "BlueOak-1.0.0",
        "mulanpsl-2.0": "MulanPSL-2.0",
        
        # Weak copyleft
        "eupl-1.2": "EUPL-1.2",
        "osl-3.0": "OSL-3.0",
        "afl-3.0": "AFL-3.0",
        "cpl-1.0": "CPL-1.0",
        "cddl-1.0": "CDDL-1.0",
        "cddl-1.1": "CDDL-1.1",
        
        # Other
        "artistic-2.0": "Artistic-2.0",
        "odbl-1.0": "ODbL-1.0",
        "openssl-ssleay": "OpenSSL",
        "ofl-1.1": "OFL-1.1",
        "ms-pl": "MS-PL",
        "php-3.0": "PHP-3.0",
        
        # Source available
        "bsl-1.1": "BUSL-1.1",
        "mongodb-sspl-1.0": "SSPL-1.0",
    }
    return mapping


def scan_license_directory(
    directory: Path,
    source: str,
    file_pattern: str,
    spdx_mapping: Optional[Dict[str, str]] = None,
) -> List[Dict]:
    """
    Scan a directory and collect license file metadata.
    
    Args:
        directory: Path to directory
        source: Data source identifier
        file_pattern: Glob pattern for license files
        spdx_mapping: Optional mapping of filenames to SPDX IDs
    
    Returns:
        List of license file metadata dictionaries
    """
    if not directory.exists():
        logger.warning(f"Directory does not exist: {directory}")
        return []

    files = list(directory.glob(file_pattern))
    logger.info(f"Found {len(files)} files in {directory}")

    manifest_entries = []

    for file_path in files:
        filename = file_path.name
        
        # Extract SPDX ID
        if source == "scancode_db" and spdx_mapping:
            license_key = filename.replace(".LICENSE", "").lower()
            spdx_id = spdx_mapping.get(license_key)
        else:
            spdx_id = extract_spdx_id_from_filename(filename, source)

        # Compute metadata
        file_size = file_path.stat().st_size
        sha256 = compute_sha256(file_path)
        encoding = detect_encoding(file_path)
        
        entry = {
            "file_id": len(manifest_entries) + 1,
            "spdx_id": spdx_id if spdx_id else "UNKNOWN",
            "source": source,
            "file_path": str(file_path.relative_to(Path.cwd())),
            "filename": filename,
            "encoding": encoding,
            "file_size": file_size,
            "sha256": sha256,
            "collected_date": datetime.now().strftime("%Y-%m-%d"),
        }
        
        manifest_entries.append(entry)

    return manifest_entries


def validate_manifest(manifest_entries: List[Dict], target_licenses: set) -> bool:
    """
    Validate manifest entries.
    
    Args:
        manifest_entries: List of manifest entries
        target_licenses: Set of target SPDX IDs (or list - will be converted to set)
    
    Returns:
        True if validation passed
    """
    # Convert to set if needed
    if isinstance(target_licenses, list):
        target_licenses = set(target_licenses)
    # Check for unknown SPDX IDs
    unknown_ids = [
        entry["spdx_id"]
        for entry in manifest_entries
        if entry["spdx_id"] == "UNKNOWN"
    ]
    if unknown_ids:
        logger.warning(f"Found {len(unknown_ids)} entries with UNKNOWN SPDX ID")

    # Check coverage of target licenses
    spdx_ids_in_manifest = {
        entry["spdx_id"]
        for entry in manifest_entries
        if entry["spdx_id"] != "UNKNOWN"
    }
    
    missing_licenses = target_licenses - spdx_ids_in_manifest
    if missing_licenses:
        logger.warning(f"Target licenses missing from manifest: {missing_licenses}")

    extra_licenses = spdx_ids_in_manifest - target_licenses
    if extra_licenses:
        logger.info(f"Additional licenses in manifest (not in target list): {len(extra_licenses)}")

    logger.info(f"Manifest coverage: {len(spdx_ids_in_manifest)} unique SPDX IDs")
    logger.info(f"Target licenses covered: {len(target_licenses & spdx_ids_in_manifest)}/{len(target_licenses)}")

    return len(unknown_ids) == 0 and len(missing_licenses) == 0


def build_manifest() -> List[Dict]:
    """
    Build complete license manifest from all sources.
    
    Returns:
        List of all license file entries
    """
    all_entries = []
    
    # Load ScanCode mapping
    scancode_mapping = load_scancode_license_mapping()
    
    # Scan SPDX official
    logger.info("=" * 60)
    logger.info("Scanning SPDX official licenses")
    logger.info("=" * 60)
    spdx_entries = scan_license_directory(
        SPDX_OFFICIAL_DIR,
        source="spdx_official",
        file_pattern="*.txt",
    )
    all_entries.extend(spdx_entries)
    
    # Scan ScanCode
    logger.info("=" * 60)
    logger.info("Scanning ScanCode LicenseDB")
    logger.info("=" * 60)
    scancode_entries = scan_license_directory(
        SCANCODE_DB_DIR,
        source="scancode_db",
        file_pattern="*.LICENSE",
        spdx_mapping=scancode_mapping,
    )
    all_entries.extend(scancode_entries)
    
    # Scan GitHub collected samples (v2.0.0)
    if GITHUB_COLLECTED_DIR.exists():
        logger.info("=" * 60)
        logger.info("Scanning GitHub collected licenses")
        logger.info("=" * 60)
        github_entries = scan_github_collected_directory(GITHUB_COLLECTED_DIR)
        all_entries.extend(github_entries)
    else:
        logger.info("No GitHub collected samples found (run github_collector.py first)")
    
    # Re-number file_ids sequentially
    for idx, entry in enumerate(all_entries, start=1):
        entry["file_id"] = idx
    
    return all_entries


def scan_github_collected_directory(base_dir: Path) -> List[Dict]:
    """
    Scan GitHub collected license samples organized by SPDX ID.
    
    Structure: github_collected/<SPDX-ID>/<repo>_<hash>.txt
    
    Args:
        base_dir: Base directory containing SPDX subdirectories
        
    Returns:
        List of manifest entries
    """
    entries = []
    
    if not base_dir.exists():
        return entries
    
    for spdx_dir in base_dir.iterdir():
        if not spdx_dir.is_dir():
            continue
        
        spdx_id = spdx_dir.name  # Directory name is SPDX ID
        
        for license_file in spdx_dir.glob("*.txt"):
            file_size = license_file.stat().st_size
            sha256 = compute_sha256(license_file)
            encoding = detect_encoding(license_file)
            
            entry = {
                "file_id": len(entries) + 1,
                "spdx_id": spdx_id,
                "source": "github_collected",
                "file_path": str(license_file.relative_to(Path.cwd())),
                "filename": license_file.name,
                "encoding": encoding,
                "file_size": file_size,
                "sha256": sha256,
                "collected_date": datetime.now().strftime("%Y-%m-%d"),
            }
            entries.append(entry)
    
    logger.info(f"Found {len(entries)} GitHub collected license files")
    return entries


def save_manifest(manifest_entries: List[Dict], output_file: Path):
    """Save manifest to CSV file."""
    if not manifest_entries:
        logger.error("No manifest entries to save")
        return

    # Ensure output directory exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Write CSV
    fieldnames = [
        "file_id",
        "spdx_id",
        "source",
        "file_path",
        "filename",
        "encoding",
        "file_size",
        "sha256",
        "collected_date",
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_entries)

    logger.info(f"✓ Manifest saved to {output_file}")
    logger.info(f"  Total entries: {len(manifest_entries)}")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Build license manifest CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=LICENSES_MANIFEST_FILE,
        help="Output CSV file path",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate manifest against target licenses",
    )

    args = parser.parse_args()

    # Build manifest
    logger.info("Building license manifest...")
    manifest_entries = build_manifest()

    # Validate if requested
    if args.validate:
        logger.info("=" * 60)
        logger.info("Validating manifest")
        logger.info("=" * 60)
        target_licenses = load_target_licenses()
        validation_passed = validate_manifest(manifest_entries, target_licenses)
        if not validation_passed:
            logger.warning("Validation found issues (see warnings above)")

    # Save manifest
    logger.info("=" * 60)
    logger.info("Saving manifest")
    logger.info("=" * 60)
    save_manifest(manifest_entries, args.output)

    logger.info("=" * 60)
    logger.info("✅ Manifest generation complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
