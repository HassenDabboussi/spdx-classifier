"""
GitHub License Validation Pipeline for SPDX Classifier v2.0.0

Validates collected LICENSE files for quality and prepares them for training.

Quality Checks:
1. Length filtering (min 200, max 50,000 chars)
2. Binary content detection (null bytes)
3. License keyword verification
4. Cross-license deduplication (MD5 hash)
5. Concatenated license detection (multiple headers)

Usage:
    python -m src.data.validate_github --validate
    python -m src.data.validate_github --report
"""

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, asdict
from datetime import datetime

# Project imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import DATA_DIR

# Directories
GITHUB_COLLECTED_DIR = DATA_DIR / "raw" / "licenses" / "github_collected"
VALIDATED_OUTPUT_DIR = DATA_DIR / "processed" / "github_validated"
REPORTS_DIR = DATA_DIR / "processed"

# Validation thresholds
MIN_LENGTH = 200
MAX_LENGTH = 50000
MIN_KEYWORD_MATCHES = 2

# License keywords that should appear in valid license files
LICENSE_KEYWORDS = [
    "license", "licence", "permission", "copyright", "warranty",
    "distribute", "modify", "redistribution", "sublicense",
    "granted", "rights", "terms", "conditions", "software",
    "liability", "damages", "provided", "free", "charge",
    "express", "implied", "merchantability", "fitness",
]

# Patterns that indicate concatenated licenses
CONCATENATION_PATTERNS = [
    r"={10,}",  # Line of equals signs
    r"-{10,}",  # Line of dashes
    r"(?:MIT License|Apache License|GNU General Public License|BSD License).*?(?:MIT License|Apache License|GNU General Public License|BSD License)",
]

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of validating a single license file."""
    file_path: str
    spdx_id: str
    is_valid: bool
    file_size: int
    content_hash: str
    rejection_reason: Optional[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


@dataclass
class ValidationReport:
    """Overall validation report."""
    timestamp: str
    total_files: int
    valid_files: int
    rejected_files: int
    duplicates_removed: int
    by_license: Dict[str, Dict]
    rejection_reasons: Dict[str, int]
    warnings_summary: Dict[str, int]


class GitHubValidator:
    """Validates collected GitHub license files."""
    
    def __init__(self):
        self.results: List[ValidationResult] = []
        self.seen_hashes: Dict[str, str] = {}  # hash -> first file path
        self.duplicates: List[Tuple[str, str]] = []  # (duplicate, original)
        
    def _compute_hash(self, content: str) -> str:
        """Compute MD5 hash of normalized content."""
        normalized = ' '.join(content.lower().split())
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()
    
    def _check_length(self, content: str) -> Tuple[bool, Optional[str]]:
        """Check if content length is within acceptable range."""
        length = len(content)
        if length < MIN_LENGTH:
            return False, f"Too short ({length} chars, min {MIN_LENGTH})"
        if length > MAX_LENGTH:
            return False, f"Too long ({length} chars, max {MAX_LENGTH})"
        return True, None
    
    def _check_binary(self, content: str) -> Tuple[bool, Optional[str]]:
        """Check for binary content (null bytes)."""
        if '\x00' in content:
            return False, "Contains binary content (null bytes)"
        return True, None
    
    def _check_keywords(self, content: str) -> Tuple[bool, Optional[str], List[str]]:
        """Check if content contains license keywords."""
        content_lower = content.lower()
        matches = sum(1 for kw in LICENSE_KEYWORDS if kw in content_lower)
        warnings = []
        
        if matches < MIN_KEYWORD_MATCHES:
            return False, f"Too few license keywords ({matches}, min {MIN_KEYWORD_MATCHES})", warnings
        
        # Warning for very few keywords (might be a stub or partial)
        if matches < 5:
            warnings.append(f"Low keyword count ({matches})")
        
        return True, None, warnings
    
    def _check_concatenation(self, content: str) -> Tuple[bool, List[str]]:
        """Check for concatenated licenses (multiple license texts)."""
        warnings = []
        
        # Count license header occurrences
        header_patterns = [
            r"MIT License",
            r"Apache License",
            r"GNU (General|Lesser|Affero) Public License",
            r"BSD \d-Clause License",
            r"Mozilla Public License",
            r"Creative Commons",
        ]
        
        total_headers = 0
        for pattern in header_patterns:
            matches = len(re.findall(pattern, content, re.IGNORECASE))
            total_headers += matches
        
        if total_headers > 1:
            warnings.append(f"Possible concatenated licenses ({total_headers} headers detected)")
        
        # Check for separator patterns
        for pattern in CONCATENATION_PATTERNS[:2]:  # Just the line patterns
            if re.search(pattern, content):
                warnings.append("Contains potential license separator lines")
                break
        
        return True, warnings  # Don't reject, just warn
    
    def _check_duplicate(self, content: str, file_path: str) -> Tuple[bool, Optional[str]]:
        """Check if this content is a duplicate."""
        content_hash = self._compute_hash(content)
        
        if content_hash in self.seen_hashes:
            original = self.seen_hashes[content_hash]
            self.duplicates.append((file_path, original))
            return False, f"Duplicate of {original}"
        
        self.seen_hashes[content_hash] = file_path
        return True, None
    
    def validate_file(self, file_path: Path, spdx_id: str) -> ValidationResult:
        """Validate a single license file."""
        try:
            content = file_path.read_text(encoding='utf-8', errors='replace')
        except Exception as e:
            return ValidationResult(
                file_path=str(file_path),
                spdx_id=spdx_id,
                is_valid=False,
                file_size=0,
                content_hash="",
                rejection_reason=f"Read error: {e}"
            )
        
        file_size = len(content)
        content_hash = self._compute_hash(content)
        warnings = []
        
        # Check 1: Length
        valid, reason = self._check_length(content)
        if not valid:
            return ValidationResult(
                file_path=str(file_path),
                spdx_id=spdx_id,
                is_valid=False,
                file_size=file_size,
                content_hash=content_hash,
                rejection_reason=reason
            )
        
        # Check 2: Binary content
        valid, reason = self._check_binary(content)
        if not valid:
            return ValidationResult(
                file_path=str(file_path),
                spdx_id=spdx_id,
                is_valid=False,
                file_size=file_size,
                content_hash=content_hash,
                rejection_reason=reason
            )
        
        # Check 3: Keywords
        valid, reason, kw_warnings = self._check_keywords(content)
        warnings.extend(kw_warnings)
        if not valid:
            return ValidationResult(
                file_path=str(file_path),
                spdx_id=spdx_id,
                is_valid=False,
                file_size=file_size,
                content_hash=content_hash,
                rejection_reason=reason
            )
        
        # Check 4: Concatenation (warning only)
        _, concat_warnings = self._check_concatenation(content)
        warnings.extend(concat_warnings)
        
        # Check 5: Duplicate
        valid, reason = self._check_duplicate(content, str(file_path))
        if not valid:
            return ValidationResult(
                file_path=str(file_path),
                spdx_id=spdx_id,
                is_valid=False,
                file_size=file_size,
                content_hash=content_hash,
                rejection_reason=reason
            )
        
        return ValidationResult(
            file_path=str(file_path),
            spdx_id=spdx_id,
            is_valid=True,
            file_size=file_size,
            content_hash=content_hash,
            warnings=warnings
        )
    
    def validate_all(self) -> ValidationReport:
        """Validate all collected GitHub license files."""
        logger.info("Starting validation of GitHub collected licenses...")
        
        if not GITHUB_COLLECTED_DIR.exists():
            logger.error(f"Directory not found: {GITHUB_COLLECTED_DIR}")
            raise FileNotFoundError(f"GitHub collected directory not found: {GITHUB_COLLECTED_DIR}")
        
        self.results = []
        self.seen_hashes = {}
        self.duplicates = []
        
        by_license = defaultdict(lambda: {"total": 0, "valid": 0, "rejected": 0, "warnings": 0})
        rejection_reasons = defaultdict(int)
        warnings_summary = defaultdict(int)
        
        # Process each license directory
        for license_dir in sorted(GITHUB_COLLECTED_DIR.iterdir()):
            if not license_dir.is_dir():
                continue
            
            spdx_id = license_dir.name
            logger.info(f"Validating {spdx_id}...")
            
            for license_file in sorted(license_dir.glob("*.txt")):
                result = self.validate_file(license_file, spdx_id)
                self.results.append(result)
                
                by_license[spdx_id]["total"] += 1
                
                if result.is_valid:
                    by_license[spdx_id]["valid"] += 1
                    if result.warnings:
                        by_license[spdx_id]["warnings"] += 1
                        for warning in result.warnings:
                            warnings_summary[warning.split('(')[0].strip()] += 1
                else:
                    by_license[spdx_id]["rejected"] += 1
                    if result.rejection_reason:
                        # Normalize rejection reason for counting
                        reason_key = result.rejection_reason.split('(')[0].strip()
                        if "Duplicate" in reason_key:
                            reason_key = "Duplicate"
                        rejection_reasons[reason_key] += 1
        
        # Calculate totals
        total_files = len(self.results)
        valid_files = sum(1 for r in self.results if r.is_valid)
        rejected_files = total_files - valid_files
        duplicates_removed = len(self.duplicates)
        
        report = ValidationReport(
            timestamp=datetime.now().isoformat(),
            total_files=total_files,
            valid_files=valid_files,
            rejected_files=rejected_files,
            duplicates_removed=duplicates_removed,
            by_license=dict(by_license),
            rejection_reasons=dict(rejection_reasons),
            warnings_summary=dict(warnings_summary)
        )
        
        logger.info(f"Validation complete: {valid_files}/{total_files} valid ({rejected_files} rejected)")
        
        return report
    
    def copy_valid_files(self) -> int:
        """Copy valid files to the validated output directory."""
        if not self.results:
            logger.warning("No validation results. Run validate_all() first.")
            return 0
        
        # Create output directory
        VALIDATED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        copied = 0
        for result in self.results:
            if not result.is_valid:
                continue
            
            src_path = Path(result.file_path)
            dest_dir = VALIDATED_OUTPUT_DIR / result.spdx_id
            dest_dir.mkdir(exist_ok=True)
            dest_path = dest_dir / src_path.name
            
            shutil.copy2(src_path, dest_path)
            copied += 1
        
        logger.info(f"Copied {copied} valid files to {VALIDATED_OUTPUT_DIR}")
        return copied
    
    def save_report(self, report: ValidationReport) -> Path:
        """Save validation report to JSON file."""
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "github_validation_report.json"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(report), f, indent=2)
        
        logger.info(f"Report saved to {report_path}")
        return report_path
    
    def print_report(self, report: ValidationReport):
        """Print a human-readable validation report."""
        print("\n" + "=" * 60)
        print("GITHUB LICENSE VALIDATION REPORT")
        print("=" * 60)
        print(f"Timestamp: {report.timestamp}")
        print(f"\nTotal Files: {report.total_files}")
        print(f"Valid Files: {report.valid_files} ({100*report.valid_files/report.total_files:.1f}%)")
        print(f"Rejected Files: {report.rejected_files}")
        print(f"Duplicates Removed: {report.duplicates_removed}")
        
        print("\n" + "-" * 60)
        print("BY LICENSE:")
        print("-" * 60)
        print(f"{'License':<25} {'Total':>8} {'Valid':>8} {'Rejected':>8} {'Warnings':>8}")
        print("-" * 60)
        for spdx_id in sorted(report.by_license.keys()):
            stats = report.by_license[spdx_id]
            print(f"{spdx_id:<25} {stats['total']:>8} {stats['valid']:>8} {stats['rejected']:>8} {stats['warnings']:>8}")
        
        if report.rejection_reasons:
            print("\n" + "-" * 60)
            print("REJECTION REASONS:")
            print("-" * 60)
            for reason, count in sorted(report.rejection_reasons.items(), key=lambda x: -x[1]):
                print(f"  {reason}: {count}")
        
        if report.warnings_summary:
            print("\n" + "-" * 60)
            print("WARNINGS SUMMARY:")
            print("-" * 60)
            for warning, count in sorted(report.warnings_summary.items(), key=lambda x: -x[1]):
                print(f"  {warning}: {count}")
        
        print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Validate collected GitHub license files"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation and copy valid files"
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate report without copying files"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress detailed output"
    )
    
    args = parser.parse_args()
    
    if not args.validate and not args.report_only:
        parser.print_help()
        print("\nError: Specify --validate or --report-only")
        sys.exit(1)
    
    validator = GitHubValidator()
    report = validator.validate_all()
    
    if not args.quiet:
        validator.print_report(report)
    
    validator.save_report(report)
    
    if args.validate:
        validator.copy_valid_files()
        print(f"\nValid files copied to: {VALIDATED_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
