"""
License Augmentation Pipeline for SPDX Classifier v2.0.0

Implements tiered augmentation strategy to reach target sample counts
for all 47 license classes.

Tiers:
- Tier A (Heavy): 0-15 samples - Aggressive augmentation to reach 50
- Tier B (Medium): 15-35 samples - Moderate augmentation to reach 50
- Tier C (Light): 50 samples - GitHub-collected only, minimal augmentation

Augmentation Techniques:
1. Truncation variants (25%, 50%, 75%, 90%, full)
2. Whitespace normalization variants
3. Copyright holder substitutions
4. Comment wrapping (C-style, Python, Shell)
5. Line ending variations (Unix, Windows, Mac)

Usage:
    python -m src.data.augment_licenses --augment
    python -m src.data.augment_licenses --preview
"""

import argparse
import hashlib
import json
import logging
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime

# Project imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import DATA_DIR

# Directories
GITHUB_VALIDATED_DIR = DATA_DIR / "processed" / "github_validated"
GITHUB_COLLECTED_DIR = DATA_DIR / "raw" / "licenses" / "github_collected"
SPDX_DIR = DATA_DIR / "raw" / "licenses" / "spdx_official"
SCANCODE_DIR = DATA_DIR / "raw" / "licenses" / "scancode_db"
AUGMENTED_OUTPUT_DIR = DATA_DIR / "processed" / "augmented"
REPORTS_DIR = DATA_DIR / "processed"

# Targets per tier
TARGET_SAMPLES = 50  # Target per license
MIN_SAMPLES = 30     # Minimum acceptable

# Tier definitions (sample count thresholds)
TIER_A_MAX = 15      # Heavy augmentation needed
TIER_B_MAX = 35      # Medium augmentation needed

# SPDX ID to ScanCode key mappings
SPDX_TO_SCANCODE = {
    "MIT": "mit",
    "Apache-2.0": "apache-2.0",
    "GPL-3.0-or-later": "gpl-3.0-plus",
    "GPL-3.0-only": "gpl-3.0",
    "BSD-3-Clause": "bsd-new",
    "BSD-2-Clause": "bsd-simplified",
    "GPL-2.0-or-later": "gpl-2.0-plus",
    "GPL-2.0-only": "gpl-2.0",
    "ISC": "isc",
    "LGPL-2.1-or-later": "lgpl-2.1-plus",
    "LGPL-2.1-only": "lgpl-2.1",
    "LGPL-3.0-or-later": "lgpl-3.0-plus",
    "LGPL-3.0-only": "lgpl-3.0",
    "OFL-1.1": "ofl-1.1",
    "CC-BY-SA-4.0": "cc-by-sa-4.0",
    "Unlicense": "unlicense",
    "CC0-1.0": "cc0-1.0",
    "MPL-2.0": "mpl-2.0",
    "PostgreSQL": "postgresql",
    "Zlib": "zlib",
    "0BSD": "bsd-zero",
    "AGPL-3.0-or-later": "agpl-3.0-plus",
    "AGPL-3.0-only": "agpl-3.0",
    "Python-2.0": "python",
    "MS-PL": "ms-pl",
    "MIT-0": "mit-0",
    "BSD-1-Clause": "bsd-1-clause",
    "CC-BY-4.0": "cc-by-4.0",
    "CC-BY-3.0": "cc-by-3.0",
    "Artistic-2.0": "artistic-2.0",
    "EPL-2.0": "epl-2.0",
    "CDDL-1.0": "cddl-1.0",
    "AFL-3.0": "afl-3.0",
    "CPL-1.0": "cpl-1.0",
    "OSL-3.0": "osl-3.0",
    "WTFPL": "wtfpl-2.0",
    "MPL-1.1": "mpl-1.1",
    "EUPL-1.2": "eupl-1.2",
    "ODbL-1.0": "odbl-1.0",
    "BSL-1.0": "boost-1.0",
    "OpenSSL": "openssl-ssleay",
    "PHP-3.0": "php-3.0",
    "BUSL-1.1": "bsl-1.1",
    "SSPL-1.0": "mongodb-sspl-1.0",
    "BlueOak-1.0.0": "blueoak-1.0.0",
    "MulanPSL-2.0": "mulanpsl-2.0",
    "CDDL-1.1": "cddl-1.1",
}

# Realistic copyright holders for substitution
COPYRIGHT_HOLDERS = [
    "John Smith",
    "Jane Doe", 
    "Acme Corporation",
    "Example Inc.",
    "The Project Contributors",
    "Open Source Foundation",
    "Software Development Team",
    "TechCorp Ltd.",
    "Community Developers",
    "Anonymous Contributors",
    "University Research Lab",
    "Digital Solutions LLC",
    "Global Tech Partners",
    "Innovation Labs",
    "CodeCraft Studios",
]

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class AugmentationStats:
    """Statistics for a single license augmentation."""
    spdx_id: str
    tier: str
    original_count: int
    spdx_added: int
    scancode_added: int
    truncations_added: int
    whitespace_added: int
    copyright_added: int
    comment_added: int
    final_count: int
    reached_target: bool


@dataclass
class AugmentationReport:
    """Overall augmentation report."""
    timestamp: str
    total_licenses: int
    tier_a_count: int
    tier_b_count: int
    tier_c_count: int
    total_original: int
    total_augmented: int
    total_final: int
    licenses_at_target: int
    licenses_below_target: int
    by_license: Dict[str, dict] = field(default_factory=dict)


class LicenseAugmenter:
    """Augments license dataset with synthetic variations."""
    
    def __init__(self, seed: int = 42):
        self.seen_hashes: Set[str] = set()
        self.stats: Dict[str, AugmentationStats] = {}
        self.spdx_licenses: Dict[str, str] = {}
        self.scancode_licenses: Dict[str, List[str]] = defaultdict(list)
        random.seed(seed)
        
    def _compute_hash(self, content: str) -> str:
        """Compute MD5 hash of normalized content."""
        normalized = ' '.join(content.lower().split())
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()
    
    def _is_duplicate(self, content: str) -> bool:
        """Check if content is a duplicate."""
        content_hash = self._compute_hash(content)
        if content_hash in self.seen_hashes:
            return True
        self.seen_hashes.add(content_hash)
        return False
    
    def _load_spdx_licenses(self):
        """Load SPDX official license texts."""
        if not SPDX_DIR.exists():
            logger.warning(f"SPDX directory not found: {SPDX_DIR}")
            return
        
        for license_file in SPDX_DIR.glob("*.txt"):
            spdx_id = license_file.stem
            try:
                content = license_file.read_text(encoding='utf-8', errors='replace')
                if len(content) >= 100:
                    self.spdx_licenses[spdx_id] = content
            except Exception as e:
                logger.warning(f"Failed to read SPDX license {spdx_id}: {e}")
        
        logger.info(f"Loaded {len(self.spdx_licenses)} SPDX licenses")
    
    def _load_scancode_licenses(self):
        """Load ScanCode license texts."""
        if not SCANCODE_DIR.exists():
            logger.warning(f"ScanCode directory not found: {SCANCODE_DIR}")
            return
        
        count = 0
        for license_file in SCANCODE_DIR.glob("*.LICENSE"):
            key = license_file.stem
            try:
                content = license_file.read_text(encoding='utf-8', errors='replace')
                if len(content) >= 100:
                    self.scancode_licenses[key].append(content)
                    count += 1
            except Exception as e:
                logger.warning(f"Failed to read ScanCode license {key}: {e}")
        
        logger.info(f"Loaded {count} ScanCode license texts")
    
    # =========================================================================
    # AUGMENTATION TECHNIQUES
    # =========================================================================
    
    def _truncate_text(self, content: str, ratio: float) -> str:
        """Truncate license text to a percentage of original."""
        lines = content.split('\n')
        num_lines = max(5, int(len(lines) * ratio))
        return '\n'.join(lines[:num_lines])
    
    def _normalize_whitespace(self, content: str, style: str = "single") -> str:
        """Apply whitespace normalization variations."""
        if style == "single":
            # Convert all whitespace runs to single spaces
            result = re.sub(r'[ \t]+', ' ', content)
            result = re.sub(r'\n\s*\n', '\n\n', result)
        elif style == "double":
            # Double-space between paragraphs
            result = re.sub(r'\n\n+', '\n\n\n\n', content)
        elif style == "tabs":
            # Convert leading spaces to tabs
            lines = content.split('\n')
            result_lines = []
            for line in lines:
                leading = len(line) - len(line.lstrip(' '))
                tabs = '\t' * (leading // 4)
                result_lines.append(tabs + line.lstrip(' '))
            result = '\n'.join(result_lines)
        elif style == "compact":
            # Remove extra blank lines
            result = re.sub(r'\n\s*\n', '\n', content)
        else:
            result = content
        return result
    
    def _substitute_copyright(self, content: str, holder: str) -> str:
        """Substitute copyright holder in license text."""
        # Common copyright patterns
        patterns = [
            (r'Copyright\s*\(c\)\s*\d{4}(?:-\d{4})?\s+[^\n]+', f'Copyright (c) 2024 {holder}'),
            (r'Copyright\s+\d{4}(?:-\d{4})?\s+[^\n]+', f'Copyright 2024 {holder}'),
            (r'©\s*\d{4}(?:-\d{4})?\s+[^\n]+', f'© 2024 {holder}'),
            (r'\[year\]', '2024'),
            (r'\[name of copyright owner\]', holder),
            (r'\[fullname\]', holder),
            (r'\[name\]', holder),
            (r'<copyright holders?>', holder),
            (r'<name of author>', holder),
            (r'<owner>', holder),
        ]
        
        result = content
        for pattern, replacement in patterns:
            result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
        
        return result
    
    def _wrap_in_comment(self, content: str, style: str = "c") -> str:
        """Wrap license text in programming language comments."""
        lines = content.split('\n')
        
        if style == "c":
            # C-style block comment
            result_lines = ["/*"]
            for line in lines:
                result_lines.append(f" * {line}")
            result_lines.append(" */")
        elif style == "python":
            # Python/Shell style
            result_lines = []
            for line in lines:
                result_lines.append(f"# {line}")
        elif style == "cpp":
            # C++ style line comments
            result_lines = []
            for line in lines:
                result_lines.append(f"// {line}")
        elif style == "html":
            # HTML comment
            result_lines = ["<!--"]
            result_lines.extend(lines)
            result_lines.append("-->")
        else:
            return content
        
        return '\n'.join(result_lines)
    
    def _change_line_endings(self, content: str, style: str = "windows") -> str:
        """Change line ending style."""
        # First normalize to Unix
        content = content.replace('\r\n', '\n').replace('\r', '\n')
        
        if style == "windows":
            return content.replace('\n', '\r\n')
        elif style == "mac":
            return content.replace('\n', '\r')
        else:  # unix
            return content
    
    def _add_header_footer(self, content: str) -> str:
        """Add realistic header/footer to license."""
        headers = [
            "LICENSE\n" + "=" * 50 + "\n\n",
            "Software License Agreement\n\n",
            "TERMS AND CONDITIONS\n\n",
            "Open Source License\n\n",
        ]
        footers = [
            "\n\n" + "-" * 50 + "\nEnd of License",
            "\n\n[END OF TERMS AND CONDITIONS]",
            "",
        ]
        
        header = random.choice(headers)
        footer = random.choice(footers)
        return header + content + footer
    
    # =========================================================================
    # TIER-BASED AUGMENTATION
    # =========================================================================
    
    def _generate_tier_a_augmentations(self, base_text: str, needed: int) -> List[Tuple[str, str]]:
        """Generate heavy augmentation for Tier A licenses (0-15 samples)."""
        augmentations = []
        
        # Truncation variants (5)
        for ratio, name in [(0.25, "trunc_25"), (0.50, "trunc_50"), 
                            (0.75, "trunc_75"), (0.90, "trunc_90"), (1.0, "full")]:
            if len(augmentations) >= needed:
                break
            text = self._truncate_text(base_text, ratio)
            if not self._is_duplicate(text):
                augmentations.append((name, text))
        
        # Whitespace variants (4)
        for style in ["single", "double", "tabs", "compact"]:
            if len(augmentations) >= needed:
                break
            text = self._normalize_whitespace(base_text, style)
            if not self._is_duplicate(text):
                augmentations.append((f"ws_{style}", text))
        
        # Copyright substitutions - ALL 15
        for i, holder in enumerate(COPYRIGHT_HOLDERS):
            if len(augmentations) >= needed:
                break
            text = self._substitute_copyright(base_text, holder)
            if not self._is_duplicate(text):
                augmentations.append((f"copyright_{i}", text))
        
        # Comment wrapped variants (4)
        for style in ["c", "python", "cpp", "html"]:
            if len(augmentations) >= needed:
                break
            text = self._wrap_in_comment(base_text, style)
            if not self._is_duplicate(text):
                augmentations.append((f"comment_{style}", text))
        
        # Line ending variants (2)
        for style in ["windows", "mac"]:
            if len(augmentations) >= needed:
                break
            text = self._change_line_endings(base_text, style)
            if not self._is_duplicate(text):
                augmentations.append((f"eol_{style}", text))
        
        # Combined variations (truncation + copyright) - MORE combinations
        for ratio in [0.5, 0.75, 0.9]:
            for holder in COPYRIGHT_HOLDERS[:10]:
                if len(augmentations) >= needed:
                    break
                text = self._truncate_text(base_text, ratio)
                text = self._substitute_copyright(text, holder)
                if not self._is_duplicate(text):
                    augmentations.append((f"combo_trunc_{int(ratio*100)}_{holder[:4]}", text))
        
        # Combined: truncation + comment wrap
        for ratio in [0.5, 0.75]:
            for style in ["c", "python", "cpp"]:
                if len(augmentations) >= needed:
                    break
                text = self._truncate_text(base_text, ratio)
                text = self._wrap_in_comment(text, style)
                if not self._is_duplicate(text):
                    augmentations.append((f"combo_trunc_{int(ratio*100)}_cmt_{style}", text))
        
        # Combined: whitespace + copyright
        for ws_style in ["single", "compact"]:
            for holder in COPYRIGHT_HOLDERS[:5]:
                if len(augmentations) >= needed:
                    break
                text = self._normalize_whitespace(base_text, ws_style)
                text = self._substitute_copyright(text, holder)
                if not self._is_duplicate(text):
                    augmentations.append((f"combo_ws_{ws_style}_{holder[:4]}", text))
        
        # Header/footer variants
        for _ in range(5):
            if len(augmentations) >= needed:
                break
            text = self._add_header_footer(base_text)
            if not self._is_duplicate(text):
                augmentations.append(("header_footer", text))
        
        # Triple combo: truncation + whitespace + copyright
        for ratio in [0.5, 0.75]:
            for ws in ["single", "compact"]:
                for holder in COPYRIGHT_HOLDERS[:5]:
                    if len(augmentations) >= needed:
                        break
                    text = self._truncate_text(base_text, ratio)
                    text = self._normalize_whitespace(text, ws)
                    text = self._substitute_copyright(text, holder)
                    if not self._is_duplicate(text):
                        augmentations.append((f"triple_{int(ratio*100)}_{ws[:3]}_{holder[:3]}", text))
        
        return augmentations[:needed]
    
    def _generate_tier_b_augmentations(self, base_text: str, needed: int) -> List[Tuple[str, str]]:
        """Generate medium augmentation for Tier B licenses (15-35 samples)."""
        augmentations = []
        
        # Truncation variants (5)
        for ratio, name in [(0.35, "trunc_35"), (0.50, "trunc_50"), 
                            (0.65, "trunc_65"), (0.75, "trunc_75"), (1.0, "full")]:
            if len(augmentations) >= needed:
                break
            text = self._truncate_text(base_text, ratio)
            if not self._is_duplicate(text):
                augmentations.append((name, text))
        
        # Whitespace variants (3)
        for style in ["single", "compact", "tabs"]:
            if len(augmentations) >= needed:
                break
            text = self._normalize_whitespace(base_text, style)
            if not self._is_duplicate(text):
                augmentations.append((f"ws_{style}", text))
        
        # Copyright substitutions (8)
        for i, holder in enumerate(COPYRIGHT_HOLDERS[:8]):
            if len(augmentations) >= needed:
                break
            text = self._substitute_copyright(base_text, holder)
            if not self._is_duplicate(text):
                augmentations.append((f"copyright_{i}", text))
        
        # Comment wrapped (4)
        for style in ["python", "c", "cpp", "html"]:
            if len(augmentations) >= needed:
                break
            text = self._wrap_in_comment(base_text, style)
            if not self._is_duplicate(text):
                augmentations.append((f"comment_{style}", text))
        
        # Combined (truncation + whitespace)
        for ratio in [0.5, 0.75, 0.9]:
            for ws in ["single", "compact"]:
                if len(augmentations) >= needed:
                    break
                text = self._truncate_text(base_text, ratio)
                text = self._normalize_whitespace(text, ws)
                if not self._is_duplicate(text):
                    augmentations.append((f"combo_trunc_{int(ratio*100)}_ws_{ws[:3]}", text))
        
        # Combined (truncation + copyright)
        for ratio in [0.5, 0.75]:
            for holder in COPYRIGHT_HOLDERS[:5]:
                if len(augmentations) >= needed:
                    break
                text = self._truncate_text(base_text, ratio)
                text = self._substitute_copyright(text, holder)
                if not self._is_duplicate(text):
                    augmentations.append((f"combo_trunc_{int(ratio*100)}_{holder[:4]}", text))
        
        return augmentations[:needed]
    
    def _generate_tier_c_augmentations(self, base_text: str, needed: int) -> List[Tuple[str, str]]:
        """Generate light augmentation for Tier C licenses (50 samples)."""
        augmentations = []
        
        # Only 1-2 truncation variants
        for ratio, name in [(0.75, "trunc_75"), (0.5, "trunc_50")]:
            if len(augmentations) >= needed:
                break
            text = self._truncate_text(base_text, ratio)
            if not self._is_duplicate(text):
                augmentations.append((name, text))
        
        return augmentations[:needed]
    
    # =========================================================================
    # MAIN AUGMENTATION LOGIC
    # =========================================================================
    
    def _get_tier(self, sample_count: int) -> str:
        """Determine augmentation tier based on sample count."""
        if sample_count <= TIER_A_MAX:
            return "A"
        elif sample_count <= TIER_B_MAX:
            return "B"
        else:
            return "C"
    
    def _count_existing_samples(self, spdx_id: str) -> Tuple[int, List[Path]]:
        """Count existing samples for a license."""
        files = []
        
        # Check validated GitHub directory first
        validated_dir = GITHUB_VALIDATED_DIR / spdx_id
        if validated_dir.exists():
            files.extend(list(validated_dir.glob("*.txt")))
        
        # If no validated, check raw collected
        if not files:
            collected_dir = GITHUB_COLLECTED_DIR / spdx_id
            if collected_dir.exists():
                files.extend(list(collected_dir.glob("*.txt")))
        
        return len(files), files
    
    def _match_spdx_key(self, spdx_id: str) -> Optional[str]:
        """Find matching SPDX license key."""
        if spdx_id in self.spdx_licenses:
            return spdx_id
        for key in self.spdx_licenses:
            if key.lower() == spdx_id.lower():
                return key
        return None
    
    def _match_scancode_keys(self, spdx_id: str) -> List[str]:
        """Find matching ScanCode license keys."""
        matches = []
        if spdx_id in SPDX_TO_SCANCODE:
            mapped_key = SPDX_TO_SCANCODE[spdx_id]
            if mapped_key in self.scancode_licenses:
                matches.append(mapped_key)
        if not matches:
            spdx_lower = spdx_id.lower().replace('-', '_')
            for key in self.scancode_licenses:
                key_norm = key.lower().replace('-', '_')
                if key_norm == spdx_lower or spdx_lower in key_norm or key_norm in spdx_lower:
                    matches.append(key)
        return matches
    
    def augment_license(self, spdx_id: str) -> Tuple[AugmentationStats, List[Tuple[str, str]]]:
        """Augment a single license to reach target sample count."""
        current_count, existing_files = self._count_existing_samples(spdx_id)
        tier = self._get_tier(current_count)
        
        # Track what we've seen from existing files
        for f in existing_files:
            try:
                content = f.read_text(encoding='utf-8', errors='replace')
                self.seen_hashes.add(self._compute_hash(content))
            except:
                pass
        
        # Track augmentation sources
        added_spdx = 0
        added_scancode = 0
        added_truncations = 0
        added_whitespace = 0
        added_copyright = 0
        added_comment = 0
        
        augmented_texts = []
        needed = TARGET_SAMPLES - current_count
        
        if needed <= 0:
            # Already at target
            return AugmentationStats(
                spdx_id=spdx_id,
                tier=tier,
                original_count=current_count,
                spdx_added=0,
                scancode_added=0,
                truncations_added=0,
                whitespace_added=0,
                copyright_added=0,
                comment_added=0,
                final_count=current_count,
                reached_target=True
            ), []
        
        # Get base texts for augmentation
        base_texts = []
        
        # Add SPDX official text
        spdx_key = self._match_spdx_key(spdx_id)
        if spdx_key:
            spdx_text = self.spdx_licenses[spdx_key]
            if not self._is_duplicate(spdx_text):
                augmented_texts.append(("spdx_official", spdx_text))
                added_spdx += 1
            base_texts.append(spdx_text)
        
        # Add ScanCode texts
        scancode_keys = self._match_scancode_keys(spdx_id)
        for key in scancode_keys:
            for text in self.scancode_licenses[key]:
                if not self._is_duplicate(text):
                    augmented_texts.append((f"scancode_{key}", text))
                    added_scancode += 1
                base_texts.append(text)
        
        # Generate synthetic augmentations based on tier
        still_needed = needed - len(augmented_texts)
        
        if still_needed > 0 and base_texts:
            for base_text in base_texts:
                if still_needed <= 0:
                    break
                
                if tier == "A":
                    new_augs = self._generate_tier_a_augmentations(base_text, still_needed)
                elif tier == "B":
                    new_augs = self._generate_tier_b_augmentations(base_text, still_needed)
                else:  # Tier C
                    new_augs = self._generate_tier_c_augmentations(base_text, still_needed)
                
                for name, text in new_augs:
                    augmented_texts.append((name, text))
                    # Count by type
                    if "trunc" in name:
                        added_truncations += 1
                    elif "ws_" in name:
                        added_whitespace += 1
                    elif "copyright" in name:
                        added_copyright += 1
                    elif "comment" in name:
                        added_comment += 1
                    still_needed -= 1
        
        final_count = current_count + len(augmented_texts)
        
        return AugmentationStats(
            spdx_id=spdx_id,
            tier=tier,
            original_count=current_count,
            spdx_added=added_spdx,
            scancode_added=added_scancode,
            truncations_added=added_truncations,
            whitespace_added=added_whitespace,
            copyright_added=added_copyright,
            comment_added=added_comment,
            final_count=final_count,
            reached_target=final_count >= MIN_SAMPLES
        ), augmented_texts
    
    def get_all_target_licenses(self) -> List[str]:
        """Get list of all target licenses from collection progress."""
        progress_file = DATA_DIR / "processed" / "collection_progress.json"
        
        if progress_file.exists():
            with open(progress_file, 'r') as f:
                progress = json.load(f)
            licenses = progress.get("licenses", progress.get("collected_samples", {}))
            return list(licenses.keys())
        
        # Fallback: list directories
        licenses = set()
        if GITHUB_COLLECTED_DIR.exists():
            for d in GITHUB_COLLECTED_DIR.iterdir():
                if d.is_dir():
                    licenses.add(d.name)
        if GITHUB_VALIDATED_DIR.exists():
            for d in GITHUB_VALIDATED_DIR.iterdir():
                if d.is_dir():
                    licenses.add(d.name)
        
        return sorted(licenses)
    
    def augment_all(self, preview_only: bool = False) -> AugmentationReport:
        """Augment all licenses in the dataset."""
        logger.info("Loading source licenses...")
        self._load_spdx_licenses()
        self._load_scancode_licenses()
        
        licenses = self.get_all_target_licenses()
        logger.info(f"Found {len(licenses)} target licenses")
        
        # Prepare output directory
        if not preview_only:
            AUGMENTED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        
        tier_a, tier_b, tier_c = [], [], []
        total_original = 0
        total_augmented = 0
        by_license = {}
        
        for spdx_id in licenses:
            # Reset seen hashes for each license (only dedupe within license)
            self.seen_hashes.clear()
            
            stats, augmented_texts = self.augment_license(spdx_id)
            self.stats[spdx_id] = stats
            
            # Track by tier
            if stats.tier == "A":
                tier_a.append(spdx_id)
            elif stats.tier == "B":
                tier_b.append(spdx_id)
            else:
                tier_c.append(spdx_id)
            
            total_original += stats.original_count
            total_augmented += len(augmented_texts)
            
            by_license[spdx_id] = asdict(stats)
            
            # Write augmented files
            if not preview_only and augmented_texts:
                out_dir = AUGMENTED_OUTPUT_DIR / spdx_id
                out_dir.mkdir(exist_ok=True)
                
                for i, (source_name, text) in enumerate(augmented_texts):
                    filename = f"aug_{i:03d}_{source_name}.txt"
                    (out_dir / filename).write_text(text, encoding='utf-8')
            
            status = "✓" if stats.reached_target else "✗"
            aug_count = len(augmented_texts)
            logger.info(
                f"{status} {spdx_id}: {stats.original_count} -> {stats.final_count} "
                f"(+{aug_count} augmented | spdx:{stats.spdx_added} sc:{stats.scancode_added} "
                f"trunc:{stats.truncations_added} ws:{stats.whitespace_added} "
                f"©:{stats.copyright_added} cmt:{stats.comment_added})"
            )
        
        total_final = total_original + total_augmented
        licenses_at_target = sum(1 for s in self.stats.values() if s.reached_target)
        
        report = AugmentationReport(
            timestamp=datetime.now().isoformat(),
            total_licenses=len(licenses),
            tier_a_count=len(tier_a),
            tier_b_count=len(tier_b),
            tier_c_count=len(tier_c),
            total_original=total_original,
            total_augmented=total_augmented,
            total_final=total_final,
            licenses_at_target=licenses_at_target,
            licenses_below_target=len(licenses) - licenses_at_target,
            by_license=by_license
        )
        
        return report
    
    def save_report(self, report: AugmentationReport) -> Path:
        """Save augmentation report to JSON file."""
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "augmentation_report.json"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(report), f, indent=2)
        
        logger.info(f"Report saved to {report_path}")
        return report_path
    
    def print_report(self, report: AugmentationReport):
        """Print a human-readable augmentation report."""
        print("\n" + "=" * 80)
        print("LICENSE AUGMENTATION REPORT")
        print("=" * 80)
        print(f"Timestamp: {report.timestamp}")
        print(f"\nTotal Licenses: {report.total_licenses}")
        print(f"  Tier A (Heavy, 0-{TIER_A_MAX} samples): {report.tier_a_count}")
        print(f"  Tier B (Medium, {TIER_A_MAX+1}-{TIER_B_MAX} samples): {report.tier_b_count}")
        print(f"  Tier C (Light, {TIER_B_MAX+1}+ samples): {report.tier_c_count}")
        
        print(f"\nSample Counts:")
        print(f"  Original (GitHub validated): {report.total_original}")
        print(f"  Augmented (synthetic): {report.total_augmented}")
        print(f"  Final Total: {report.total_final}")
        
        print(f"\nTarget Achievement (min {MIN_SAMPLES} samples):")
        print(f"  At Target: {report.licenses_at_target}/{report.total_licenses}")
        print(f"  Below Target: {report.licenses_below_target}")
        
        print("\n" + "-" * 80)
        print("BY LICENSE:")
        print("-" * 80)
        print(f"{'License':<20} {'Tier':>4} {'Orig':>5} {'SPDX':>5} {'SC':>4} {'Trunc':>5} {'WS':>4} {'©':>4} {'Cmt':>4} {'Final':>6} {'OK':>3}")
        print("-" * 80)
        
        for spdx_id in sorted(report.by_license.keys()):
            s = report.by_license[spdx_id]
            status = "✓" if s['reached_target'] else "✗"
            print(
                f"{spdx_id:<20} {s['tier']:>4} {s['original_count']:>5} "
                f"{s['spdx_added']:>5} {s['scancode_added']:>4} {s['truncations_added']:>5} "
                f"{s['whitespace_added']:>4} {s['copyright_added']:>4} {s['comment_added']:>4} "
                f"{s['final_count']:>6} {status:>3}"
            )
        
        print("\n" + "=" * 80)
        
        # List licenses below target
        below_target = [k for k, v in report.by_license.items() if not v['reached_target']]
        if below_target:
            print("\nLICENSES BELOW TARGET:")
            for lic in sorted(below_target):
                stats = report.by_license[lic]
                print(f"  - {lic}: {stats['final_count']} samples (need {MIN_SAMPLES - stats['final_count']} more)")
        else:
            print("\n✅ ALL LICENSES AT OR ABOVE TARGET!")


def main():
    parser = argparse.ArgumentParser(
        description="Augment license dataset with synthetic variations"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Run augmentation and save files"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview augmentation without saving files"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress detailed output"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    if not args.augment and not args.preview:
        parser.print_help()
        print("\nError: Specify --augment or --preview")
        sys.exit(1)
    
    augmenter = LicenseAugmenter(seed=args.seed)
    report = augmenter.augment_all(preview_only=args.preview)
    
    if not args.quiet:
        augmenter.print_report(report)
    
    augmenter.save_report(report)
    
    if args.augment:
        print(f"\nAugmented files saved to: {AUGMENTED_OUTPUT_DIR}")
    
    # Summary
    print(f"\n📊 SUMMARY: {report.total_original} original + {report.total_augmented} augmented = {report.total_final} total samples")
    print(f"📊 {report.licenses_at_target}/{report.total_licenses} licenses at target (≥{MIN_SAMPLES})")


if __name__ == "__main__":
    main()
