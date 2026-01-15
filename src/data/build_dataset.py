"""
Build complete dataset from raw license files.

This script combines raw data, preprocessing, augmentation, and deduplication
to create the master dataset for training.
"""

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict, Counter

from src.config import (
    LICENSES_MANIFEST_FILE,
    ALIAS_MAP_FILE,
    LICENSE_FAMILIES_FILE,
    DATA_PROCESSED_DIR,
    RANDOM_SEED,
    load_target_licenses,
)
from src.data.preprocess import detect_and_decode, normalize_license_text
from src.data.augment import generate_augmented_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# Data Loading
# =============================================================================

def load_manifest() -> List[Dict]:
    """Load and validate licenses manifest."""
    if not LICENSES_MANIFEST_FILE.exists():
        raise FileNotFoundError(f"Manifest file not found: {LICENSES_MANIFEST_FILE}")
    
    manifest = []
    with open(LICENSES_MANIFEST_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            manifest.append(row)
    
    logger.info(f"Loaded {len(manifest)} entries from manifest")
    return manifest


def load_alias_map() -> Dict[str, str]:
    """Load SPDX alias mappings."""
    if not ALIAS_MAP_FILE.exists():
        logger.warning(f"Alias map not found: {ALIAS_MAP_FILE}")
        return {}
    
    with open(ALIAS_MAP_FILE, "r", encoding="utf-8") as f:
        alias_map = json.load(f)
    
    # Remove metadata fields
    alias_map = {k: v for k, v in alias_map.items() if not k.startswith("_")}
    
    logger.info(f"Loaded {len(alias_map)} alias mappings")
    return alias_map


def load_license_families() -> Dict[str, Dict]:
    """Load license family metadata."""
    if not LICENSE_FAMILIES_FILE.exists():
        logger.warning(f"License families not found: {LICENSE_FAMILIES_FILE}")
        return {}
    
    with open(LICENSE_FAMILIES_FILE, "r", encoding="utf-8") as f:
        families = json.load(f)
    
    # Remove metadata fields
    families = {k: v for k, v in families.items() if not k.startswith("_")}
    
    logger.info(f"Loaded metadata for {len(families)} licenses")
    return families


# =============================================================================
# Alias Resolution
# =============================================================================

def resolve_aliases(spdx_id: str, alias_map: Dict[str, str]) -> str:
    """Resolve SPDX ID to canonical form using alias map."""
    return alias_map.get(spdx_id, spdx_id)


# =============================================================================
# Text Processing
# =============================================================================

def process_license_file(file_path: str, spdx_id: str) -> Optional[Dict]:
    """
    Load and preprocess a single license file.
    
    Args:
        file_path: Path to license file
        spdx_id: SPDX license ID
    
    Returns:
        Dict with processed data or None if processing failed
    """
    try:
        path = Path(file_path)
        
        # Detect and decode
        text, encoding, confidence = detect_and_decode(path)
        
        # Normalize
        normalized_text = normalize_license_text(text)
        
        # Compute hash for deduplication
        text_hash = hashlib.md5(normalized_text.encode("utf-8")).hexdigest()
        
        # Compute statistics
        char_len = len(normalized_text)
        word_count = len(normalized_text.split())
        line_count = normalized_text.count("\n") + 1
        
        return {
            "file_path": file_path,
            "spdx_id": spdx_id,
            "text": normalized_text,
            "text_hash": text_hash,
            "original_encoding": encoding,
            "encoding_confidence": confidence,
            "char_len": char_len,
            "word_count": word_count,
            "line_count": line_count,
        }
    
    except Exception as e:
        logger.error(f"Failed to process {file_path}: {e}")
        return None


# =============================================================================
# Deduplication
# =============================================================================

def deduplicate_by_hash(samples: List[Dict]) -> List[Dict]:
    """
    Deduplicate samples by text hash, keeping first occurrence.
    
    Args:
        samples: List of processed samples
    
    Returns:
        Deduplicated list
    """
    seen_hashes = set()
    deduplicated = []
    duplicates_removed = 0
    
    for sample in samples:
        text_hash = sample["text_hash"]
        if text_hash not in seen_hashes:
            seen_hashes.add(text_hash)
            deduplicated.append(sample)
        else:
            duplicates_removed += 1
            logger.debug(f"Duplicate removed: {sample['file_path']} (hash: {text_hash[:8]}...)")
    
    logger.info(f"Deduplication: {len(samples)} → {len(deduplicated)} samples ({duplicates_removed} duplicates removed)")
    
    return deduplicated


# =============================================================================
# Dataset Statistics
# =============================================================================

def compute_dataset_statistics(samples: List[Dict]) -> Dict:
    """Compute comprehensive dataset statistics."""
    stats = {
        "total_samples": len(samples),
        "unique_licenses": len(set(s["spdx_id"] for s in samples)),
        "samples_per_license": {},
        "text_length_stats": {},
        "word_count_stats": {},
        "source_distribution": {},
    }
    
    # Samples per license
    license_counts = Counter(s["spdx_id"] for s in samples)
    stats["samples_per_license"] = dict(license_counts)
    
    # Text length statistics
    char_lengths = [s["char_len"] for s in samples]
    stats["text_length_stats"] = {
        "min": min(char_lengths),
        "max": max(char_lengths),
        "mean": sum(char_lengths) / len(char_lengths),
        "median": sorted(char_lengths)[len(char_lengths) // 2],
    }
    
    # Word count statistics
    word_counts = [s["word_count"] for s in samples]
    stats["word_count_stats"] = {
        "min": min(word_counts),
        "max": max(word_counts),
        "mean": sum(word_counts) / len(word_counts),
        "median": sorted(word_counts)[len(word_counts) // 2],
    }
    
    # Source distribution (extract from file_path)
    source_counts = defaultdict(int)
    for s in samples:
        if "spdx_official" in s["file_path"]:
            source_counts["spdx_official"] += 1
        elif "scancode_db" in s["file_path"]:
            source_counts["scancode_db"] += 1
        elif "github_collected" in s["file_path"]:
            source_counts["github_collected"] += 1
        elif "github_samples" in s["file_path"]:
            source_counts["github_samples"] += 1
        elif "augmented" in s.get("augmentation", ""):
            source_counts["augmented"] += 1
        else:
            source_counts["other"] += 1
    
    stats["source_distribution"] = dict(source_counts)
    
    return stats


# =============================================================================
# Dataset Building
# =============================================================================

def build_dataset(
    apply_augmentation: bool = True,
    augmentation_config: Optional[Dict] = None,
    min_samples_per_class: int = 50,
) -> List[Dict]:
    """
    Build complete dataset from manifest.
    
    Args:
        apply_augmentation: Whether to apply data augmentation
        augmentation_config: Augmentation configuration (uses defaults if None)
        min_samples_per_class: Minimum samples required per class
    
    Returns:
        List of dataset samples
    """
    logger.info("=" * 60)
    logger.info("Building Dataset")
    logger.info("=" * 60)
    
    # Step 1: Load manifest and metadata
    logger.info("Step 1: Loading manifest and metadata...")
    manifest = load_manifest()
    alias_map = load_alias_map()
    license_families = load_license_families()
    target_licenses = set(load_target_licenses())
    
    # Step 2: Process all files
    logger.info("Step 2: Processing license files...")
    processed_samples = []
    
    for entry in manifest:
        file_path = entry["file_path"]
        spdx_id = entry["spdx_id"]
        
        # Resolve aliases
        canonical_spdx_id = resolve_aliases(spdx_id, alias_map)
        
        # Skip if not in target licenses
        if canonical_spdx_id not in target_licenses:
            logger.debug(f"Skipping {spdx_id} (not in target list)")
            continue
        
        # Process file
        processed = process_license_file(file_path, canonical_spdx_id)
        if processed:
            processed["source"] = entry["source"]
            processed["original_spdx_id"] = spdx_id
            processed_samples.append(processed)
    
    logger.info(f"Processed {len(processed_samples)} target license files")
    
    # Step 3: Deduplicate
    logger.info("Step 3: Deduplicating by text hash...")
    deduplicated_samples = deduplicate_by_hash(processed_samples)
    
    # Step 4: Apply augmentation
    if apply_augmentation:
        logger.info("Step 4: Applying data augmentation...")
        all_samples = []
        
        for sample in deduplicated_samples:
            # Generate augmented versions
            augmented = generate_augmented_dataset(
                sample["text"],
                sample["spdx_id"],
                augmentation_config=augmentation_config,
                base_seed=RANDOM_SEED,
            )
            
            # Add metadata to each augmented sample
            for aug_sample in augmented:
                combined = {
                    **sample,  # Original metadata
                    "text": aug_sample["text"],
                    "augmentation": aug_sample["augmentation"],
                    "augmentation_params": json.dumps(aug_sample["augmentation_params"]),
                }
                
                # Recompute hash and stats for augmented text
                combined["text_hash"] = hashlib.md5(aug_sample["text"].encode("utf-8")).hexdigest()
                combined["char_len"] = len(aug_sample["text"])
                combined["word_count"] = len(aug_sample["text"].split())
                combined["line_count"] = aug_sample["text"].count("\n") + 1
                
                all_samples.append(combined)
        
        logger.info(f"After augmentation: {len(all_samples)} total samples")
        
        # Step 4b: Deduplicate AFTER augmentation to prevent leakage
        # This catches cases where augmentation produces identical text
        # (e.g., case_upper on already-uppercase text)
        logger.info("Step 4b: Deduplicating augmented samples...")
        all_samples = deduplicate_by_hash(all_samples)
        logger.info(f"After post-augmentation dedup: {len(all_samples)} samples")
    else:
        all_samples = deduplicated_samples
        for sample in all_samples:
            sample["augmentation"] = "none"
            sample["augmentation_params"] = "{}"
    
    # Step 5: Validate minimum samples per class
    logger.info("Step 5: Validating samples per class...")
    license_counts = Counter(s["spdx_id"] for s in all_samples)
    
    insufficient_classes = []
    for license_id in target_licenses:
        count = license_counts.get(license_id, 0)
        if count < min_samples_per_class:
            insufficient_classes.append((license_id, count))
            logger.warning(f"{license_id}: {count} samples (minimum: {min_samples_per_class})")
    
    if insufficient_classes:
        logger.warning(f"{len(insufficient_classes)} classes below minimum threshold")
    else:
        logger.info("✓ All classes meet minimum sample requirement")
    
    return all_samples


def save_dataset(samples: List[Dict], output_file: Path):
    """Save dataset to CSV file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    fieldnames = [
        "sample_id",
        "spdx_id",
        "text",
        "text_hash",
        "source",
        "file_path",
        "augmentation",
        "augmentation_params",
        "char_len",
        "word_count",
        "line_count",
        "original_encoding",
        "encoding_confidence",
    ]
    
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for i, sample in enumerate(samples, start=1):
            row = {field: sample.get(field, "") for field in fieldnames}
            row["sample_id"] = i
            writer.writerow(row)
    
    logger.info(f"✓ Dataset saved to {output_file} ({len(samples)} samples)")


def save_statistics(stats: Dict, output_file: Path):
    """Save dataset statistics to JSON file."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"✓ Statistics saved to {output_file}")


# =============================================================================
# CLI Interface
# =============================================================================

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build license classification dataset")
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Skip data augmentation",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=50,
        help="Minimum samples per class (default: 50)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_PROCESSED_DIR / "dataset.csv",
        help="Output dataset file",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=DATA_PROCESSED_DIR / "dataset_stats.json",
        help="Output statistics file",
    )
    
    args = parser.parse_args()
    
    # Build dataset
    samples = build_dataset(
        apply_augmentation=not args.no_augmentation,
        min_samples_per_class=args.min_samples,
    )
    
    # Compute statistics
    logger.info("=" * 60)
    logger.info("Computing Statistics")
    logger.info("=" * 60)
    stats = compute_dataset_statistics(samples)
    
    logger.info(f"Total samples: {stats['total_samples']}")
    logger.info(f"Unique licenses: {stats['unique_licenses']}")
    logger.info(f"Text length: {stats['text_length_stats']['min']}-{stats['text_length_stats']['max']} chars")
    
    # Save outputs
    logger.info("=" * 60)
    logger.info("Saving Outputs")
    logger.info("=" * 60)
    save_dataset(samples, args.output)
    save_statistics(stats, args.stats_output)
    
    logger.info("=" * 60)
    logger.info("✅ Dataset build complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
