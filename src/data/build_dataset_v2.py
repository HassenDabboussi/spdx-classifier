"""
Build Dataset v2.0.0 for SPDX License Classifier

Combines:
- GitHub validated samples (1,337)
- Augmented synthetic samples (657)

Features:
- Class merging for GPL/LGPL/AGPL -only/-or-later variants
- Stratified train/val/test splits (70/15/15)
- Data leakage prevention via hash-based deduplication
- Comprehensive statistics

Usage:
    python -m src.data.build_dataset_v2 --build
    python -m src.data.build_dataset_v2 --stats-only
"""

import argparse
import csv
import hashlib
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Project imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config import DATA_DIR, RANDOM_SEED
from src.data.preprocess import normalize_license_text

# Directories
GITHUB_VALIDATED_DIR = DATA_DIR / "processed" / "github_validated"
AUGMENTED_DIR = DATA_DIR / "processed" / "augmented"
OUTPUT_DIR = DATA_DIR / "processed"
CLASS_MAPPING_FILE = DATA_DIR / "processed" / "class_mapping.json"

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetBuilder:
    """Builds the v2.0.0 dataset with class merging and stratified splits."""
    
    def __init__(self, seed: int = RANDOM_SEED):
        self.seed = seed
        random.seed(seed)
        self.class_mapping: Dict = {}
        self.spdx_to_training: Dict[str, str] = {}
        self.samples: List[Dict] = []
        self.seen_hashes: Set[str] = set()
        
    def load_class_mapping(self) -> bool:
        """Load class mapping configuration."""
        if not CLASS_MAPPING_FILE.exists():
            logger.error(f"Class mapping file not found: {CLASS_MAPPING_FILE}")
            return False
        
        with open(CLASS_MAPPING_FILE, 'r', encoding='utf-8') as f:
            self.class_mapping = json.load(f)
        
        self.spdx_to_training = self.class_mapping.get("spdx_to_training_class", {})
        logger.info(f"Loaded class mapping: {len(self.spdx_to_training)} SPDX IDs → training classes")
        
        return True
    
    def _compute_hash(self, text: str) -> str:
        """Compute MD5 hash of normalized text for deduplication."""
        normalized = ' '.join(text.lower().split())
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()
    
    def _get_training_class(self, spdx_id: str) -> str:
        """Map SPDX ID to training class."""
        return self.spdx_to_training.get(spdx_id, spdx_id)
    
    def _load_samples_from_dir(self, directory: Path, source_name: str) -> int:
        """Load samples from a directory structure."""
        if not directory.exists():
            logger.warning(f"Directory not found: {directory}")
            return 0
        
        count = 0
        for license_dir in directory.iterdir():
            if not license_dir.is_dir():
                continue
            
            spdx_id = license_dir.name
            training_class = self._get_training_class(spdx_id)
            
            for txt_file in license_dir.glob("*.txt"):
                try:
                    text = txt_file.read_text(encoding='utf-8', errors='replace')
                    
                    # Skip empty or too short
                    if len(text.strip()) < 100:
                        continue
                    
                    # Normalize
                    normalized_text = normalize_license_text(text)
                    
                    # Deduplication
                    text_hash = self._compute_hash(normalized_text)
                    if text_hash in self.seen_hashes:
                        continue
                    self.seen_hashes.add(text_hash)
                    
                    # Create sample
                    sample = {
                        "spdx_id": spdx_id,
                        "training_class": training_class,
                        "text": normalized_text,
                        "text_hash": text_hash,
                        "source": source_name,
                        "file_path": str(txt_file),
                        "char_len": len(normalized_text),
                        "word_count": len(normalized_text.split()),
                    }
                    
                    self.samples.append(sample)
                    count += 1
                    
                except Exception as e:
                    logger.warning(f"Failed to read {txt_file}: {e}")
        
        return count
    
    def load_all_samples(self) -> int:
        """Load samples from all sources."""
        logger.info("Loading samples from all sources...")
        
        # Load GitHub validated samples
        github_count = self._load_samples_from_dir(GITHUB_VALIDATED_DIR, "github_validated")
        logger.info(f"  GitHub validated: {github_count} samples")
        
        # Load augmented samples
        augmented_count = self._load_samples_from_dir(AUGMENTED_DIR, "augmented")
        logger.info(f"  Augmented: {augmented_count} samples")
        
        total = len(self.samples)
        logger.info(f"Total unique samples loaded: {total}")
        
        return total
    
    def stratified_split(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Create stratified train/val/test splits using sklearn for exact ratios."""
        logger.info("Creating stratified splits...")
        
        from sklearn.model_selection import train_test_split
        
        # Extract labels for stratification
        labels = [s["training_class"] for s in self.samples]
        indices = list(range(len(self.samples)))
        
        # First split: train+val vs test (85% vs 15%)
        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=TEST_RATIO,
            stratify=labels,
            random_state=self.seed
        )
        
        # Get labels for train+val subset
        train_val_labels = [labels[i] for i in train_val_idx]
        
        # Second split: train vs val (70/85 ≈ 82.35% train, 15/85 ≈ 17.65% val)
        val_ratio_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_ratio_adjusted,
            stratify=train_val_labels,
            random_state=self.seed
        )
        
        # Build sample lists
        train_samples = [self.samples[i] for i in train_idx]
        val_samples = [self.samples[i] for i in val_idx]
        test_samples = [self.samples[i] for i in test_idx]
        
        # Shuffle final splits
        random.shuffle(train_samples)
        random.shuffle(val_samples)
        random.shuffle(test_samples)
        
        total = len(self.samples)
        logger.info(f"  Train: {len(train_samples)} samples ({len(train_samples)/total:.1%})")
        logger.info(f"  Val: {len(val_samples)} samples ({len(val_samples)/total:.1%})")
        logger.info(f"  Test: {len(test_samples)} samples ({len(test_samples)/total:.1%})")
        
        return train_samples, val_samples, test_samples
    
    def verify_no_leakage(self, train: List[Dict], val: List[Dict], test: List[Dict]) -> bool:
        """Verify no data leakage between splits."""
        logger.info("Verifying no data leakage...")
        
        train_hashes = {s["text_hash"] for s in train}
        val_hashes = {s["text_hash"] for s in val}
        test_hashes = {s["text_hash"] for s in test}
        
        train_val_overlap = train_hashes & val_hashes
        train_test_overlap = train_hashes & test_hashes
        val_test_overlap = val_hashes & test_hashes
        
        if train_val_overlap:
            logger.error(f"  LEAKAGE: {len(train_val_overlap)} samples in both train and val!")
            return False
        if train_test_overlap:
            logger.error(f"  LEAKAGE: {len(train_test_overlap)} samples in both train and test!")
            return False
        if val_test_overlap:
            logger.error(f"  LEAKAGE: {len(val_test_overlap)} samples in both val and test!")
            return False
        
        logger.info("  ✓ No data leakage detected")
        return True
    
    def compute_statistics(self, train: List[Dict], val: List[Dict], test: List[Dict]) -> Dict:
        """Compute comprehensive dataset statistics."""
        all_samples = train + val + test
        
        # Class distribution
        training_class_counts = Counter(s["training_class"] for s in all_samples)
        spdx_counts = Counter(s["spdx_id"] for s in all_samples)
        
        # Source distribution
        source_counts = Counter(s["source"] for s in all_samples)
        
        # Text statistics
        char_lens = [s["char_len"] for s in all_samples]
        word_counts = [s["word_count"] for s in all_samples]
        
        # Per-split class distribution
        train_class_counts = Counter(s["training_class"] for s in train)
        val_class_counts = Counter(s["training_class"] for s in val)
        test_class_counts = Counter(s["training_class"] for s in test)
        
        stats = {
            "timestamp": datetime.now().isoformat(),
            "version": "2.0.0",
            "random_seed": self.seed,
            
            "total_samples": len(all_samples),
            "unique_training_classes": len(training_class_counts),
            "unique_spdx_ids": len(spdx_counts),
            
            "splits": {
                "train": len(train),
                "val": len(val),
                "test": len(test),
                "train_ratio": len(train) / len(all_samples),
                "val_ratio": len(val) / len(all_samples),
                "test_ratio": len(test) / len(all_samples),
            },
            
            "source_distribution": dict(source_counts),
            
            "training_class_distribution": dict(sorted(training_class_counts.items())),
            "spdx_id_distribution": dict(sorted(spdx_counts.items())),
            
            "text_statistics": {
                "char_len_min": min(char_lens),
                "char_len_max": max(char_lens),
                "char_len_mean": sum(char_lens) / len(char_lens),
                "word_count_min": min(word_counts),
                "word_count_max": max(word_counts),
                "word_count_mean": sum(word_counts) / len(word_counts),
            },
            
            "per_split_distribution": {
                "train": dict(sorted(train_class_counts.items())),
                "val": dict(sorted(val_class_counts.items())),
                "test": dict(sorted(test_class_counts.items())),
            },
            
            "class_merges_applied": {
                "GPL-3.0": ["GPL-3.0-only", "GPL-3.0-or-later"],
                "GPL-2.0": ["GPL-2.0-only", "GPL-2.0-or-later"],
                "LGPL-3.0": ["LGPL-3.0-only", "LGPL-3.0-or-later"],
                "LGPL-2.1": ["LGPL-2.1-only", "LGPL-2.1-or-later"],
                "AGPL-3.0": ["AGPL-3.0-only", "AGPL-3.0-or-later"],
            },
        }
        
        return stats
    
    def save_split(self, samples: List[Dict], filename: str) -> Path:
        """Save a split to CSV file."""
        output_path = OUTPUT_DIR / filename
        
        fieldnames = [
            "sample_id", "spdx_id", "training_class", "text", "text_hash",
            "source", "file_path", "char_len", "word_count"
        ]
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, sample in enumerate(samples, start=1):
                row = {field: sample.get(field, "") for field in fieldnames}
                row["sample_id"] = i
                writer.writerow(row)
        
        logger.info(f"  Saved {filename}: {len(samples)} samples")
        return output_path
    
    def save_combined_dataset(self, train: List[Dict], val: List[Dict], test: List[Dict]) -> Path:
        """Save combined dataset with split column."""
        output_path = OUTPUT_DIR / "dataset_v2.csv"
        
        fieldnames = [
            "sample_id", "split", "spdx_id", "training_class", "text", "text_hash",
            "source", "file_path", "char_len", "word_count"
        ]
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            sample_id = 1
            for split_name, samples in [("train", train), ("val", val), ("test", test)]:
                for sample in samples:
                    row = {field: sample.get(field, "") for field in fieldnames}
                    row["sample_id"] = sample_id
                    row["split"] = split_name
                    writer.writerow(row)
                    sample_id += 1
        
        logger.info(f"  Saved dataset_v2.csv: {sample_id - 1} total samples")
        return output_path
    
    def build(self) -> bool:
        """Execute the full dataset build pipeline."""
        logger.info("=" * 70)
        logger.info("BUILDING DATASET v2.0.0")
        logger.info("=" * 70)
        
        # Step 1: Load class mapping
        if not self.load_class_mapping():
            return False
        
        # Step 2: Load all samples
        total = self.load_all_samples()
        if total == 0:
            logger.error("No samples loaded!")
            return False
        
        # Step 3: Create stratified splits
        train, val, test = self.stratified_split()
        
        # Step 4: Verify no leakage
        if not self.verify_no_leakage(train, val, test):
            return False
        
        # Step 5: Compute statistics
        stats = self.compute_statistics(train, val, test)
        
        # Step 6: Save outputs
        logger.info("Saving outputs...")
        self.save_split(train, "train_v2.csv")
        self.save_split(val, "val_v2.csv")
        self.save_split(test, "test_v2.csv")
        self.save_combined_dataset(train, val, test)
        
        # Save statistics
        stats_path = OUTPUT_DIR / "dataset_stats_v2.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"  Saved dataset_stats_v2.json")
        
        # Step 7: Print summary
        self._print_summary(stats)
        
        logger.info("=" * 70)
        logger.info("✅ DATASET BUILD COMPLETE")
        logger.info("=" * 70)
        
        return True
    
    def _print_summary(self, stats: Dict):
        """Print a human-readable summary."""
        print("\n" + "=" * 70)
        print("DATASET v2.0.0 SUMMARY")
        print("=" * 70)
        
        print(f"\nTotal Samples: {stats['total_samples']}")
        print(f"Training Classes: {stats['unique_training_classes']}")
        print(f"SPDX IDs: {stats['unique_spdx_ids']}")
        
        print(f"\nSplits:")
        print(f"  Train: {stats['splits']['train']} ({stats['splits']['train_ratio']:.1%})")
        print(f"  Val: {stats['splits']['val']} ({stats['splits']['val_ratio']:.1%})")
        print(f"  Test: {stats['splits']['test']} ({stats['splits']['test_ratio']:.1%})")
        
        print(f"\nSources:")
        for source, count in stats['source_distribution'].items():
            print(f"  {source}: {count}")
        
        print(f"\nClass Merges Applied:")
        for merged, members in stats['class_merges_applied'].items():
            print(f"  {merged} ← {', '.join(members)}")
        
        print(f"\nText Statistics:")
        ts = stats['text_statistics']
        print(f"  Length: {ts['char_len_min']:,} - {ts['char_len_max']:,} chars")
        print(f"  Words: {ts['word_count_min']:,} - {ts['word_count_max']:,}")
        
        print("\n" + "-" * 70)
        print("SAMPLES PER TRAINING CLASS:")
        print("-" * 70)
        
        class_dist = stats['training_class_distribution']
        for cls in sorted(class_dist.keys()):
            count = class_dist[cls]
            bar = "█" * (count // 2)
            print(f"  {cls:<20} {count:>4} {bar}")
        
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Build SPDX License Classifier Dataset v2.0.0")
    parser.add_argument("--build", action="store_true", help="Build the full dataset")
    parser.add_argument("--stats-only", action="store_true", help="Only compute statistics")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    
    args = parser.parse_args()
    
    if not args.build and not args.stats_only:
        parser.print_help()
        print("\nError: Specify --build or --stats-only")
        sys.exit(1)
    
    builder = DatasetBuilder(seed=args.seed)
    
    if args.build:
        success = builder.build()
        sys.exit(0 if success else 1)
    
    if args.stats_only:
        builder.load_class_mapping()
        builder.load_all_samples()
        train, val, test = builder.stratified_split()
        stats = builder.compute_statistics(train, val, test)
        builder._print_summary(stats)


if __name__ == "__main__":
    main()
