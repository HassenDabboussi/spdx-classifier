"""
SPDX License Classifier - Configuration Module

This module contains all project-wide constants, paths, and hyperparameters.
"""

import os
from pathlib import Path

# =============================================================================
# Project Paths
# =============================================================================

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw" / "licenses"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

# Raw data subdirectories
SPDX_OFFICIAL_DIR = DATA_RAW_DIR / "spdx_official"
SCANCODE_DB_DIR = DATA_RAW_DIR / "scancode_db"
GITHUB_SAMPLES_DIR = DATA_RAW_DIR / "github_samples"
GITHUB_COLLECTED_DIR = DATA_RAW_DIR / "licenses" / "github_collected"  # v2.0.0 collection

# Model directories
MODELS_DIR = PROJECT_ROOT / "models"

# Report directories
REPORTS_DIR = PROJECT_ROOT / "reports"

# =============================================================================
# Model Files
# =============================================================================

MODEL_VERSION = "v2.0.0"
MODEL_DIR = MODELS_DIR / MODEL_VERSION

# Version-specific report directory
MODEL_REPORTS_DIR = REPORTS_DIR / MODEL_VERSION

# Notebook directories
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Test directories
TESTS_DIR = PROJECT_ROOT / "tests"

# =============================================================================
# Data Files
# =============================================================================

# Metadata files
ALIAS_MAP_FILE = DATA_DIR / "alias_map.json"
LICENSE_FAMILIES_FILE = DATA_DIR / "license_families.json"
LICENSES_MANIFEST_FILE = DATA_DIR / "licenses_manifest.csv"

# Processed dataset files (v2.0.0 - 42 classes, real-world GitHub data)
DATASET_FILE = DATA_PROCESSED_DIR / "dataset_v2.csv"
DATASET_STATS_FILE = DATA_PROCESSED_DIR / "dataset_stats_v2.json"
TRAIN_FILE = DATA_PROCESSED_DIR / "train_v2.csv"
VAL_FILE = DATA_PROCESSED_DIR / "val_v2.csv"
TEST_FILE = DATA_PROCESSED_DIR / "test_v2.csv"
SPLIT_INFO_FILE = DATA_PROCESSED_DIR / "split_info_v2.json"

# v1.x dataset files (preserved for backward compatibility)
DATASET_FILE_V1 = DATA_PROCESSED_DIR / "dataset.csv"
TRAIN_FILE_V1 = DATA_PROCESSED_DIR / "train.csv"
VAL_FILE_V1 = DATA_PROCESSED_DIR / "val.csv"
TEST_FILE_V1 = DATA_PROCESSED_DIR / "test.csv"

# Target license list
TARGET_SPDX_FILE = DATA_DIR / "target_licenses.txt"  # Updated for v2.0.0 (47 licenses)
TARGET_SPDX_FILE_V1 = DATA_DIR / "top_30_spdx_v1.txt"  # Original 27 licenses backup

# =============================================================================
# Model Artifacts
# =============================================================================

# Model artifacts
ML_PIPELINE_FILE = MODEL_DIR / "pipeline.joblib"
CALIBRATOR_FILE = MODEL_DIR / "calibrator.joblib"
ENSEMBLE_CONFIG_FILE = MODEL_DIR / "ensemble_config.json"
MODEL_CONFIG_FILE = MODEL_DIR / "config.json"
MODEL_METRICS_FILE = MODEL_DIR / "metrics.json"
MODEL_CLASSES_FILE = MODEL_DIR / "classes.json"
MODEL_CARD_FILE = MODEL_DIR / "MODEL_CARD.md"

# Rule-based patterns
RULE_PATTERNS_FILE = MODELS_DIR / "rule_patterns.json"

# =============================================================================
# Reproducibility
# =============================================================================

# Random seed for reproducibility
RANDOM_SEED = 42

# =============================================================================
# Data Processing Parameters
# =============================================================================

# Text normalization
ENCODING_FALLBACK = "latin-1"
UNICODE_NORMALIZATION = "NFKC"

# Placeholders
URL_PLACEHOLDER = "<URL>"
EMAIL_PLACEHOLDER = "<EMAIL>"
YEAR_PLACEHOLDER = "<YEAR>"

# Augmentation ratios (multiplier for each augmentation type)
AUGMENTATION_RATIOS = {
    "truncation_25": 1,
    "truncation_50": 1,
    "truncation_75": 1,
    "header_extraction": 1,
    "whitespace_variation": 2,
    "copyright_insertion": 2,
    "case_upper": 1,
    "case_lower": 1,
    "case_title": 1,
}

# Minimum samples per class (after augmentation)
MIN_SAMPLES_PER_CLASS = 50

# =============================================================================
# Train/Val/Test Split Parameters
# =============================================================================

# Split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Alternative split (for larger datasets)
# TRAIN_RATIO = 0.80
# VAL_RATIO = 0.10
# TEST_RATIO = 0.10

# =============================================================================
# ML Model Hyperparameters (Default Values)
# =============================================================================

# TF-IDF Vectorizer defaults
# ANALYSIS: License texts are highly distinctive legal documents.
# Unlike general text classification, overfitting is NOT the primary risk.
# Empirical test showed:
#   - 10K features: 96.82% val accuracy, 0.22% train-val gap (NO overfitting)
#   - 2K features: 88.69% val accuracy, 0.92% gap (UNDERFITTING)
# Conclusion: Keep sufficient features to capture unique legal phrases.
TFIDF_DEFAULTS = {
    "ngram_range": (1, 2),
    "max_features": 5000,  # Reduced from 10K for efficiency, still captures key terms
    "min_df": 2,  # Keep low to preserve unique license identifiers
    "max_df": 0.95,
    "strip_accents": "unicode",
    "analyzer": "word",
    "lowercase": True,
    "stop_words": None,  # Keep None - license-specific terms matter
    "sublinear_tf": True,  # Added: log(tf+1) dampens term frequency - slight improvement
}

# Logistic Regression defaults
# ANALYSIS: L2 regularization is sufficient for this domain.
# Elastic Net (L1+L2) caused underfitting by zeroing out useful features.
LOGREG_DEFAULTS = {
    "solver": "lbfgs",  # Fast, stable, supports L2
    "max_iter": 5000,
    "class_weight": "balanced",  # Important for slight class imbalance
    "random_state": RANDOM_SEED,
    "C": 1.0,  # Standard regularization - empirically validated
}

# v1.x defaults (preserved for backward compatibility)
TFIDF_DEFAULTS_V1 = {
    "ngram_range": (1, 2),
    "max_features": 10000,
    "min_df": 2,
    "max_df": 0.95,
    "strip_accents": "unicode",
    "analyzer": "word",
    "lowercase": True,
    "stop_words": None,
}

LOGREG_DEFAULTS_V1 = {
    "solver": "lbfgs",
    "max_iter": 5000,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "C": 1.0,
}

# =============================================================================
# Hyperparameter Search Space
# =============================================================================

# v2.0.0 search space (empirically validated for license classification)
HYPERPARAMETER_SEARCH_SPACE = {
    "tfidf__max_features": [3000, 5000, 7500, 10000],  # License-appropriate range
    "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],  # Trigrams may help
    "tfidf__min_df": [1, 2, 3],
    "tfidf__max_df": [0.90, 0.95, 1.0],
    "tfidf__sublinear_tf": [True, False],
    "clf__C": [0.5, 1.0, 2.0, 5.0],  # Prefer higher C (less regularization)
    "clf__class_weight": ["balanced", None],
}

# Randomized search parameters
RANDOM_SEARCH_ITERATIONS = 50
CV_FOLDS = 5
SCORING_METRIC = "f1_macro"

# =============================================================================
# Ensemble & Thresholds
# =============================================================================

# Rule-based confidence threshold (calibrated on validation set)
RULE_THRESHOLD = 0.95  # To be calibrated

# ML confidence threshold for accepting predictions
ML_THRESHOLD = 0.70  # To be calibrated

# ML unknown threshold (low confidence → UNKNOWN)
UNKNOWN_THRESHOLD = 0.25  # Lowered from 0.50 to reduce unknown rate

# Expected Calibration Error target
ECE_TARGET = 0.05

# =============================================================================
# Evaluation Metrics Targets
# =============================================================================

METRICS_TARGETS = {
    "top1_accuracy": 0.90,
    "top3_accuracy": 0.97,
    "macro_f1": 0.85,
    "weighted_f1": 0.90,
    "per_class_recall": 0.80,
    "rule_precision": 0.99,
    "unknown_rate": 0.05,
    "cross_family_confusion": 0.01,  # < 1%
}

# Text length buckets for stratified analysis (in characters)
TEXT_LENGTH_BUCKETS = [
    (0, 500, "short"),
    (500, 2000, "medium"),
    (2000, 5000, "long"),
    (5000, float("inf"), "very_long"),
]

# =============================================================================
# API & Interface Parameters
# =============================================================================

# Flask API settings
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False

# API limits
MAX_REQUEST_SIZE_MB = 1
MAX_TEXT_LENGTH = 500000  # characters
RATE_LIMIT_REQUESTS = 100  # per minute per IP

# CLI defaults
DEFAULT_TOP_K = 3

# =============================================================================
# Logging
# =============================================================================

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# =============================================================================
# Helper Functions
# =============================================================================

def ensure_directories():
    """Create all necessary directories if they don't exist."""
    directories = [
        DATA_DIR,
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        SPDX_OFFICIAL_DIR,
        SCANCODE_DB_DIR,
        GITHUB_SAMPLES_DIR,
        MODELS_DIR,
        MODEL_DIR,
        REPORTS_DIR,
        NOTEBOOKS_DIR,
        TESTS_DIR,
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def load_target_licenses():
    """Load the list of target SPDX license IDs."""
    if not TARGET_SPDX_FILE.exists():
        raise FileNotFoundError(f"Target license file not found: {TARGET_SPDX_FILE}")
    
    with open(TARGET_SPDX_FILE, "r", encoding="utf-8") as f:
        licenses = [line.strip() for line in f if line.strip()]
    
    return licenses


# Load target licenses at module import (cached)
TARGET_LICENSES = load_target_licenses()


# =============================================================================
# Module Initialization
# =============================================================================

if __name__ == "__main__":
    # Test configuration
    print("SPDX License Classifier - Configuration")
    print("=" * 60)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Random Seed: {RANDOM_SEED}")
    print(f"Model Version: {MODEL_VERSION}")
    print()
    
    # Ensure directories exist
    ensure_directories()
    print("✓ All directories created/verified")
    
    # Load target licenses
    try:
        target_licenses = load_target_licenses()
        print(f"✓ Loaded {len(target_licenses)} target licenses")
        print(f"  Licenses: {', '.join(target_licenses[:5])}...")
    except FileNotFoundError as e:
        print(f"✗ {e}")
