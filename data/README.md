# Data Directory

This directory contains all data used for training and evaluating the SPDX license classifier.

## Directory Structure

```
data/
├── top_30_spdx.txt              # Target SPDX license IDs (27 licenses)
├── raw/                          # Raw, unprocessed license texts
│   └── licenses/
│       ├── spdx_official/        # Official SPDX canonical texts (~500 files)
│       ├── scancode_db/          # ScanCode LicenseDB variants (27 files)
│       └── github_samples/       # Real-world samples (future)
├── processed/                    # Cleaned, normalized license texts
│   ├── licenses_manifest.csv    # Metadata for all license samples
│   ├── alias_map.json           # SPDX alias mappings
│   ├── license_families.json    # License family groupings
│   └── normalized/              # Preprocessed text files
├── augmented/                    # Augmented training data
├── splits/                       # Train/val/test splits
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── features/                     # Extracted features (TF-IDF, etc.)
```

## Data Sources

### 1. SPDX Official License Texts

**Source:** https://github.com/spdx/license-list-data  
**Location:** `data/raw/licenses/spdx_official/`  
**Format:** Plain text files (.txt)  
**Count:** ~500 licenses (full SPDX license list)  
**Purpose:** Canonical reference texts for all SPDX licenses  

**Download:**
```bash
python -m src.data.download spdx
```

**Characteristics:**
- Authoritative, canonical license texts
- Official SPDX formatting and structure
- Includes copyright headers, notices, and full legal text
- Covers all SPDX license types (not just our 27 targets)

### 2. ScanCode LicenseDB

**Source:** https://scancode-licensedb.aboutcode.org/  
**Location:** `data/raw/licenses/scancode_db/`  
**Format:** .LICENSE files  
**Count:** 27 files (matching our target licenses)  
**Purpose:** Variant license texts with different formatting  

**Download:**
```bash
python -m src.data.download scancode
```

**Characteristics:**
- Community-curated license database
- Includes variants and real-world formatting
- May include metadata and annotations
- Provides diversity beyond canonical texts

### 3. GitHub Real-World Samples (Planned)

**Source:** GitHub API + repository LICENSE files  
**Location:** `data/raw/licenses/github_samples/`  
**Format:** Plain text  
**Count:** TBD (target: 50+ per license)  
**Purpose:** Real-world license files from actual projects  

**Download:** (Not yet implemented)
```bash
python -m src.data.github_scraper --licenses-file data/top_30_spdx.txt --samples-per-license 50
```

**Planned Characteristics:**
- Actual LICENSE files from popular repositories
- Varied formatting, headers, and copyright notices
- Edge cases and non-standard presentations
- Distribution across different project types and ecosystems

## Target Licenses

The classifier focuses on 27 high-priority SPDX licenses defined in `top_30_spdx.txt`:

### Permissive Licenses (12)
- MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC
- Unlicense, CC0-1.0, BSD-3-Clause-Clear
- 0BSD, Python-2.0, Zlib, BSL-1.0

### Weak Copyleft (6)
- LGPL-2.1-only, LGPL-2.1-or-later
- LGPL-3.0-only, LGPL-3.0-or-later
- MPL-2.0, EPL-2.0

### Strong Copyleft (9)
- GPL-2.0-only, GPL-2.0-or-later
- GPL-3.0-only, GPL-3.0-or-later
- AGPL-3.0-only, AGPL-3.0-or-later
- CC-BY-SA-4.0, EUPL-1.2, OSL-3.0

## Data Processing Pipeline

### 1. Collection (`src/data/download.py`)
- Download license texts from SPDX and ScanCode
- Validate file integrity and encoding
- Store in raw/ directory

### 2. Validation (`src/data/validate.py`)
- Check encoding (detect with chardet)
- Verify non-empty content
- Validate license keywords present
- Log any issues or anomalies

### 3. Preprocessing (`src/data/preprocessing.py`)
- Detect and normalize encoding (UTF-8)
- Normalize line endings (LF)
- Apply Unicode normalization (NFKC)
- Replace URLs, emails, years with placeholders
- Remove excessive whitespace (while preserving structure)

### 4. Augmentation (`src/data/augmentation.py`)
- Truncation (25%, 50%, 75% of text)
- Header extraction (first 20%, 30% lines)
- Case variations (uppercase headers, lowercase all)
- Whitespace variations (extra spaces, compressed)
- Generate 5-10x training samples per license

### 5. Splitting (`src/data/split.py`)
- Stratified split by license type
- 70% train, 15% validation, 15% test
- Ensure balanced representation of each license
- Save to splits/ directory

## File Formats

### licenses_manifest.csv
```csv
file_id,spdx_id,source,file_path,encoding,file_size,sha256,collected_date
1,MIT,spdx_official,data/raw/licenses/spdx_official/MIT.txt,utf-8,1080,abc123...,2026-01-04
2,MIT,scancode_db,data/raw/licenses/scancode_db/mit.LICENSE,utf-8,1150,def456...,2026-01-04
```

### alias_map.json
```json
{
  "MIT License": "MIT",
  "Expat": "MIT",
  "Apache License 2.0": "Apache-2.0",
  "Apache-2": "Apache-2.0"
}
```

### license_families.json
```json
{
  "MIT": {
    "family": "permissive",
    "category": "permissive",
    "osi_approved": true,
    "fsf_libre": true
  }
}
```

## Data Quality Metrics

Track the following metrics for each license:

- **Sample count**: Number of training samples available
- **Source distribution**: Balance between SPDX, ScanCode, GitHub
- **Augmentation ratio**: Original vs augmented samples
- **Character length**: Min/mean/max character counts
- **Encoding**: Distribution of original encodings
- **Validation status**: All files pass integrity checks

## Usage

### Download all data sources
```bash
python -m src.data.download all --validate
```

### Validate data integrity
```bash
python -m src.data.validate all --expected-count 27
```

### Build processed dataset
```bash
python -m src.data.build_dataset --augment --split
```

## Data Versioning

Consider using DVC (Data Version Control) for tracking data changes:

```bash
# Initialize DVC
dvc init

# Track data directory
dvc add data/raw
dvc add data/processed

# Commit DVC files
git add data/raw.dvc data/processed.dvc .dvc/
git commit -m "Track raw and processed data"
```

## License

The license texts themselves are the intellectual property of their respective authors and organizations. This dataset is compiled for educational and research purposes under fair use.

## Last Updated

2026-01-04
