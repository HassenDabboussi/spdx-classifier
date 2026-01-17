# Model Card: SPDX License Classifier v2.0.0

## Model Overview

| Property | Value |
|----------|-------|
| **Model Name** | SPDX License Classifier |
| **Version** | 2.0.0 |
| **Model Type** | Text Classification (TF-IDF + Logistic Regression) |
| **Task** | License Text Classification |
| **Date Trained** | 2026-01-15 |
| **Framework** | scikit-learn 1.5.x |

## Model Description

This model classifies software license texts into their corresponding SPDX License Identifiers. It uses a TF-IDF vectorizer combined with a logistic regression classifier, with optional temperature scaling for confidence calibration.

### Key Features
- **42 License Classes**: Supports classification of 42 common open-source licenses
- **Real-World Training Data**: Trained on GitHub-collected license files plus augmented samples
- **Calibrated Confidence**: Temperature scaling provides well-calibrated probability estimates
- **Rule-Based Fallback**: Includes 47 rule patterns for high-confidence deterministic matching

## Performance Metrics

### Validation Set Results (283 samples)

| Metric | Value |
|--------|-------|
| **Accuracy** | 96.82% |
| **F1 (Macro)** | 96.30% |
| **F1 (Weighted)** | 96.64% |
| **F1 (Micro)** | 96.82% |

### Calibration

| Metric | Before | After |
|--------|--------|-------|
| **ECE** | 0.2710 | 0.0301 |
| **Method** | - | Temperature Scaling |
| **Temperature** | - | 0.4226 |

### Ensemble Thresholds (Calibrated)

| Threshold | Value |
|-----------|-------|
| Rule Threshold | 0.98 |
| ML Threshold | 0.85 |
| Unknown Threshold | 0.42 |

## Training Data

### Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Samples** | 1,885 |
| **Training Samples** | 1,319 (70%) |
| **Validation Samples** | 283 (15%) |
| **Test Samples** | 283 (15%) |
| **Number of Classes** | 42 |
| **Min Samples/Class** | 32 |
| **Max Samples/Class** | 50 |

### Data Sources

| Source | Samples | Percentage |
|--------|---------|------------|
| GitHub Validated | 1,229 | 65.2% |
| Augmented (Synthetic) | 656 | 34.8% |

### Augmentation Techniques
- SPDX Official canonical texts
- ScanCode DB variations
- Truncation variants (25%, 35%, 50%, 65%, 75%, 90%)
- Copyright holder substitution
- Comment format wrapping (C-style, Python, HTML)

## Supported Licenses (42 Classes)

### Permissive Licenses
- MIT, MIT-0, BSD-1-Clause, BSD-2-Clause, BSD-3-Clause
- Apache-2.0, ISC, Zlib, PostgreSQL, BSL-1.0
- 0BSD, MS-PL, BlueOak-1.0.0, Unlicense

### Copyleft Licenses
- GPL-2.0-or-later, GPL-3.0-or-later
- LGPL-2.1-or-later, LGPL-3.0-or-later
- AGPL-3.0-or-later

### Weak Copyleft
- MPL-1.1, MPL-2.0, EPL-2.0, EUPL-1.2
- CDDL-1.0, CDDL-1.1, CPL-1.0, OSL-3.0

### Creative Commons
- CC0-1.0, CC-BY-3.0, CC-BY-4.0, CC-BY-SA-4.0

### Font Licenses
- OFL-1.1

### Specialty Licenses
- AFL-3.0, Artistic-2.0, Python-2.0, PHP-3.0
- OpenSSL, WTFPL, ODbL-1.0, MulanPSL-2.0

### Source-Available
- BUSL-1.1, SSPL-1.0

## Model Hyperparameters

### TF-IDF Vectorizer
```python
{
    "ngram_range": (1, 2),
    "max_features": 5000,
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "strip_accents": "unicode",
    "lowercase": True,
    "stop_words": None
}
```

### Logistic Regression
```python
{
    "solver": "lbfgs",
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 5000,
    "random_state": 42
}
```

## Per-Class Performance

### Perfect Performance (F1 = 1.0)
0BSD, AFL-3.0, AGPL-3.0-or-later, Artistic-2.0, BSD-1-Clause, BSD-2-Clause, BSD-3-Clause, BSL-1.0, BUSL-1.1, BlueOak-1.0.0, CC-BY-3.0, CC-BY-4.0, CC-BY-SA-4.0, EUPL-1.2, GPL-2.0-or-later, ISC, LGPL-2.1-or-later, MIT-0, MPL-1.1, MS-PL, MulanPSL-2.0, ODbL-1.0, OFL-1.1, OSL-3.0, OpenSSL, PHP-3.0, PostgreSQL, Python-2.0, SSPL-1.0, Unlicense, WTFPL, Zlib

### Strong Performance (F1 ≥ 0.90)
- Apache-2.0: 92.3%
- CC0-1.0: 93.3%
- CPL-1.0: 92.3%
- EPL-2.0: 90.9%
- GPL-3.0-or-later: 93.3%
- MIT: 93.3%
- MPL-2.0: 90.9%

### Needs Improvement (F1 < 0.90)
- CDDL-1.0: 71.4%
- CDDL-1.1: 60.0%
- LGPL-3.0-or-later: 66.7%

**Note**: CDDL variants have similar language, causing confusion. LGPL-3.0 confusion may be due to GPL/LGPL text similarity.

## Limitations

1. **GPL Variant Disambiguation**: The `-only` vs `-or-later` distinction is handled by post-classification rules, not ML (identical license body text).

2. **Rare Licenses**: Some niche licenses (BUSL-1.1, SSPL-1.0) have limited training data and rely more on augmentation.

3. **Multi-License Files**: The model assumes single-license input. Files with multiple licenses need pre-splitting.

4. **Language**: English-only. Non-English license texts or translations may not be recognized.

5. **Version Detection**: Only detects the specific versions trained. Other versions (e.g., GPL-1.0) are not supported.

## Ethical Considerations

- **Intended Use**: Automated license detection for compliance checking
- **Out-of-Scope**: Legal advice or license interpretation
- **Bias**: Training data predominantly from English-language GitHub repositories
- **Human Review**: High-stakes decisions should be reviewed by humans

## Model Files

| File | Description |
|------|-------------|
| `pipeline.joblib` | TF-IDF + LogReg pipeline |
| `calibrator.joblib` | Temperature scaling calibrator |
| `classes.json` | Ordered class labels |
| `config.json` | Model configuration |
| `metrics.json` | Performance metrics |
| `ensemble_config.json` | Threshold configuration |

## Usage

```python
from src.models.ml_pipeline import LicenseClassifierPipeline

# Load model
pipeline = LicenseClassifierPipeline.load("models/v2.0.0")

# Classify license text
result = pipeline.predict(["Permission is hereby granted..."])
print(result)  # ['MIT']

# Get probabilities
proba = pipeline.predict_proba(["Permission is hereby granted..."])
```

## Citation

If you use this model, please cite:
```
SPDX License Classifier v2.0.0
Trained on real-world GitHub license data
https://github.com/your-repo/spdx-classifier
```

## Changelog

### v2.0.0 (2026-01-15)
- Expanded from 27 to 42 license classes
- Added 15 new licenses including CC-BY variants, BUSL, SSPL, OFL
- Trained on real-world GitHub license files (1,229 samples)
- Added augmentation pipeline for low-data licenses (656 samples)
- Improved calibration with temperature scaling (ECE: 0.03)
- Updated rule patterns to v2.0 (47 licenses)

### v1.1.0 (Previous)
- 27 license classes
- SPDX + ScanCode synthetic data only
- Test accuracy: 98.81%
