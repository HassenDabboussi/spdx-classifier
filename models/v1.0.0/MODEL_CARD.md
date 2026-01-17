# Model Card: SPDX License Classifier v1.0.0

## Model Details

| Attribute | Value |
|-----------|-------|
| **Model Name** | SPDX License Classifier |
| **Version** | v1.0.0 |
| **Type** | Text Classification (Multi-class) |
| **Architecture** | TF-IDF + Logistic Regression |
| **Training Date** | 2026-01-04 |
| **Framework** | scikit-learn 1.8.0 |

## Intended Use

### Primary Use Case
Automatic identification of open-source license types from license text files. The model classifies license text into one of 27 SPDX license identifiers.

### Intended Users
- Software developers analyzing dependencies
- Legal/compliance teams auditing codebases
- CI/CD pipelines for automated license checking
- Package managers and repositories

### Out-of-Scope Uses
- Classification of custom/proprietary licenses
- Legal advice or compliance certification
- License text generation
- Multi-license detection in single files

## Model Architecture

### Pipeline Components

```
Input Text → TF-IDF Vectorizer → Logistic Regression → SPDX ID + Confidence
                                        ↓
                               Temperature Scaling (Calibration)
```

### TF-IDF Vectorizer
| Parameter | Value |
|-----------|-------|
| ngram_range | (1, 2) |
| max_features | 10,000 |
| min_df | 2 |
| max_df | 0.95 |
| analyzer | word |
| lowercase | true |

### Logistic Regression Classifier
| Parameter | Value |
|-----------|-------|
| solver | lbfgs |
| max_iter | 5000 |
| class_weight | balanced |
| C | 1.0 |
| random_state | 42 |

### Confidence Calibration
| Parameter | Value |
|-----------|-------|
| Method | Temperature Scaling |
| Temperature (T) | 0.10 |
| ECE Before | 0.3721 |
| ECE After | 0.0436 |

## Training Data

### Dataset Composition
| Split | Samples | Purpose |
|-------|---------|---------|
| Training | 392 | Model fitting |
| Validation | 84 | Hyperparameter tuning & calibration |
| Test | 84 | Final evaluation (held out) |

### Supported License Classes (27)
AGPL-3.0-only, AGPL-3.0-or-later, Apache-2.0, Artistic-2.0, BSD-2-Clause, BSD-3-Clause, BSL-1.0, CC0-1.0, CDDL-1.0, EPL-2.0, EUPL-1.2, GPL-2.0-only, GPL-2.0-or-later, GPL-3.0-only, GPL-3.0-or-later, ISC, LGPL-2.1-only, LGPL-2.1-or-later, LGPL-3.0-only, LGPL-3.0-or-later, MIT, MPL-2.0, ODbL-1.0, OpenSSL, Python-2.0, Unlicense, Zlib

### Data Sources
- SPDX Official License List (primary)
- ScanCode License Database (augmentation)

## Performance Metrics

### Validation Set Performance
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Accuracy | 92.86% | ≥ 85% | ✅ Pass |
| F1 Macro | 90.70% | ≥ 0.80 | ✅ Pass |
| F1 Weighted | 92.33% | - | - |

### Per-Class F1 Scores
| License | F1 Score | License | F1 Score |
|---------|----------|---------|----------|
| AGPL-3.0-only | 1.00 | LGPL-2.1-only | 0.89 |
| AGPL-3.0-or-later | 1.00 | LGPL-2.1-or-later | 0.67 |
| Apache-2.0 | 1.00 | LGPL-3.0-only | 0.80 |
| Artistic-2.0 | 1.00 | LGPL-3.0-or-later | 0.80 |
| BSD-2-Clause | 1.00 | MIT | 1.00 |
| BSD-3-Clause | 1.00 | MPL-2.0 | 1.00 |
| BSL-1.0 | 1.00 | ODbL-1.0 | 1.00 |
| CC0-1.0 | 1.00 | OpenSSL | 1.00 |
| CDDL-1.0 | 1.00 | Python-2.0 | 1.00 |
| EPL-2.0 | 1.00 | Unlicense | 1.00 |
| EUPL-1.2 | 1.00 | Zlib | 1.00 |
| GPL-2.0-only | 1.00 | | |
| GPL-2.0-or-later | 1.00 | | |
| GPL-3.0-only | 0.00 | | |
| GPL-3.0-or-later | 0.33 | | |
| ISC | 1.00 | | |

### Calibration Quality
| Metric | Before | After |
|--------|--------|-------|
| ECE | 0.3721 | 0.0436 |
| Method | - | Temperature (T=0.10) |

## Limitations

### Known Weaknesses
1. **GPL Version Confusion**: Difficulty distinguishing GPL-3.0-only vs GPL-3.0-or-later (F1=0.00 and 0.33)
2. **LGPL Variants**: Moderate confusion between LGPL-2.1/3.0 only/or-later variants
3. **Limited Training Data**: ~3 samples per class on average may limit generalization
4. **English Only**: Trained on English license texts only

### Failure Modes
- Modified/customized license text may be misclassified
- License headers without full text may have lower accuracy
- Very short text snippets may lack sufficient signal
- Mixed-license files are not supported

### Recommendations
1. Use ensemble with rule-based matching for high-confidence decisions
2. Review predictions with confidence < 0.75
3. Flag UNKNOWN for confidence < 0.37
4. Human review recommended for GPL/LGPL family licenses

## Ensemble Configuration

The model is designed to work with a hybrid ensemble:

| Threshold | Value | Purpose |
|-----------|-------|---------|
| rule_threshold | 0.99 | Accept rule-based match |
| ml_threshold | 0.75 | Accept ML prediction |
| unknown_threshold | 0.37 | Return UNKNOWN |

## Ethical Considerations

### Potential Harms
- False positives could lead to incorrect license compliance decisions
- Model should not be used as sole source of legal advice
- Over-reliance on automation may reduce human oversight

### Mitigations
- Confidence scores indicate prediction reliability
- UNKNOWN class prevents low-confidence false positives
- Model card documents limitations clearly
- Human review recommended for critical decisions

## Files in This Release

| File | Description | Size |
|------|-------------|------|
| `pipeline.joblib` | Trained TF-IDF + LogReg pipeline | ~2 MB |
| `calibrator.joblib` | Temperature scaling calibrator | ~1 KB |
| `ensemble_config.json` | Ensemble threshold settings | ~200 B |
| `config.json` | Model hyperparameters | ~500 B |
| `metrics.json` | Performance metrics | ~2 KB |
| `classes.json` | Label encoder classes | ~500 B |
| `MODEL_CARD.md` | This document | ~8 KB |
| `checksums.sha256` | Integrity verification | ~500 B |

## Usage Example

```python
from src.models.model_loader import load_model

# Load model
model = load_model("v1.0.0")

# Predict
result = model.predict("MIT License\n\nPermission is hereby granted...")
print(f"License: {result.spdx_id}, Confidence: {result.confidence:.2f}")

# Get probabilities
proba = model.predict_proba("Apache License, Version 2.0...")
print(f"Top prediction: {max(proba, key=proba.get)}")
```

## Citation

```bibtex
@software{spdx_classifier_v1,
  title = {SPDX License Classifier},
  version = {1.0.0},
  year = {2026},
  url = {https://github.com/example/spdx-classifier}
}
```

## Contact

For issues, questions, or feedback, please open a GitHub issue.

---

*Model Card generated: 2026-01-04*
