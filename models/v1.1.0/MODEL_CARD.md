# Model Card: SPDX License Classifier v1.1.0

## Model Overview

**Model Name:** spdx-classifier  
**Version:** v1.1.0  
**Type:** Multi-class Text Classification (Ensemble)  
**Framework:** scikit-learn + Custom Rule-Based System  
**Training Date:** 2026-01-04  

## Description

This model classifies software license text into SPDX license identifiers using a hybrid ensemble approach that combines:
1. Rule-based exact/fuzzy matching for high-confidence predictions
2. TF-IDF + Logistic Regression ML model for general classification
3. Temperature-scaled probability calibration

### Key Changes from v1.0.0

1. **Lowered Unknown Threshold:** Reduced from 0.37 to 0.25 to reduce unknown predictions
2. **Enhanced Variant Patterns:** Added negative patterns and requires_any patterns for distinguishing `-only` vs `-or-later` license variants
3. **Improved Strong Copyleft Detection:** Addressed 0% accuracy issue on GPL/AGPL/LGPL families

## Performance Metrics

### Test Set Results (84 samples)

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Accuracy | 98.81% | ≥90% | ✅ PASS |
| Top-3 Accuracy | 100.00% | ≥97% | ✅ PASS |
| Macro F1 | 0.9835 | ≥0.85 | ✅ PASS |
| Weighted F1 | 0.9868 | ≥0.90 | ✅ PASS |
| Unknown Rate | 0.00% | ≤5% | ✅ PASS |

### Stratified Performance

#### By License Family
| Family | Accuracy | F1 | Unknown% |
|--------|----------|-----|----------|
| Permissive | 100.00% | 100.00% | 0.00% |
| Weak Copyleft | 100.00% | 100.00% | 0.00% |
| Strong Copyleft | 94.12% | 93.46% | 0.00% |
| Other | 100.00% | 100.00% | 0.00% |

#### By Data Source
| Source | Accuracy | F1 | Unknown% |
|--------|----------|-----|----------|
| SPDX Official | 100.00% | 100.00% | 0.00% |
| ScanCode DB | 97.44% | 97.26% | 0.00% |

### Calibration

- **Calibration Method:** Temperature Scaling
- **Temperature:** 0.1364
- **ECE (Expected Calibration Error):** 0.0297 (target ≤0.05)

## Supported License Classes (27)

AGPL-3.0-only, AGPL-3.0-or-later, Apache-2.0, Artistic-2.0, BSD-2-Clause, 
BSD-3-Clause, BSL-1.0, CC0-1.0, CDDL-1.0, EPL-2.0, EUPL-1.2, GPL-2.0-only, 
GPL-2.0-or-later, GPL-3.0-only, GPL-3.0-or-later, ISC, LGPL-2.1-only, 
LGPL-2.1-or-later, LGPL-3.0-only, LGPL-3.0-or-later, MIT, MPL-2.0, 
ODbL-1.0, OpenSSL, Python-2.0, Unlicense, Zlib

## Training Details

- **Training Samples:** 392
- **Validation Samples:** 84
- **Test Samples:** 84
- **Hyperparameter Search:** 50 iterations, 5-fold CV
- **Best CV F1 (macro):** 0.9354

### Hyperparameters

```json
{
  "tfidf": {
    "ngram_range": [1, 3],
    "max_features": 10000,
    "min_df": 1,
    "max_df": 0.9
  },
  "classifier": {
    "C": 10.0,
    "class_weight": "balanced",
    "solver": "lbfgs",
    "max_iter": 5000
  }
}
```

### Ensemble Thresholds

```json
{
  "rule_threshold": 0.99,
  "ml_threshold": 0.96,
  "unknown_threshold": 0.25
}
```

## Error Analysis

- **Total Errors:** 1/84 (1.19%)
- **Error Type:** Variant confusion (GPL-3.0-or-later → GPL-3.0-only)
- **Cross-Family Confusion:** 0.00%

## Usage

```python
from src.models.model_loader import load_model

# Load the ensemble classifier
ensemble = load_model()

# Predict single license
result = ensemble.predict(license_text)
print(f"License: {result.spdx_id}, Confidence: {result.confidence:.2%}")

# Top-k predictions
results = ensemble.predict_top_k(license_text, k=3)
for r in results:
    print(f"  {r.spdx_id}: {r.confidence:.2%}")
```

## Limitations

1. **Variant Confusion:** May confuse `-only` and `-or-later` variants in edge cases
2. **Long Documents:** Very long license texts may exceed model capacity
3. **License Coverage:** Only supports 27 SPDX identifiers (top licenses)
4. **Language:** English license texts only

## Files

- `pipeline.joblib` - Trained ML pipeline
- `calibrator.joblib` - Temperature scaling calibrator  
- `ensemble_config.json` - Ensemble threshold configuration
- `config.json` - Model configuration
- `metrics.json` - Training/validation metrics
- `classes.json` - Supported license classes

## Version History

| Version | Date | Changes |
|---------|------|---------|
| v1.1.0 | 2026-01-04 | Lowered unknown threshold, added variant patterns, fixed strong copyleft |
| v1.0.0 | 2026-01-04 | Initial release |

## License

This model is released under the MIT License.
