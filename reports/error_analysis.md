# Error Analysis Report

## Summary

- **Total Samples:** 84
- **Total Errors:** 1
- **Error Rate:** 1.19%

## Error Categories

| Category | Count | Percentage |
|----------|-------|------------|
| variant_confusion | 1 | 100.0% |

## Confidence Analysis

- **Mean confidence (correct predictions):** 0.8250
- **Mean confidence (incorrect predictions):** 0.5363

## Top Confusion Pairs

| True Label | Predicted Label | Count |
|------------|-----------------|-------|
| GPL-3.0-or-later | GPL-3.0-only | 1 |

## Classes with Highest Error Rates

| Class | Error Rate |
|-------|------------|
| GPL-3.0-or-later | 50.00% |

## Sample Misclassifications

### Variant Confusion

**Sample 409**: `GPL-3.0-or-later` → `GPL-3.0-only` (conf: 0.54)

> This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License,...


## Recommendations

2. **Add variant-specific features**: The model confuses `-only` and `-or-later` variants. Add explicit patterns for these.
3. **Confidence is well-calibrated**: Incorrect predictions have lower confidence, suggesting the model knows when it's uncertain.
