# Error Analysis Report

## Summary

- **Total Samples:** 84
- **Total Errors:** 26
- **Error Rate:** 30.95%

## Error Categories

| Category | Count | Percentage |
|----------|-------|------------|
| unknown_prediction | 25 | 96.2% |
| variant_confusion | 1 | 3.8% |

## Confidence Analysis

- **Mean confidence (correct predictions):** 0.7236
- **Mean confidence (incorrect predictions):** 0.2725

## Top Confusion Pairs

| True Label | Predicted Label | Count |
|------------|-----------------|-------|
| GPL-3.0-only | UNKNOWN | 4 |
| GPL-2.0-only | UNKNOWN | 4 |
| LGPL-3.0-only | UNKNOWN | 3 |
| AGPL-3.0-only | UNKNOWN | 3 |
| LGPL-2.1-or-later | UNKNOWN | 2 |
| GPL-3.0-or-later | UNKNOWN | 2 |
| LGPL-2.1-only | UNKNOWN | 2 |
| AGPL-3.0-or-later | UNKNOWN | 2 |
| GPL-2.0-or-later | UNKNOWN | 2 |
| LGPL-3.0-only | LGPL-3.0-or-later | 1 |

## Classes with Highest Error Rates

| Class | Error Rate |
|-------|------------|
| GPL-3.0-only | 100.00% |
| LGPL-3.0-only | 100.00% |
| LGPL-2.1-or-later | 100.00% |
| GPL-3.0-or-later | 100.00% |
| AGPL-3.0-only | 100.00% |
| GPL-2.0-only | 100.00% |
| AGPL-3.0-or-later | 100.00% |
| GPL-2.0-or-later | 100.00% |
| LGPL-2.1-only | 66.67% |
| LGPL-3.0-or-later | 50.00% |

## Sample Misclassifications

### Unknown Prediction

**Sample 430**: `GPL-3.0-only` → `UNKNOWN` (conf: 0.20)

> GNU GENERAL PUBLIC LICENSE  Version 3, 29 June <YEAR>   Copyright (C) <YEAR> Free Software Foundation, Inc. <<URL>>  Everyone is permitted to copy and distribute verbatim copies  of this license docum...

**Sample 443**: `LGPL-2.1-or-later` → `UNKNOWN` (conf: 0.34)

> This library is free software; you can redistribute it and/or modify it under the terms of the GNU Lesser General Public License as published by the Free Software Foundation; either version 2.1 of the...

**Sample 415**: `GPL-3.0-or-later` → `UNKNOWN` (conf: 0.21)

> This program is free software:  you can redistribute it    and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3   of the Li...

### Variant Confusion

**Sample 488**: `LGPL-3.0-only` → `LGPL-3.0-or-later` (conf: 0.41)

> GNU LESSER GENERAL PUBLIC LICENSE  VERSION 3, 29 JUNE <YEAR>   Copyright (C) <YEAR> Free Software Foundation, Inc. <<URL>>  Everyone is permitted to copy and distribute verbatim copies  of this licens...


## Recommendations

1. **Lower unknown threshold**: Many errors are UNKNOWN predictions. Consider lowering `unknown_threshold` to reduce unknown rate.
2. **Add variant-specific features**: The model confuses `-only` and `-or-later` variants. Add explicit patterns for these.
3. **Confidence is well-calibrated**: Incorrect predictions have lower confidence, suggesting the model knows when it's uncertain.
