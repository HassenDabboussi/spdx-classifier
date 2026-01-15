# Error Analysis Report

## Summary

- **Total Samples:** 283
- **Total Errors:** 12
- **Error Rate:** 4.24%

## Error Categories

| Category | Count | Percentage |
|----------|-------|------------|
| cross_family | 8 | 66.7% |
| unknown_prediction | 4 | 33.3% |

## Confidence Analysis

- **Mean confidence (correct predictions):** 0.7394
- **Mean confidence (incorrect predictions):** 0.4416

## Top Confusion Pairs

| True Label | Predicted Label | Count |
|------------|-----------------|-------|
| CDDL-1.0 | CDDL-1.1 | 5 |
| CDDL-1.1 | CDDL-1.0 | 2 |
| CDDL-1.1 | UNKNOWN | 2 |
| CPL-1.0 | UNKNOWN | 1 |
| LGPL-3.0-or-later | MIT | 1 |
| MPL-1.1 | UNKNOWN | 1 |

## Classes with Highest Error Rates

| Class | Error Rate |
|-------|------------|
| CDDL-1.0 | 83.33% |
| CDDL-1.1 | 66.67% |
| LGPL-3.0-or-later | 16.67% |
| MPL-1.1 | 16.67% |
| CPL-1.0 | 16.67% |

## Sample Misclassifications

### Cross Family

**Sample 5**: `CDDL-1.0` → `CDDL-1.1` (conf: 0.43)

> /*  * COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0  *  * 1. Definitions.  *  * 1.1. Contributor means each individual or entity that creates or contributes to the creation of Modific...

**Sample 38**: `CDDL-1.1` → `CDDL-1.0` (conf: 0.47)

> // COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) // Version 1.1 // // 1. Definitions. // // 1.1. “Contributor” means each individual or entity that creates or contributes to the creation of Modif...

**Sample 42**: `CDDL-1.0` → `CDDL-1.1` (conf: 0.43)

> // COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL) Version 1.0 // // 1. Definitions. // // 1.1. Contributor means each individual or entity that creates or contributes to the creation of Modificati...

### Unknown Prediction

**Sample 111**: `CPL-1.0` → `UNKNOWN` (conf: 0.41)

> Common Public License Version 1.0  THE ACCOMPANYING PROGRAM IS PROVIDED UNDER THE TERMS OF THIS COMMON PUBLIC LICENSE ("AGREEMENT"). ANY USE, REPRODUCTION OR DISTRIBUTION OF THE PROGRAM CONSTITUTES RE...

**Sample 185**: `CDDL-1.1` → `UNKNOWN` (conf: 0.41)

> // COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL)Version 1.1 // // 1. Definitions. // // 1.1. "Contributor" means each individual or entity that creates or contributes to the creation of Modificat...

**Sample 249**: `CDDL-1.1` → `UNKNOWN` (conf: 0.41)

> # COMMON DEVELOPMENT AND DISTRIBUTION LICENSE (CDDL)Version 1.1 # # 1. Definitions. # # 1.1. "Contributor" means each individual or entity that creates or contributes to the creation of Modifications....


## Recommendations

3. **Confidence is well-calibrated**: Incorrect predictions have lower confidence, suggesting the model knows when it's uncertain.
