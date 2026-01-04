# Distinguishing Features for Confusable License Pairs

This report shows the top features that distinguish commonly confused licenses.

## GPL-2.0-only vs GPL-3.0-only

### Features that indicate GPL-2.0-only (not GPL-3.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 1 | `the program` | 1.7701 |
| 2 | `program` | 1.7582 |
| 5 | `program or` | 0.4885 |
| 6 | `free software` | 0.4053 |
| 7 | `free` | 0.3534 |
| 8 | `on` | 0.3303 |
| 9 | `distribute` | 0.3084 |
| 10 | `we` | 0.3075 |

### Features that indicate GPL-3.0-only (not GPL-2.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 2 | `work` | 0.8806 |
| 3 | `covered work` | 0.6990 |
| 4 | `that` | 0.5202 |
| 5 | `convey` | 0.4408 |
| 6 | `corresponding source` | 0.4404 |
| 7 | `the work` | 0.4197 |
| 8 | `the gpl` | 0.4112 |
| 10 | `covered` | 0.3765 |

## GPL-2.0-only vs GPL-2.0-or-later

### Features that indicate GPL-2.0-only (not GPL-2.0-or-later)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 8 | `on` | 0.3303 |
| 9 | `distribute` | 0.3084 |
| 10 | `we` | 0.3075 |

### Features that indicate GPL-2.0-or-later (not GPL-2.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 6 | `program is` | 0.4910 |
| 9 | `general public` | 0.3967 |
| 10 | `public license` | 0.3930 |

## GPL-3.0-only vs GPL-3.0-or-later

### Features that indicate GPL-3.0-only (not GPL-3.0-or-later)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 6 | `corresponding source` | 0.4404 |
| 7 | `the work` | 0.4197 |
| 10 | `covered` | 0.3765 |

### Features that indicate GPL-3.0-or-later (not GPL-3.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 4 | `program` | 0.5141 |
| 5 | `license` | 0.5108 |
| 8 | `gnu general` | 0.4375 |

## LGPL-2.1-only vs LGPL-3.0-only

### Features that indicate LGPL-2.1-only (not LGPL-3.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 3 | `library or` | 0.4939 |
| 4 | `the ordinary` | 0.4705 |
| 5 | `ordinary` | 0.3682 |
| 6 | `the lesser` | 0.3511 |
| 7 | `we` | 0.3211 |
| 8 | `it` | 0.3035 |
| 9 | `uses the` | 0.2993 |
| 10 | `library and` | 0.2991 |

### Features that indicate LGPL-3.0-only (not LGPL-2.1-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 1 | `combined` | 1.0195 |
| 2 | `combined work` | 0.9464 |
| 3 | `the combined` | 0.7505 |
| 5 | `work` | 0.6581 |
| 6 | `gnu gpl` | 0.6482 |
| 7 | `the gnu` | 0.6432 |
| 8 | `application` | 0.6404 |
| 9 | `gnu` | 0.6399 |

## LGPL-3.0-only vs LGPL-3.0-or-later

### Features that indicate LGPL-3.0-only (not LGPL-3.0-or-later)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 5 | `work` | 0.6581 |
| 8 | `application` | 0.6404 |

### Features that indicate LGPL-3.0-or-later (not LGPL-3.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 9 | `gnu lesser` | 0.6744 |
| 10 | `version` | 0.6572 |

## AGPL-3.0-only vs GPL-3.0-only

### Features that indicate AGPL-3.0-only (not GPL-3.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 3 | `affero` | 0.6887 |
| 5 | `corresponding` | 0.5153 |
| 7 | `the corresponding` | 0.4842 |
| 8 | `network` | 0.4801 |
| 9 | `source` | 0.4731 |
| 10 | `license` | 0.4634 |

### Features that indicate GPL-3.0-only (not AGPL-3.0-only)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 4 | `that` | 0.5202 |
| 5 | `convey` | 0.4408 |
| 7 | `the work` | 0.4197 |
| 8 | `the gpl` | 0.4112 |
| 9 | `it` | 0.3948 |
| 10 | `covered` | 0.3765 |

## MIT vs ISC

### Features that indicate MIT (not ISC)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 1 | `the software` | 1.3837 |
| 2 | `deal in` | 0.7056 |
| 3 | `person obtaining` | 0.7056 |
| 4 | `deal` | 0.7056 |
| 5 | `to deal` | 0.7056 |
| 6 | `restriction including` | 0.7056 |
| 7 | `documentation files` | 0.7056 |
| 8 | `software` | 0.6922 |
| 9 | `persons to` | 0.6146 |
| 10 | `without restriction` | 0.5921 |

### Features that indicate ISC (not MIT)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 1 | `isc` | 1.2736 |
| 2 | `granted provided` | 0.6968 |
| 3 | `without fee` | 0.6968 |
| 4 | `fee is` | 0.6968 |
| 5 | `distribute this` | 0.6806 |
| 6 | `use copy` | 0.6757 |
| 7 | `this software` | 0.6317 |
| 8 | `notice appear` | 0.5545 |
| 9 | `internet` | 0.5447 |
| 10 | `action` | 0.5354 |

## BSD-2-Clause vs BSD-3-Clause

### Features that indicate BSD-2-Clause (not BSD-3-Clause)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 4 | `notice this` | 0.6576 |
| 5 | `following disclaimer` | 0.6547 |
| 6 | `conditions and` | 0.6446 |
| 7 | `list of` | 0.5500 |
| 8 | `list` | 0.5469 |
| 9 | `above copyright` | 0.5199 |
| 10 | `binary` | 0.4644 |

### Features that indicate BSD-3-Clause (not BSD-2-Clause)

| Rank | Feature | Coefficient |
|------|---------|-------------|
| 2 | `contributors` | 0.6816 |
| 3 | `without specific` | 0.6635 |
| 4 | `contributors may` | 0.6409 |
| 5 | `its contributors` | 0.6244 |
| 6 | `prior written` | 0.6015 |
| 7 | `products derived` | 0.5983 |
| 8 | `written permission` | 0.5832 |
