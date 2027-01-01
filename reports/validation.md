# ShiftBike | Data validation

All structural checks passed for January 2018 through November 2026.

Verified 107 ZIPs (1,346,571,669 bytes) against their collected SHA-256 hashes.
All monthly row totals reconcile. Each eligible date has 336 preceding inputs and 24 observed labels.

| Measure | Count |
|---|---:|
| rows | 38,649,032 |
| retained | 38,627,886 |
| invalid | 0 |
| outside | 21,146 |
| duplicates | 0 |
| observed hours | 78,051 |
| unverified_empty hours | 75 |
| clock_change hours | 18 |
| Total hours | 78,144 |
| Eligible dates | 3,164 |

| Split | Dates | Eligible | Excluded |
|---|---:|---:|---:|
| train | 2,191 | 2,105 | 86 |
| development | 366 | 364 | 2 |
| confirmation | 365 | 363 | 2 |
| test | 334 | 332 | 2 |

## Coverage caveats

A matching checksum confirms file integrity against the collection manifest. It cannot prove provider completeness.
Out-of-month starts are excluded to avoid overlapping files. Some boundary trips may be lost.
Legacy files lack ride IDs. Duplicate checks apply within each month when IDs exist.
Unverified empty hours and clock changes are masked. Excluding dates with missing labels may underrepresent quiet days.

Review monthly_audit.csv and flagged_hours.csv before training.
