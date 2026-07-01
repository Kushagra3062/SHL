# Data Pipeline

## Overview

`build_catalog.py` loads the raw SHL product catalog, filters to Individual Test Solutions,
normalizes fields, and writes the result to both JSON and SQLite.

## Filter Rule

Records are **excluded** (classified as Job Solutions / bundles / report-addons) if:

1. **Description contains "Job-Focused Assessment"** — These are pre-packaged job solution bundles
   (e.g., "Manufacturing & Industrial - Mechanical Focus 8.0").
2. **Only key is "Assessment Exercises"** — Assessment centre exercise bundles, not individual tests.
3. **Name contains "Report" AND has no duration AND minimal description** — Report add-ons
   for other products (e.g., "Verify Interactive Ability Report"), not standalone tests.

All remaining items with `status == "ok"` are kept as Individual Test Solutions.

## Test Type Code Mapping

| Catalog Key                       | Code |
|-----------------------------------|------|
| Ability & Aptitude                | A    |
| Biodata & Situational Judgment    | B    |
| Competencies                      | C    |
| Development & 360                 | D    |
| Knowledge & Skills                | K    |
| Personality & Behavior            | P    |
| Simulations                       | S    |

Multiple keys produce comma-joined codes in catalog order (e.g., `"A,S"`, `"C,K"`).
The key "Assessment Exercises" is ignored in code derivation.

## Row Counts

| Stage             | Count |
|-------------------|-------|
| Raw catalog       | 377   |
| Excluded          | 10    |
| **Final catalog** | **367** |

### Exclusion Breakdown

| Reason                                                    | Count |
|-----------------------------------------------------------|-------|
| Description contains 'Job-Focused Assessment'             | 5     |
| Report add-on with no duration and minimal description    | 4     |
| Only key is 'Assessment Exercises'                        | 1     |

## Outputs

- `data/processed/catalog.json` — Normalized JSON catalog (367 records)
- `data/processed/catalog.db` — SQLite database with indexed `assessments` table
- `data/raw/filter_log.json` — Detailed exclusion log
