# EarlyAlert cohort data

These two files support a model risk assessment of a fictional college early-warning system. Each row represents one first-year student in an intake cohort. The model flags students for advisor outreach. The outcome is whether the student returned for a second year.

| Intake | File | Students | Did not return | Non-return rate |
| --- | --- | ---: | ---: | ---: |
| Fall 2023 | [XY_fall2023_cohort.csv](XY_fall2023_cohort.csv) | 4,200 | 1,011 | 24.07% |
| Fall 2025 | [XY_fall2025_cohort.csv](XY_fall2025_cohort.csv) | 3,900 | 1,417 | 36.33% |

[Analysis notebook](../notebooks/model_drift_audit.ipynb) · [Model Risk Assessment Report](../docs/model_drift_audit_report.pdf)

## Which records enter each analysis?

- **Model development.** The notebook uses a stratified 75/25 split of Fall 2023 with random seed 42. It fits the preprocessing steps and the class-weighted logistic regression on 3,150 records.
- **Performance and recall.** The 2023 holdout contains 1,050 students, including 253 who did not return (24.10%). The model scores all 3,900 students in 2025 without refitting. Scores of 0.30 or higher trigger an alert. The report uses scores for ranking and thresholding. Probability calibration has not been established.
- **Feature drift and observed rates.** These comparisons use both full cohorts. This explains why the 2023 rate above differs slightly from the holdout rate in the report.
- **Domain classification.** A separate model predicts cohort membership from the same 14 features. It uses its own preprocessing and stratified split. Its AUC measures how easily the cohorts can be distinguished.

## Data dictionary

Both CSVs have the same 16 columns. Ranges below are observed across the two files. They are descriptive, not validation limits. For the binary indicators, 1 indicates the named status and 0 indicates its absence.

| Column | Role or format | Meaning and observed values |
| --- | --- | --- |
| `student_id` | Identifier | Student record key. Excluded from the predictors. |
| `intake_term` | Cohort label | Fall 2023 or Fall 2025. Excluded from the predictors. |
| `program` | Category | Business, Computer Programming, Health Sciences, Hospitality, Media Design or Skilled Trades. |
| `delivery_mode` | Category | `in_person`, `hybrid` or `online`. |
| `age` | Integer | Age in years, 17–51. |
| `international` | Binary | International student status. The notebook treats 0 as domestic. |
| `first_generation` | Binary | First-generation student indicator. The source does not specify the parental education criterion. |
| `financial_aid` | Binary | Financial aid indicator. Aid type and timing are unspecified. |
| `hs_average` | Numeric | High school average, 55.0–99.0. |
| `credits_attempted` | Integer | Number of credits attempted, 9–18. |
| `work_hours_week` | Integer | Weekly hours worked, 0–45. |
| `commute_minutes` | Integer | Commute duration in minutes, 0–185. |
| `lms_logins_first4wks` | Integer | Learning management system logins in the first four weeks, 4–242. Confirm comparable counting rules across vendors. |
| `assignments_submitted_pct` | Integer | Percentage of assignments submitted, 8–100. |
| `outstanding_balance` | Integer | Amount owed, 0–6,460. Currency and the measurement date are unspecified. |
| `did_not_return` | Binary target | 1 if the student did not return for year two, 0 if the student returned. This field does not identify a reason for leaving. |

### Derived feature

The notebook creates `has_balance = (outstanding_balance > 0).astype(int)` in memory. It retains the original amount. The 13 raw predictors and this indicator give 14 features before categorical encoding. Neither CSV needs an extra column.

## Balance status and outcomes

| Intake | Balance status | Students | Did not return | Non-return rate |
| --- | --- | ---: | ---: | ---: |
| Fall 2023 | No balance | 3,083 | 738 | 23.94% |
| Fall 2023 | Balance owing | 1,117 | 273 | 24.44% |
| Fall 2025 | No balance | 2,808 | 781 | 27.81% |
| Fall 2025 | Balance owing | 1,092 | 636 | 58.24% |

The share with a balance rose from 26.60% to 28.00%. The gap in non-return rates widened by 29.93 percentage points. This pattern warrants checking whether balance status now carries different information about risk. It does not establish a policy effect.

## Integrity and use

Both files contain unique student IDs within each cohort and no missing values under the notebook's CSV parser. These checks cannot establish that definitions or measurement dates stayed consistent. Before reproducing the audit, preserve the original file names and headers in `data/`, then run the notebook from the repository root or `notebooks/`.

The records accompany an educational simulation. The available materials do not identify the original data provider, document how the records were generated or specify a redistribution licence. Confirm reuse rights before republishing the data. Do not use this exercise to make decisions about real students.
