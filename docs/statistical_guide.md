# Reading a model drift audit

[Project overview](../README.md) · [Executed notebook](../notebooks/model_drift_audit.ipynb) · [Data dictionary](../data/README.md) · [Risk assessment](model_drift_audit_report.pdf)

**How can a feature stay green while the model misses more than half of the students at risk in that group?** To answer this, count three things separately. How many students have a balance? How many of them do not return? How many of those students receive an alert?

This guide uses the simulated EarlyAlert cohorts. You can follow the arithmetic without running Python. The code names beside each example help you find the calculation in the notebook.

## 1. Choose the right denominator

| Question | Fall 2023 | Fall 2025 | Why these rows? |
|---|---:|---:|---|
| Who trained the risk model? | 3,150 | 0 | Only the training set fits the preprocessing and model. |
| How well did the alerts work? | 1,050 | 3,900 | The 2023 holdout and the later cohort were unseen during training. |
| Did inputs or observed outcomes change? | 4,200 | 3,900 | Full cohorts describe the two populations. |

The 1,050 holdout records are part of the 4,200. Adding them again would double-count students. The stratified split preserves roughly the same non-return rate in both parts of 2023.

The notebook removes the identifier, intake term and target from the predictors. It keeps the amount owed and adds `has_balance` for any amount above zero. That gives **13 raw predictors plus one derived indicator**. The amount answers “how much?” while the indicator answers “anything at all?”

The pipeline standardizes eight numeric inputs, passes through four binary indicators and one-hot encodes two categorical inputs. It fits class-weighted logistic regression. A score **at least 0.30** generates an alert. This cutoff controls an individual decision. PSI cutoffs describe changes across a population.

## 2. Rebuild the performance table

In this audit, “positive” means the student did not return. Look for `cm` and `cm25`. Scikit-learn places actual outcomes in rows and predictions in columns, in the order `[[TN, FP], [FN, TP]]`.

| Count | What happened | 2023 holdout | 2025 cohort |
|---|---|---:|---:|
| TN | Returned, no alert | 378 | 2,071 |
| FP | Returned, alert | 419 | 412 |
| FN | Did not return, no alert | 26 | 689 |
| TP | Did not return, alert | 227 | 728 |

| Measure | Calculation for 2025 | 2023 | 2025 |
|---|---|---:|---:|
| Accuracy | Correct decisions ÷ all = (2,071 + 728) / 3,900 | 57.62% | 71.77% |
| Recall | TP / (TP + FN) = 728 / 1,417 | 89.72% | 51.38% |
| Miss rate | FN / (TP + FN) = 689 / 1,417 | 10.28% | 48.62% |
| Precision | TP / (TP + FP) = 728 / 1,140 | 35.14% | 63.86% |
| Alert rate | (TP + FP) / all = 1,140 / 3,900 | 61.52% | 29.23% |
| Observed non-return rate | (TP + FN) / all = 1,417 / 3,900 | 24.10% | 36.33% |
| Mean model score | Average of all individual scores | 0.4215 | 0.2244 |
| ROC AUC | Compare the ordering of scores across outcome pairs | 0.8029 | 0.7536 |

**Why accuracy rose.** For every 100 students, correct no-alert decisions rose from 36.00 to 53.10. Correct alerts fell from 21.62 to 18.67. The first change outweighed the second. Recall fell because the pool needing an alert grew as a share of the cohort while the share correctly alerted shrank.

**What AUC adds.** Draw a non-returner and a returner at random. An AUC of 0.7536 means the model ranks the non-returner higher about 75% of the time, counting a tie as half a win. Changing the threshold can change recall and precision while leaving this ranking unchanged.

**What the scores mean.** Class weighting changes how much each class contributes during fitting. Treat the outputs as ranking scores until calibration is evaluated. The notebook's `score_gap` subtracts the group mean score from the observed rate. For the 2025 balance group, 0.5824 − 0.2340 = 0.3484. To assess calibration, compare observed frequencies with predicted values across score bands on unseen data.

## 3. Calculate PSI by hand

The population stability index compares the share of records in each bin. Let **p** be the 2023 share and **q** the 2025 share. Use proportions from 0 to 1 and the natural logarithm.

```text
Contribution of one bin = (q − p) × ln(q / p)
PSI = sum of the contributions across all bins
```

A growing bin gives two positive factors. A shrinking bin gives two negative factors. Both contributions are positive, so gains and losses do not cancel.

| Balance status | 2023 share p | 2025 share q | Contribution |
|---|---:|---:|---:|
| Owing | 1,117 / 4,200 | 1,092 / 3,900 | 0.0007231 |
| None | 3,083 / 4,200 | 2,808 / 3,900 | 0.0002714 |
| Total | 100% | 100% | **0.0009945** |

Rounded to four decimals, this gives **0.0010 (GREEN)**. Try this in a Python cell.

```python
from math import log

p = 1117 / 4200
q = 1092 / 3900
psi = (q - p) * log(q / p) + (p - q) * log((1 - q) / (1 - p))
print(f"{psi:.4f}")  # 0.0010
```

### How the notebook handles numeric values

- **`psi_numeric`** requests ten quantile groups from 2023. It removes duplicate edges, adds outer boundaries at negative and positive infinity and applies the same cuts to both years. Ties and the outer intervals mean the final number of bins can differ from ten.
- **`psi_categorical`** aligns category names across both cohorts. Binary indicators use this same function.
- Both functions floor very small bin proportions at `1e-6` to avoid division by zero and undefined logarithms. The colour is assigned before rounding.

**Why the LMS value is so large.** The highest 2023 login count was 103. In 2025, 328 of 3,900 records exceeded 103. The upper bin therefore compares an empty reference bin, floored to 0.000001, with about 8.41% of the later cohort. That bin alone contributes about 0.95 to the total PSI. The exact PSI depends on the bin edges and floor. Keep both fixed when comparing results.

## 4. Read all 14 feature flags

The notebook field `colour` in `psi_df` depends on PSI alone. These are review conventions chosen for this audit. They are independent of p-values and model accuracy.

| Label | Threshold | Count | Practical response |
|---|---|---:|---|
| 🔴 RED | PSI ≥ 0.25 | 3 | Investigate definitions, collection and changes in population mix. |
| 🟡 AMBER | 0.10 ≤ PSI < 0.25 | 2 | Review affected groups and track the next cohort. |
| 🟢 GREEN | PSI < 0.10 | 9 | Continue outcome monitoring even when the input looks stable. |

### Numeric features

| Feature | PSI | Flag | KS D | p-value | Wasserstein distance |
|---|---:|---|---:|---:|---:|
| `lms_logins_first4wks` | 3.4637 | RED | 0.6689 | Below numerical precision | 34.6237 logins |
| `commute_minutes` | 0.4099 | RED | 0.2541 | 3.60e−115 | 7.8107 min |
| `age` | 0.1427 | AMBER | 0.1561 | 1.79e−43 | 2.0403 years |
| `work_hours_week` | 0.0228 | GREEN | 0.0551 | 8.80e−6 | 1.3858 hours |
| `assignments_submitted_pct` | 0.0150 | GREEN | 0.0444 | 6.64e−4 | 1.3708 percentage points |
| `hs_average` | 0.0073 | GREEN | 0.0256 | 0.138 | 0.2596 grade points |
| `outstanding_balance` | 0.0044 | GREEN | 0.0140 | 0.813 | 18.4978 amount units |
| `credits_attempted` | 0.0011 | GREEN | 0.0128 | 0.890 | 0.0505 credits |

### Binary and categorical features

| Feature | PSI | Flag | Chi-square | p-value |
|---|---:|---|---:|---:|
| `delivery_mode` | 0.4468 | RED | 834.1501 | 7.36e−182 |
| `international` | 0.1575 | AMBER | 303.5901 | 5.44e−68 |
| `program` | 0.0042 | GREEN | 8.5604 | 0.128 |
| `has_balance` | 0.0010 | GREEN | 1.9418 | 0.163 |
| `first_generation` | 0.0001 | GREEN | 0.1621 | 0.687 |
| `financial_aid` | 0.0001 | GREEN | 0.1930 | 0.660 |

> **Notebook reading tip.** In `drift_comparison`, check the `test` column first. The columns `KS_stat` and `KS_p` also store the chi-square statistic and its p-value on categorical rows. A blank Wasserstein value on those rows means the distance was not calculated.

## 5. Interpret the cross-checks

### KS compares cumulative shares

Imagine sliding a cutoff from the smallest to the largest login count. At each cutoff, count the share of each cohort at or below it. The largest absolute difference is the two-sample Kolmogorov–Smirnov statistic, D.

| At most 41 logins | Count | Share |
|---|---:|---:|
| 2023 | 3,645 / 4,200 | 86.79% |
| 2025 | 776 / 3,900 | 19.90% |

The largest gap is 66.89 percentage points, so **D = 0.6689**. The cutoff of 41 comes from comparing the distributions. It has no role in deciding which students receive an alert.

### Wasserstein distance keeps the units

Line up both cohorts from low to high. Compare matching percentiles and average the absolute differences across the full distribution. This is the intuition behind the one-dimensional Wasserstein distance. A distance of **34.62 logins** describes how far the distributions are apart. It does not track individual students across years.

The medians rose from 27 to 59. Their 32-login difference describes just the middle. Wasserstein uses the entire distribution. Avoid ranking minutes against logins using this distance because their units differ.

### Chi-square compares counts

For delivery mode, build a table with one row per category and one column per year. If year and delivery mode were independent, each year's expected online count would follow the pooled online share.

| Delivery mode | 2023 | 2025 |
|---|---:|---:|
| In person | 2,975 | 1,728 |
| Hybrid | 806 | 792 |
| Online | 419 | 1,380 |

The pooled online share is 1,799 / 8,100. Under independence, 2025 would have about **866** online students. We observe **1,380**. The statistic adds the squared deviations divided by the expected count across all six cells. Here χ² = 834.1501 with two degrees of freedom. The data provide strong evidence that the mix changed. Check the counts to learn which categories grew.

### Why a green flag can have a small p-value

For weekly work hours, PSI is **0.0228 (GREEN)** while the KS p-value is **0.0000088**. With thousands of records, even a modest difference can be detectable. The largest cumulative gap here is 5.51 percentage points. Whether that difference warrants action depends on its consequences for alerts.

A p-value asks how often a test statistic at least this extreme would occur if the null hypothesis and test assumptions held. It cannot give the probability that a feature caused the missed cases. The notebook reports unadjusted tests across multiple features. Many numeric fields have ties, so treat continuous KS reference p-values with care. A displayed p-value of zero for logins reflects numerical limits.

## 6. Separate the two AUCs

| Question | Target coded 1 | Held-out ROC AUC |
|---|---|---:|
| Which students will not return? | Did not return | 0.8029 in 2023 and 0.7536 in 2025 |
| Which cohort did a row come from? | Fall 2025 | 0.9709 |

The second model, `domain_model`, pools 8,100 rows and holds out 25% stratified by year. A fresh copy of the preprocessing pipeline prevents the year classifier from changing the original risk model. The notebook verifies that the original 2025 scores remain unchanged.

A year classifier near 0.50 would rank the cohorts about as well as chance. The notebook describes values below 0.60 as little or no detected separation, 0.60 to below 0.70 as noticeable, 0.70 to below 0.80 as substantial and 0.80 or higher as strong. These labels apply to the classifier used here. A weak classifier could miss real differences.

**Why one variable can look different in two tables.** Assignment submission has a green PSI of 0.0150, yet its coefficient in the year classifier is −1.9660. PSI examines one distribution at a time. The coefficient describes the direction of the association with year while the other model inputs are held fixed. Numeric predictors are standardized, while indicators have different scales. Absolute coefficients are clues for follow-up, not causal contributions to lost recall.

## 7. Investigate the green balance flag

### Did the group become more common?

Only slightly. Balance prevalence went from 26.60% to 28.00%. The PSI of 0.0010 captures that small shift.

### Did the outcome change within the group?

Use the full cohorts for this question. Each denominator below includes everyone in the indicated group.

| Non-return rate | Fall 2023 | Fall 2025 |
|---|---:|---:|
| Balance owing | 273 / 1,117 = 24.44% | 636 / 1,092 = 58.24% |
| No balance | 738 / 3,083 = 23.94% | 781 / 2,808 = 27.81% |
| Difference within year | +0.50 percentage points | +30.43 percentage points |

The gap widened by **29.93 percentage points**. The notebook uses unrounded rates. It calculates an approximate 95% confidence interval of **25.46 to 34.39 percentage points** for the widening.

For readers checking the calculation, each of the four independent group proportions contributes `p × (1 − p) / n` to the estimated variance. Add those four terms, take the square root and multiply by 1.96 to obtain the margin on each side. This interval quantifies sampling uncertainty under the independent-binomial assumption. It cannot account for changes in how balances were recorded or which students joined each group.

### Did the model identify the students who did not return?

Switch to evaluation records only. Divide correct alerts by actual non-returners in each group.

| Recall | 2023 holdout | 2025 cohort | 2025 missed |
|---|---:|---:|---:|
| Balance owing | 61 / 68 = 89.71% | 284 / 636 = 44.65% | 352 |
| No balance | 166 / 185 = 89.73% | 444 / 781 = 56.85% | 337 |

The missed counts reconcile exactly. **352 + 337 = 689**. The 2023 balance recall is based on only 68 non-returners, so a few cases can move it noticeably. Adding misses across balance groups is valid. Adding them again across age groups would count the same students twice.

The evidence points to **potential concept drift**. We observed a change in the outcome rate conditional on balance status. Students within each balance group may also differ in age, delivery mode or other characteristics across years. Compare similar students and verify the timing of balances before attributing the change to the deregistration policy in the scenario.

## 8. Try one check in the notebook

After running the drift cells, paste the following into a new cell. It uses only the existing data frames.

```python
for year, frame in [(2023, X23), (2025, X25)]:
    logins = frame["lms_logins_first4wks"]
    print(year, "at most 41:", (logins <= 41).sum(),
          "above 103:", (logins > 103).sum())

print(psi_df.groupby("colour").size())
```

Expect 3,645 and 776 students at or below 41 logins, then 0 and 328 above 103. The flags should total **2 AMBER, 9 GREEN and 3 RED**. Try a cutoff of 30 instead of 41. The cumulative gap at that point can only be smaller than or equal to the maximum reported by KS.

[Return to the README](../README.md) · [Open the notebook](../notebooks/model_drift_audit.ipynb)
