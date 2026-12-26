![EarlyAlert model drift audit. Accuracy rose from 57.62% to 71.77% while recall fell from 89.72% to 51.38%.](assets/banner.png)

# EarlyAlert model drift audit

A college built EarlyAlert to help advisors identify first-year students at risk of not returning for a second year. In the Fall 2023 holdout sample, it flagged 89.72% of students who did not return. Two years later, **accuracy rose, yet the model missed 689 of 1,417 non-returners**. I investigated what had changed in the student data, the overall non-return rate and the relationship between risk factors and outcomes. The findings led me to recommend pausing automated alerts while the college checks the data and tests a revised model.

I audited a first-year early warning model using 8,100 records from two simulated college cohorts. I kept the model and alert threshold fixed to see how well the original rule worked two years later. I then investigated changes in the input data and compared missed cases across student groups.

## Key features

- **Follow one decision rule across two years.** Train a logistic regression model on Fall 2023 data, freeze the pipeline and apply the same 0.30 alert threshold in 2025.
- **Read a confusion matrix.** Count the students who received alerts and the students the model missed.
- **Investigate 14 inputs.** Compare population stability index (PSI) flags with distribution tests and a classifier trained to identify the cohort.
- **Look inside a green flag.** Check whether students with an outstanding balance still had similar outcomes two years later.

[**Audit notebook**](notebooks/model_drift_audit.ipynb) · [**Data dictionary**](data/README.md) · [**Statistics guide**](docs/statistical_guide.md) · [**Model risk report**](docs/model_drift_audit_report.pdf)

## Why accuracy rose while recall fell

The model became more selective. In 2025 it flagged 1,140 students, of whom 728 did not return. Those 728 students accounted for **63.86% of alerts** (precision) but only **51.38% of all non-returners** (recall).

![Comparison of the Fall 2023 holdout and Fall 2025 cohort. The alert rate fell from 61.52% to 29.23% at a fixed score threshold of 0.30.](assets/model_performance.png)

### Count the cases before comparing percentages

A positive case means a student did **not** return. Read across each row to see what the model did in Fall 2025.

| Actual outcome | Alert | No alert | Total |
|---|---:|---:|---:|
| Did not return | 728 true positives | 689 false negatives | 1,417 |
| Returned | 412 false positives | 2,071 true negatives | 2,483 |
| Total | 1,140 | 2,760 | 3,900 |

Start with the same 728 correct alerts. Divide by **1,140 alerts** to measure precision. Divide by **1,417 non-returners** to measure recall. Advisors planning their workload care about the first denominator. Advisors checking who was overlooked need the second.

The share of students who returned and received no alert rose from 36.00% to 53.10% of each evaluation sample. That gain outweighed the decline in the share of correctly flagged non-returners, lifting accuracy. ROC AUC fell from 0.8029 to 0.7536, so the model also became less effective at ranking students by risk.

## Which inputs changed?

Median logins in the first four weeks rose from **27 to 59** after a change of learning management system (LMS) in the case scenario. Before treating the increase as higher engagement, I would check whether the two platforms counted the same events over the same period.

![Five largest shifts among 14 features. LMS logins had a Population Stability Index of 3.4637, followed by delivery mode at 0.4468 and commute time at 0.4099.](assets/feature_drift.png)

### How to read the red, amber and green labels

PSI compares how often values fall into the same groups in two cohorts. If the proportions match exactly, PSI is zero. Larger values mean the distribution has shifted more. The notebook assigns **one colour per feature** using these review thresholds.

| Label | PSI rule | Features | Example and next check |
|---|---|---:|---|
| 🔴 RED | PSI ≥ 0.25 | 3 | LMS logins (3.4637). Check how each platform recorded events. |
| 🟡 AMBER | 0.10 ≤ PSI < 0.25 | 2 | Age (0.1427). Compare the age mix and recall by age group. |
| 🟢 GREEN | PSI < 0.10 | 9 | Balance indicator (0.0010). Check outcomes within each group. |

These cutoffs set review priorities for this audit. A red label cannot establish why performance changed. A green label only tells us that the feature's overall distribution changed little.

### What did the other tests add?

For LMS logins, the largest difference occurred at **41 logins**. In 2023, 86.79% of students logged in at most 41 times, compared with 19.90% in 2025. The **Kolmogorov–Smirnov (KS)** statistic records that maximum gap as 0.6689. The **Wasserstein distance** describes the shift in the original units, about 34.62 logins. For categories such as delivery mode, a **chi-square test** checks whether the mix differs between years.

A separate classifier could distinguish the two cohorts with a held-out **ROC AUC of 0.9709**. Its target was intake year. The result confirms that the cohorts were distinguishable. It cannot tell us which changes drove the loss of recall.

## What stable inputs can hide

The share of students with an outstanding balance changed from 26.60% to 28.00%. The balance indicator’s Population Stability Index (PSI) was just 0.0010. Yet among students with a balance, the non-return rate more than doubled.

![Students with a balance had a non-return rate of 24.44% in 2023 and 58.24% in 2025. Recall for this group fell from 89.71% to 44.65%.](assets/subgroup_analysis.png)

Students with a balance made up **28% of the 2025 cohort** but accounted for **352 of the 689 missed cases**. The non-return rate gap between students with and without a balance widened by 29.93 percentage points.

This is a signal of **potential concept drift**. The scenario includes a new deregistration policy for unpaid balances. Changes in the mix of students within each group could also explain part of the gap. A follow-up analysis should check when balances were recorded and compare students with similar characteristics across years.

[Work through the PSI calculation, all 14 feature results and the confidence interval for the gap](docs/statistical_guide.md)

## Recommendation

**I recommend pausing automated alerts while maintaining advisor-led outreach.** Despite higher accuracy, recall fell to 51.38%, below the proposed 60% escalation threshold. Significant input drift and evidence of potential concept drift further reduced confidence in the model’s reliability. Before resuming automated alerts, I recommend validating the data pipeline and independently evaluating a retrained model. Ongoing monitoring should cover data quality, feature distributions, model performance and subgroup disparities, with predefined escalation thresholds and corrective actions.

1. **Validate the data feed.** Reconcile login counts with source events and confirm that each feature was available at the alert date.
2. **Test a revised model.** Compare the current rule with a retrained model on a later cohort. Measure subgroup recall, precision, calibration and advisor workload at candidate thresholds.
3. **Review missed cases each term.** Monitor input changes before outcomes arrive, then review actual non-return rates and missed cases by group. Give advisors a way to override alerts.

The [six-page assessment](docs/model_drift_audit_report.pdf) includes the proposed monitoring thresholds and review responsibilities. This educational audit did not deploy a model or measure the effect of outreach.

## How I ran the audit

| Analysis | Method |
| --- | --- |
| Baseline | Class-weighted logistic regression in a scikit-learn pipeline with scaling, binary indicators and one-hot encoding. |
| Model validation | Stratified Fall 2023 split with 3,150 training and 1,050 holdout records. The unchanged model scored all 3,900 Fall 2025 records at a threshold of 0.30. |
| Input drift | PSI for 14 features, Kolmogorov–Smirnov tests and Wasserstein distances for numeric inputs, and chi-square tests for categorical and binary inputs. |
| Subgroup risk | Observed rates use both full cohorts. Recall uses only the 2023 holdout and the 2025 cohort. Class-weighted scores have not been calibrated as probabilities. |

## Reproduce the analysis

The [notebook](notebooks/model_drift_audit.ipynb) includes saved outputs. To rerun it locally, use Python 3.12 and the [pinned analysis packages](requirements.txt). In Windows PowerShell, start from the directory where you want to clone the repository.

```powershell
git clone https://github.com/YanhuiGao/ml-model-drift-audit.git
cd ml-model-drift-audit
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt jupyterlab
.\.venv\Scripts\python.exe -m jupyterlab
```

If you downloaded the repository as a ZIP, extract it and start at the virtual environment step from the extracted project root. Open `notebooks/model_drift_audit.ipynb` in JupyterLab and run all cells in order. Keep the two CSV files in `data/`.

## Repository guide

| Location | Contents |
| --- | --- |
| [notebooks/](notebooks/model_drift_audit.ipynb) | Executed Python analysis with all 11 figures and subgroup checks |
| [data/](data/README.md) | Cohort CSVs, field definitions, sample sizes and data-use notes |
| [Statistics guide](docs/statistical_guide.md) | Worked examples, all 14 PSI labels, statistical tests and subgroup results |
| [docs/](docs/model_drift_audit_report.pdf) | Model risk assessment, monitoring plan and references |
| [assets/](assets/) | Project banner and three charts used on this page |

**Author** · [Yanhui Gao](https://github.com/YanhuiGao)
