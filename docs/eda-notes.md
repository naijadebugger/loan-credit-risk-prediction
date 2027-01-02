# Exploratory Data Analysis Notes

This document records the observations made during the exploratory data analysis stage of the Loan Approval Prediction project.

The objective was to understand the dataset, examine relationships between applicant characteristics and loan approval outcomes, and identify considerations for the next stage of the machine learning workflow.

## 1. Dataset Overview

**Dataset:** Loan Approval Prediction Dataset

**Source:** Kaggle

| Property | Value |
|---|---:|
| Number of records | 4,269 |
| Number of columns | 13 |
| Target variable | `loan_status` |
| Target categories | Approved, Rejected |

The dataset contains numerical and categorical information about loan applicants and their applications.

Examples include income, loan amount, loan term, CIBIL score, education, self-employment status and asset values.

## 2. Initial Dataset Inspection

The initial inspection covered:

- Dataset dimensions and structure.
- Column names and data types.
- Numerical and categorical features.
- Missing values.
- Identification of the target variable.
- Identification of the application identifier.

### Observations

- `loan_status` is the target variable.
- `loan_id` is an identifier, not an applicant characteristic.
- The dataset contains numerical and categorical features.
- No missing values were identified during the initial inspection.

### Implications

The dataset was suitable for continuing the exploratory analysis.

The identifier should be excluded from the predictive input features.

Missing-value imputation was not required based on the initial inspection.

## 3. Target Variable Distribution

The target variable contains two categories:

| Loan Status | Count | Percentage |
|---|---:|---:|
| Approved | 2,656 | 62.22% |
| Rejected | 1,613 | 37.78% |
| **Total** | **4,269** | **100%** |

### Observations

- Approved applications make up approximately 62.22% of the dataset.
- Rejected applications make up approximately 37.78%.
- Approved is the majority class.

### Implications

The classes are not equally represented.

A classifier predicting Approved for every application would achieve approximately 62.22% accuracy.

This provides a majority-class baseline for comparing future models.

Model evaluation should consider how well the model identifies both classes, rather than relying on accuracy alone.

## 4. CIBIL Score Analysis

The CIBIL score was examined using descriptive statistics and visualisations.

### Descriptive Statistics

| Statistic | Value |
|---|---:|
| Mean | 599.94 |
| Median | 600 |
| Standard Deviation | 172.43 |

### Comparison by Loan Status

The comparison showed that approved applications had higher observed mean and median CIBIL scores than rejected applications in this dataset.

### Interpretation

The observed difference suggests an association between CIBIL scores and loan approval outcomes in this dataset.

However, this analysis does not establish causation or prove how useful the feature will be in a trained model.

## 5. Annual Income Analysis

Annual income distributions were compared across approved and rejected applications.

### Observations

- The median annual incomes were very close.
- Approved applicants had a wider IQR.
- The distributions overlapped.

### Interpretation

The central income values were similar across the two groups.

However, the wider IQR among approved applicants indicates greater variation within their middle 50% of income values.

The overlap means annual income alone does not clearly separate all approved and rejected applications.

## 6. Loan Amount Analysis

Loan amount distributions were compared across the two loan-status groups.

### Observations

- Approved applicants had a higher median loan amount.
- Approved applicants had a wider IQR.
- The distributions overlapped.

### Interpretation

The central loan amount was higher among approved applications in this dataset.

However, the overlapping distributions indicate that loan amount alone does not perfectly distinguish the two outcomes.

## 7. Loan Term Analysis

Loan term distributions were compared across approved and rejected applications.

### Observations

- Rejected applicants had a higher median loan term.
- Approved applicants had a wider IQR.
- The central boxes overlapped.
- The rejected group's central box appeared to fall within the approved group's central box.
- No obvious potential outliers were observed.

### Interpretation

The rejected group had a higher central loan-term value, while the approved group showed greater variation within its middle 50%.

The apparent containment of the rejected box applies only to the middle 50% represented by the boxes, not necessarily the entire distributions.

## 8. Categorical Feature Analysis

Categorical features were examined to investigate differences in loan outcomes across applicant groups.

Frequency tables were used to compare the number of approved and rejected applications within each category.

Percentages were also calculated to make comparisons between groups of different sizes more meaningful.

### Education

The education feature contains two categories:

- Graduate.
- Not Graduate.

The comparison produced the following results:

| Education | Approved | Rejected | Total |
|---|---:|---:|---:|
| Graduate | 1,339 | 805 | 2,144 |
| Not Graduate | 1,317 | 808 | 2,125 |
| **Total** | **2,656** | **1,613** | **4,269** |

The rejection rate within each education group was:

| Education | Rejection Rate |
|---|---:|
| Graduate | 37.55% |
| Not Graduate | 38.02% |

**Interpretation**

The rejection rates were very close, with a difference of approximately 0.48 percentage points.

There was no substantial difference in the observed rejection rates between the two education categories.

This does not prove that education has no predictive value when considered alongside other features.

### Self-employment

The self-employment feature was also compared against loan status.

The rejection rates were:

| Self-employment Status | Rejection Rate |
|---|---:|
| No | 37.80% |
| Yes | 37.77% |

**Interpretation**

The rejection rates were almost identical, with a difference of approximately 0.03 percentage points.

This suggests very little difference in the observed rejection rates between self-employed and non-self-employed applicants.

The comparison is descriptive and does not establish whether the feature contributes to predictions when combined with other information.

## 9. Summary of Numerical Observations

| Feature | Higher Median | Wider IQR |
|---|---|---|
| CIBIL score | Approved | Further comparison needed |
| Annual income | Very close | Approved |
| Loan amount | Approved | Approved |
| Loan term | Rejected | Approved |

### General Observations

The direction of median differences is not consistent across all numerical features.

- Approved applicants had higher observed mean and median CIBIL scores.
- Annual income medians were very close.
- Approved applicants had a higher median loan amount.
- Rejected applicants had a higher median loan term.

The approved group also had a wider IQR for annual income, loan amount and loan term.

The IQR comparison for CIBIL score has not been recorded because it has not been confirmed.

## 10. Overall EDA Findings

The analysis established several observations about the dataset:

1. The dataset contains 4,269 applications and 13 columns.
2. `loan_status` is the target variable.
3. Approved applications form the majority class.
4. `loan_id` is an identifier rather than a predictive feature.
5. Numerical features show different distribution patterns across loan outcomes.
6. Some numerical distributions overlap.
7. The direction of median differences varies across numerical features.
8. Education and self-employment rejection rates are very similar across their respective groups.
9. Categorical features need appropriate preparation before modelling.

These findings help guide preprocessing, but they do not establish which features will produce the best predictions.

## 11. Preprocessing Considerations

Based on the EDA, the following decisions and considerations will guide the next stage.

| Finding | Consideration for preprocessing |
|---|---|
| `loan_status` is the target | Separate it from the input features. |
| `loan_id` is an identifier | Exclude it from the predictive features. |
| `education` and `self_employed` are categorical | Encode them into numerical representations. |
| Numerical features have different ranges | Consider scaling depending on the selected algorithm. |
| Approved is the majority class | Use appropriate evaluation metrics and compare against the baseline. |
| Potential outliers were observed | Investigate their relevance before deciding how to handle them. |
| Some feature distributions overlap | Avoid assuming individual features will independently predict the outcome. |
| Categorical rejection rates are similar | Avoid assuming these individual categorical features clearly separate the outcomes. |

## 12. Next Stage: Data Preprocessing

The exploratory analysis is complete.

The next stage is data preprocessing.

The planned tasks are:

1. Separate the input features (`X`) from the target (`y`).
2. Prepare training and testing datasets.
3. Encode categorical features.
4. Apply appropriate numerical preprocessing.
5. Avoid data leakage during preparation.
6. Train classification models.
7. Evaluate and compare model performance.

The majority-class baseline of approximately 62.22% will serve as an initial reference when evaluating the trained models.

## Final Note

EDA helped me understand what the dataset contains, how its values are distributed and what needs to be considered before modelling.

The observations documented here describe patterns in the dataset. They should not be interpreted as proof of causation or as evidence of a model's predictive performance.