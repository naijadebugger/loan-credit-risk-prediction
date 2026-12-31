# Exploratory Data Analysis Notes

This document records the observations made during the exploratory data analysis stage of the Loan Credit Risk Prediction project.

The objective is to understand the dataset, examine relationships between applicant characteristics and loan approval outcomes, and identify patterns worth investigating during modelling.

## 1. Target variable

The target variable is `loan_status`.

It contains two outcomes:

- Approved
- Rejected

### Class distribution

| Loan status | Count | Percentage |
|---|---:|---:|
| Approved | 2,656 | 62.22% |
| Rejected | 1,613 | 37.78% |
| Total | 4,269 | 100% |

**Observation**

Approved applications represent the majority class.

The distribution is moderately imbalanced, which makes it important to evaluate model performance beyond accuracy.

A majority-class baseline would achieve 62.22% accuracy by predicting approved for every application.

## 2. Numerical feature analysis

Boxplots were used to compare numerical features across the two loan-status groups.

### CIBIL score

**Observation**

Approved applicants have a higher median CIBIL score than rejected applicants.

This suggests an association between higher CIBIL scores and approval outcomes in this dataset.

The feature's predictive usefulness will need to be assessed during modelling.

### Annual income

**Observations**

- The median annual incomes of both groups are very close.
- Approved applicants have a wider IQR.
- The distributions overlap.

**Interpretation**

The central income values are similar, although the middle 50% of approved applicants' income values show greater spread.

Annual income alone does not clearly separate the two groups.

### Loan amount

**Observations**

- Approved applicants have a higher median loan amount.
- Approved applicants have a wider IQR.
- The distributions overlap.

**Interpretation**

The typical middle loan amount is higher among approved applicants.

However, the overlapping distributions indicate that loan amount alone does not perfectly distinguish approval outcomes.

### Loan term

**Observations**

- Rejected applicants have a higher median loan term.
- Approved applicants have a wider IQR.
- The central boxes overlap.
- The rejected group's central box appears to fall within the approved group's central box.
- No obvious potential outliers are visible.

**Interpretation**

The typical middle loan term is higher among rejected applicants.

Approved applicants show greater variation in their central loan-term values.

The overlap indicates that both groups share central loan-term values.

The apparent containment of the rejected box applies only to the middle 50% represented by the boxes, not necessarily the entire distributions.

## 3. Summary of numerical observations

| Feature | Higher median | Wider IQR |
|---|---|---|
| CIBIL score | Approved | Further comparison needed |
| Annual income | Very close | Approved |
| Loan amount | Approved | Approved |
| Loan term | Rejected | Approved |

### General observations

The direction of median differences is not consistent across all numerical features.

Approved applicants have higher median values for CIBIL score and loan amount, while rejected applicants have a higher median loan term.

Annual income medians are very close.

This reinforces the importance of examining multiple features instead of assuming that one characteristic determines the loan outcome.

## 4. Important interpretation notes

- A higher median does not mean every applicant in that group has a higher value.
- A wider IQR indicates greater variation in the middle 50% of observations.
- Overlapping boxplots do not automatically mean a feature is useless.
- Potential outliers are not necessarily errors.
- Differences observed in EDA are associations, not proof of causation.
- Numerical features may provide additional information when considered together.

## 5. Categorical feature analysis

Categorical analysis is the next stage of the EDA.

The first feature to investigate is `education`, which contains:

- Graduate
- Not Graduate

The initial frequency table will be generated using:

```python
pd.crosstab(
    df["education"],
    df["loan_status"]
)
```

The counts will show the number of approved and rejected applications within each education category.

The comparison should then be converted into percentages within each education group.

This avoids interpreting raw counts without considering differences in group sizes.

**Status:** Pending.

Other categorical features will be examined afterwards.

## 6. Remaining numerical analysis

Additional numerical features include:

- Residential asset value.
- Commercial asset value.
- Luxury asset value.
- Bank asset value.

These will be considered after the key categorical analysis, depending on time and their relevance to the project.

## 7. Next steps

1. Complete categorical feature analysis.
2. Review the remaining numerical features.
3. Investigate missing values.
4. Identify data quality issues.
5. Prepare the features for modelling.
6. Train and evaluate classification models.

## Final note

EDA is helping me understand the data before modelling.

The observations documented here are preliminary findings, not final conclusions about loan approval decisions.

Further investigation and model evaluation will be needed to determine how useful these features are for prediction.