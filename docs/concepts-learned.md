# Concepts Learned

This document records the machine learning and data analysis concepts I'm learning while working on the Loan Credit Risk Prediction project.

The aim is not just to record definitions, but to understand why each concept matters and how it applies to the project.

## 1. Understanding a dataset

Before training a machine learning model, it is important to understand the dataset.

Some of the initial questions I needed to answer were:

- What does each row represent?
- What does each column represent?
- Which column is the target variable?
- Which columns can be used as input features?
- What types of values are present?
- Are there missing or unusual values?

In this project, `loan_status` is the target variable, while the applicant information provides the input features.

## 2. Features and target variables

**Features:** The input variables used by a machine learning model to make predictions.

Examples:
- CIBIL score
- Annual income
- Loan amount
- Loan term
- Education

**Target variable:** The outcome the model is expected to predict.

In this project, the target is `loan_status`.

An important distinction I learned is that the target variable already exists in the training dataset because it provides the correct answers during training.

The model learns relationships between the input features and the target. When given an unseen application without its loan status, it uses those learned relationships to predict the outcome.

## 3. Exploratory Data Analysis (EDA)

EDA is the process of examining and understanding data before building a model.

It helps identify:
- Data distributions.
- Missing values.
- Unusual observations.
- Relationships between variables.
- Differences between groups.
- Potential data quality problems.

I learned that EDA is not simply about creating charts. It is about asking questions and interpreting what the data reveals.

## 4. Mean and median

The mean is the average of a set of values.

The median is the middle value when observations are arranged in order.

The median is particularly useful when a dataset contains extreme values because it is less affected by them than the mean.

During this project, I compared the medians of approved and rejected applicants to understand differences in their numerical features.

## 5. Quartiles and Interquartile Range (IQR)

Quartiles divide an ordered dataset into four parts.

- Q1: 25th percentile.
- Q2: 50th percentile (median).
- Q3: 75th percentile.

The interquartile range measures the spread of the middle 50% of observations.

\[
IQR = Q3 - Q1
\]

A larger IQR means the middle 50% of values are more spread out.

This helped me understand why a wider box in a boxplot indicates greater variation in the central part of a distribution.

## 6. Understanding boxplots

A boxplot provides a visual summary of a numerical distribution.

It displays:
- Median.
- Lower quartile.
- Upper quartile.
- Interquartile range.
- Whiskers.
- Potential outliers.

I used boxplots to compare numerical features between approved and rejected applicants.

Important observations:
- A higher median indicates a higher typical middle value.
- A wider box indicates greater spread in the middle 50%.
- Overlapping boxes indicate that the central distributions share some values.
- Potential outliers are observations that fall beyond the whisker boundaries.

An important lesson is that overlapping boxplots do not automatically mean a feature is useless for prediction.

## 7. Distribution and class imbalance

A classification dataset contains examples belonging to different target classes.

In this project:
- Approved: 2,656 (62.22%).
- Rejected: 1,613 (37.78%).

The classes are not equally represented.

I learned that a model can achieve a seemingly reasonable accuracy score without actually learning meaningful patterns.

For example, predicting approved for every applicant would produce 62.22% accuracy on this dataset.

This is called a majority-class baseline.

A trained model should be evaluated against this baseline.

## 8. Association versus causation

When two variables show a relationship, it does not automatically mean one causes the other.

For example, if approved applicants have higher median CIBIL scores, that indicates an association in this dataset.

It does not prove that changing someone's CIBIL score alone would cause their loan to be approved.

This distinction is important when interpreting EDA findings.

## 9. Categorical and numerical variables

Numerical variables represent measurable quantities.

Examples:
- Annual income.
- Loan amount.
- CIBIL score.

Categorical variables represent groups or labels.

Examples:
- Education.
- Self-employment status.
- Loan status.

Different variable types require different approaches during EDA and preprocessing.

## 10. Frequency tables and proportions

`pd.crosstab()` can be used to examine the frequency of combinations of categorical variables.

For example:

```python
pd.crosstab(
    df["education"],
    df["loan_status"]
)
```

This shows the number of approved and rejected applications within each education category.

However, raw counts can be misleading when the categories have different numbers of applicants.

Comparing percentages within each group provides a fairer comparison.

## 11. Multiple features and prediction

One feature does not necessarily explain an entire prediction.

A model can use several features simultaneously and learn relationships between them.

For example:
- CIBIL score and loan amount.
- Annual income and loan amount.
- Loan term and income.
- Asset values and loan amount.

This is why examining features individually is useful, but not sufficient to understand the entire prediction problem.

## 12. Concepts to explore further

As the project progresses, I intend to understand:

- Missing-value imputation.
- Categorical encoding.
- Feature scaling and standardisation.
- Data leakage.
- Train-test splitting.
- Supervised learning.
- Classification algorithms.
- Confusion matrices.
- Precision and recall.
- F1-score.
- ROC-AUC.
- Model generalisation.

This document will continue to grow as I learn and apply these concepts.