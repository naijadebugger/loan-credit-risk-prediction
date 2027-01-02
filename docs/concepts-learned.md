# Concepts Learned

This document records the machine learning and data analysis concepts I'm learning while working on the Loan Approval Prediction project.

The aim is not just to record definitions, but to understand why each concept matters and how it applies to the project.

## 1. Understanding a Dataset

Before training a machine learning model, it is important to understand the dataset.

Some of the initial questions I needed to answer were:

- What does each row represent?
- What does each column represent?
- Which column is the target variable?
- Which columns can be used as input features?
- What types of values are present?
- Are there missing or unusual values?

In this project:

- Each row represents a loan application.
- Each column contains information about an applicant or their application.
- `loan_status` is the target variable.
- The remaining applicant information provides potential input features.

Understanding the dataset helps us decide how to analyse and prepare it.

## 2. Features and Target Variables

**Features:** The input variables used by a machine learning model to make predictions.

Examples:

- CIBIL score.
- Annual income.
- Loan amount.
- Loan term.
- Education.
- Self-employment status.
- Asset values.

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

In this project, EDA helped us understand the dataset and identify considerations for preprocessing.

## 4. Mean and Median

The mean is the average of a set of values.

It is calculated by adding all the values and dividing by the number of observations.

The median is the middle value when observations are arranged in order.

The median is particularly useful when a dataset contains extreme values because it is less affected by them than the mean.

During this project, I compared the medians of approved and rejected applicants to understand differences in their numerical features.

## 5. Standard Deviation

Standard deviation describes how spread out values are around the mean.

A larger standard deviation indicates greater variation in the values.

I encountered standard deviation when examining the descriptive statistics of CIBIL scores.

It provides additional information about a feature's spread that cannot be understood from the mean alone.

## 6. Quartiles and Interquartile Range (IQR)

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

## 7. Understanding Boxplots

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

- A higher median indicates a higher middle value.
- A wider box indicates greater spread in the middle 50%.
- Overlapping boxes indicate that the central ranges share values.
- Points beyond the whiskers may be potential outliers.

An important lesson is that overlapping boxplots do not automatically mean a feature is useless for prediction.

A box appearing inside another box only describes the relationship between their central 50% ranges. It does not establish that the entire distribution is contained within the other.

## 8. Histograms and Distributions

A histogram groups numerical values into intervals and shows how frequently values occur within those intervals.

It helps us understand:

- Where values are concentrated.
- How spread out the values are.
- Whether a distribution is skewed.
- Whether there are unusual concentrations or gaps.

A distribution describes how values are spread across a variable.

Understanding distributions helps us avoid relying on a single statistic to describe an entire feature.

## 9. Distribution and Class Imbalance

A classification dataset contains examples belonging to different target classes.

In this project:

- Approved: 2,656 (62.22%).
- Rejected: 1,613 (37.78%).

The classes are not equally represented.

I learned that a model can achieve a seemingly reasonable accuracy score without actually learning meaningful patterns.

For example, predicting Approved for every applicant would produce approximately 62.22% accuracy on this dataset.

This is called a majority-class baseline.

A trained model should be evaluated against this baseline.

## 10. Association Versus Causation

When two variables show a relationship, it does not automatically mean one causes the other.

For example, if approved applicants have higher median CIBIL scores, that indicates an association in this dataset.

It does not prove that changing someone's CIBIL score alone would cause their loan to be approved.

This distinction is important when interpreting EDA findings.

## 11. Categorical and Numerical Variables

Numerical variables represent measurable quantities.

Examples:

- Annual income.
- Loan amount.
- CIBIL score.
- Loan term.

Categorical variables represent groups or labels.

Examples:

- Education.
- Self-employment status.
- Loan status.

Different variable types require different approaches during EDA and preprocessing.

Most standard machine learning algorithms require numerical input, so categorical variables generally need to be encoded before modelling.

## 12. Frequency Tables and Proportions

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

For example, the rejection rates in this dataset were:

| Education | Rejection Rate |
|---|---:|
| Graduate | 37.55% |
| Not Graduate | 38.02% |

For self-employment:

| Self-employment status | Rejection Rate |
|---|---:|
| No | 37.80% |
| Yes | 37.77% |

These comparisons showed very similar rejection rates across the respective categories.

They describe the observed data and do not prove that these characteristics have no predictive value when combined with other features.

## 13. Multiple Features and Prediction

One feature does not necessarily explain an entire prediction.

A model can use several features simultaneously and learn relationships between them.

For example:

- CIBIL score and loan amount.
- Annual income and loan amount.
- Loan term and income.
- Asset values and loan amount.

This is why examining features individually is useful, but not sufficient to understand the entire prediction problem.

## 14. Identifiers and Predictive Features

An identifier is a value used to distinguish one record from another.

In this dataset, `loan_id` identifies a loan application.

It does not represent an applicant characteristic that should ordinarily help predict loan approval.

Using an identifier as a predictive feature can introduce meaningless patterns, so it should be excluded from the model inputs.

## 15. Data Preprocessing

Data preprocessing is the process of preparing data so it can be used effectively by a machine learning algorithm.

Based on our EDA, possible preprocessing tasks include:

- Separating input features from the target.
- Encoding categorical variables.
- Scaling numerical features where appropriate.
- Splitting data into training and testing sets.
- Avoiding data leakage.
- Handling any data quality issues identified during analysis.

The exact preprocessing steps depend on the dataset and the algorithm being used.

### Features (X) and Target (y)

`X` represents the input features.

`y` represents the target the model is learning to predict.

For this project:

- `X` will contain the applicant and loan information selected for modelling.
- `y` will contain `loan_status`.

During training, the model uses examples where the correct outcomes are known to learn patterns. It can then use those patterns to predict outcomes for unseen applications.

## 16. Why Model Evaluation Matters

EDA helps us understand the dataset, but it cannot establish how accurately a model will predict unseen applications.

That requires model training and evaluation.

A model should not be judged by accuracy alone, particularly when the target classes are unevenly distributed.

Some of the evaluation concepts I intend to explore include:

- Confusion matrix.
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

These metrics help us understand different aspects of classification performance.

## 17. Concepts to Explore Further

As the project progresses, I intend to understand:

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