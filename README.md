# Loan Approval Prediction

An exploratory machine learning project focused on understanding loan application data and identifying patterns associated with loan approval decisions.

This project is part of my journey into Machine Learning, where I'm learning to work through the complete ML workflow, from data exploration and preprocessing to model development and evaluation.

## Project Overview

Loan approval decisions involve several factors relating to an applicant's financial background, assets and credit history.

The goal of this project is to explore a loan application dataset, understand the relationships between its features and the loan approval outcome, and eventually develop classification models to predict loan approval.

Rather than jumping straight into model training, I'm starting with Exploratory Data Analysis (EDA) to understand the data and the patterns it contains.

## Dataset

**Source:** Kaggle - Loan Approval Prediction Dataset

The dataset contains:

- **4,269** loan application records.
- **13** columns.
- Numerical and categorical features.
- `loan_status` as the target variable.

The features include applicant income, loan amount, loan term, CIBIL score, education, self-employment status and asset values.

## Exploratory Data Analysis (EDA)

The analysis focuses on understanding the dataset, examining feature distributions and investigating patterns associated with loan approval.

### 1. Dataset Inspection

- Examined the dataset structure and dimensions.
- Inspected column names and data types.
- Identified numerical and categorical features.
- Checked for missing values.
- Identified `loan_status` as the target variable.

### 2. Target Variable Distribution

The dataset contains two loan application outcomes:

| Loan Status | Applications | Percentage |
|---|---:|---:|
| Approved | 2,656 | 62.22% |
| Rejected | 1,613 | 37.78% |
| **Total** | **4,269** | **100%** |

Approved applications represent the majority class.

This introduced an important consideration for model evaluation: a classifier predicting the majority class for every application would achieve 62.22% accuracy without learning meaningful patterns.

This provides a baseline against which future model performance can be compared.

### 3. Numerical Feature Analysis

Used descriptive statistics and visualisations to investigate numerical features.

The analysis included:

- Mean and median.
- Standard deviation.
- Minimum and maximum values.
- Feature distributions using histograms.
- Boxplots for comparing approved and rejected applications.
- Interquartile range (IQR) and potential outliers.

### 4. CIBIL Score Analysis

Explored the distribution of CIBIL scores and examined their relationship with loan approval status.

Key descriptive statistics:

| Statistic | Value |
|---|---:|
| Mean | 599.94 |
| Median | 600 |
| Standard Deviation | 172.43 |

A boxplot comparison showed that approved applications had higher observed mean and median CIBIL scores than rejected applications in this dataset.

This provided an opportunity to explore the Interquartile Range (IQR), boxplots and potential outliers.

### 5. Annual Income Analysis

Compared annual income distributions across approved and rejected applications.

Key observations:

- The median annual incomes were very close.
- Approved applicants had a wider IQR.
- The distributions overlapped.

This suggests that the central income values are similar, although approved applicants showed greater variation in the middle 50% of their income values.

### 6. Loan Amount Analysis

Examined how loan amounts differed between approved and rejected applications.

Key observations:

- Approved applicants had a higher median loan amount.
- Approved applicants had a wider IQR.
- The distributions overlapped.

This indicates a difference in the central loan amount values, but loan amount alone does not perfectly distinguish the two outcomes.

### 7. Loan Term Analysis

Compared loan term distributions across the two loan status groups.

Key observations:

- Rejected applicants had a higher median loan term.
- Approved applicants had a wider IQR.
- The central distributions overlapped.
- No obvious potential outliers were observed.

These findings demonstrate that the direction of median differences varies across numerical features.

The observations are descriptive and do not establish that any individual feature causes a particular loan approval outcome.

## Tools and Technologies

- **Python** - Programming language.
- **Jupyter Notebook** - Interactive development and analysis.
- **Pandas** - Data manipulation and analysis.
- **NumPy** - Numerical computing.
- **Matplotlib** - Data visualisation.
- **Seaborn** - Statistical visualisation.
- **Scikit-learn** - Planned for preprocessing and machine learning.

## Project Structure

```text
loan-credit-risk-prediction/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── exploratory-data-analysis.ipynb
│
├── docs/
│   ├── concepts-learned.md
│   ├── challenges.md
│   └── eda-notes.md
│
├── README.md
└── requirements.txt
```
## Current Progress

- [x] Dataset selection and loading
- [x] Initial dataset inspection
- [x] Missing value inspection
- [x] Target variable identification
- [x] Class distribution analysis
- [x] Numerical feature exploration
- [x] CIBIL score distribution analysis
- [x] CIBIL score comparison by loan status
- [x] Annual income comparison by loan status
- [x] Loan amount comparison by loan status
- [x] Loan term comparison by loan status
- [ ] Categorical feature analysis
- [ ] Feature relationships and correlation analysis
- [ ] Data preprocessing
- [ ] Model development
- [ ] Model evaluation and comparison

## Learning Objectives

Through this project, I'm working towards understanding:

- How to explore and interpret real-world datasets.
- How descriptive statistics help explain data.
- How to identify patterns using visualisations.
- How to interpret boxplots, medians and IQR.
- How to investigate relationships between features and target variables.
- How class distribution affects model evaluation.
- How to prepare data for supervised machine learning.
- How to train and evaluate classification models.

## Future Improvements

After completing the exploratory analysis, the next stages will involve data preprocessing, feature preparation, model development and evaluation.

The longer-term goal is to extend this project into a full-stack application, with a frontend interface and backend API for interacting with the trained prediction model.

## Project Status

**Currently in development - Exploratory Data Analysis stage.**

This is an ongoing learning project. Findings and implementation will be documented as development progresses.

---

**Author:** Chibuikem Victor Ugwu

**GitHub:** [@naijadebugger](https://github.com/naijadebugger)

**Portfolio:** [NaijaDebugger](https://naijadebugger.vercel.app)