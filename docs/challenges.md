# Challenges and Learning Reflections

This document records the questions, misconceptions and challenges I encountered while developing the Loan Approval Prediction project.

I believe documenting what I struggled with is an important part of learning machine learning. Understanding why something works is more valuable than simply getting code to run.

## 1. Understanding What a Model Actually Predicts

**My initial confusion**

I struggled to understand how a machine learning model could predict `loan_status` when that column already existed in the dataset.

I asked questions such as:

- If Approved or Rejected already exists in the dataset, what exactly is the model predicting?
- How can it tell whether an application should be approved or rejected?
- Why do we need a model if we already have the answers?

**What I learned**

The existing `loan_status` column provides the correct answers during supervised training.

The model learns patterns from the input features and their corresponding labels.

When a new application arrives without a known loan status, the model uses those learned patterns to predict its likely outcome.

The distinction is between learning from labelled examples and predicting the outcome of an unseen example.

## 2. Understanding the Majority-Class Baseline

**My initial confusion**

I initially struggled to understand how a model could achieve 62.22% accuracy without actually learning anything useful.

I questioned how predicting the majority class related to the actual loan prediction task.

**What I learned**

The dataset contains:

- 2,656 approved applications.
- 1,613 rejected applications.

Approved is the majority class.

A model that always predicts Approved would correctly classify all approved examples and incorrectly classify all rejected examples.

Its accuracy would therefore be:

\[
\frac{2656}{4269}\times100 \approx 62.22\%
\]

This is a baseline, not evidence that the model understands credit risk.

It taught me why accuracy alone is not always sufficient for evaluating classification models.

## 3. Interpreting Boxplots

**My initial confusion**

When comparing approved and rejected applicants, I found it difficult to interpret what the box, median, whiskers and overlapping distributions actually meant.

I asked questions about:

- Why one group had a wider box.
- What a higher median meant.
- Whether overlapping boxes meant the feature was not useful.
- Whether one group's box sitting inside another meant its entire distribution was contained within it.
- What potential outliers meant.

**What I learned**

A higher median indicates a higher middle value.

A wider box indicates a greater IQR, meaning more variation among the middle 50% of observations.

Overlapping boxes indicate that the central ranges share values.

A group's box appearing inside another group's box only tells us about their central 50% ranges. It does not establish that the entire distribution is contained within the other.

I also learned that the absence of visible outliers is a valid observation. Not every feature must have outliers.

Most importantly, overlapping distributions do not automatically make a feature useless for machine learning.

## 4. Understanding Why We Compare Distributions

I initially approached boxplots as charts that needed to be interpreted individually.

As the analysis progressed, I began to understand that comparing distributions across loan statuses helps us investigate whether certain applicant characteristics differ between approved and rejected groups.

For example:

- Approved applicants had a higher median loan amount.
- Rejected applicants had a higher median loan term.
- Annual income medians were very close.
- Approved applicants had higher observed mean and median CIBIL scores.

These findings helped me understand that patterns can differ across features.

One characteristic cannot explain every loan approval outcome.

## 5. Distinguishing Observation from Conclusion

One challenge was learning not to make conclusions that went beyond what the chart actually showed.

For example, observing a higher median loan term among rejected applicants does not prove that longer loan terms cause rejection.

It only identifies a difference in the dataset.

This helped me become more careful when interpreting visualisations and explaining findings.

I learned to distinguish between:

- **Observation:** What the data or visualisation shows.
- **Interpretation:** What that observation might suggest.
- **Conclusion:** What we can reasonably state based on the available evidence.

## 6. Understanding the Role of Multiple Features

I initially focused on comparing one feature at a time.

I later understood that a machine learning model can consider multiple features simultaneously.

For example, a loan application might involve a combination of:

- CIBIL score.
- Annual income.
- Loan amount.
- Loan term.
- Asset values.

A feature may not clearly separate approved and rejected applicants on its own but may still contribute useful information when combined with other features.

This helped me understand why individual feature analysis is useful but cannot explain the entire prediction problem.

## 7. Understanding Categorical Comparisons

During categorical analysis, I used frequency tables to compare loan outcomes across education and self-employment categories.

**My initial challenge**

I needed to understand why raw counts were not enough and why we had to calculate percentages within each category.

For example, simply comparing the number of approved graduates with the number of approved non-graduates would not account for the total number of applicants in each group.

**What I learned**

Percentages help us compare the proportion of rejected applications within each category.

For education:

- Graduates had a rejection rate of approximately 37.55%.
- Non-graduates had a rejection rate of approximately 38.02%.

For self-employment:

- Non-self-employed applicants had a rejection rate of approximately 37.80%.
- Self-employed applicants had a rejection rate of approximately 37.77%.

The differences were very small.

This taught me why comparing proportions can provide a clearer picture than comparing raw counts alone.

## 8. Understanding Why EDA Matters to the Overall Project

At one point, I understood individual statistics and charts but struggled to see how they contributed to the project as a whole.

I needed to understand why we were performing EDA before moving to model training.

The connection became clearer when I started asking what decision each analysis could inform.

| EDA finding | Why it matters |
|---|---|
| No missing values were identified during initial inspection | Missing-value imputation is not currently required for the inspected dataset. |
| Approved applications form the majority class | We need to consider class distribution when evaluating models. |
| `loan_id` is an identifier | It should not be used as a predictive feature. |
| Education and self-employment are categorical | They need suitable numerical encoding before modelling. |
| Numerical features have different scales | Scaling may be necessary depending on the algorithm. |
| Potential outliers exist | They should be investigated rather than automatically removed. |
| Some distributions overlap | We should not assume one feature independently separates the two outcomes. |
| Categorical rejection rates are very close | The observed differences between these groups are small. |

This helped me understand that EDA is not simply about creating visualisations. It helps us make informed decisions before modelling.

## 9. Learning Through Questioning Rather Than Memorisation

One recurring challenge throughout this project has been understanding the reasoning behind each step.

I have had to stop and ask questions whenever a concept was unclear rather than simply copying code and moving forward.

This has sometimes slowed down the process, but it has helped me build a better understanding of the machine learning workflow.

Going forward, I want to understand each step in this order:

1. What are we trying to achieve?
2. Why is this step necessary?
3. What are we going to do?
4. How does the code achieve it?
5. What does the result mean?
6. What decision do we make based on it?

## Lessons So Far

The most important lessons from these challenges are:

1. A model learns from labelled examples and predicts outcomes for unseen examples.
2. Accuracy should be compared against an appropriate baseline.
3. Boxplots communicate more than just the median.
4. Overlapping distributions do not automatically make a feature irrelevant.
5. Statistical associations do not establish causation.
6. Individual feature analysis is useful, but machine learning can learn from combinations of features.
7. Percentages can make comparisons between differently sized groups more meaningful.
8. EDA should inform decisions about data preparation.
9. Understanding the reasoning behind an operation is as important as knowing the code.

## Ongoing Challenges

The following areas still require practical work and deeper understanding:

- Encoding categorical variables.
- Understanding feature scaling.
- Avoiding data leakage.
- Understanding how classification algorithms learn.
- Interpreting confusion matrices and classification metrics.
- Evaluating whether a model generalises to unseen data.

These will be addressed during the preprocessing and modelling stages.

## Reflection

This project has taught me that confusion is not necessarily a sign that I cannot understand a concept.

Sometimes I need to step back from the code and understand the purpose of the task first.

I want to continue documenting the questions I encounter because they are part of the learning process.