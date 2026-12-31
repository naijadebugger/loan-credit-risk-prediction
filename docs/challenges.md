# Challenges and Learning Reflections

This document records the questions, misconceptions and challenges I encountered while developing the Loan Credit Risk Prediction project.

I believe documenting what I struggled with is an important part of learning machine learning. Understanding why something works is more valuable than simply getting code to run.

## 1. Understanding what a model actually predicts

**My initial confusion**

I struggled to understand how a machine learning model could predict `loan_status` when that column already existed in the dataset.

I asked questions such as:

- If approved or rejected already exists in the dataset, what exactly is the model predicting?
- How can it tell whether an application should be approved or rejected?
- Why do we need a model if we already have the answers?

**What I learned**

The existing `loan_status` column provides the correct answers during supervised training.

The model learns patterns from the input features and their corresponding labels.

When a new application arrives without a known loan status, the model uses those learned patterns to predict its likely outcome.

The distinction is between learning from labelled examples and predicting the outcome of an unseen example.

## 2. Understanding the majority-class baseline

**My initial confusion**

I initially struggled to understand how a model could achieve 62.22% accuracy without actually learning anything useful.

I questioned how predicting the majority class related to the actual loan prediction task.

**What I learned**

The dataset contains:

- 2,656 approved applications.
- 1,613 rejected applications.

Approved is the majority class.

A model that always predicts approved would correctly classify all approved examples and incorrectly classify all rejected examples.

Its accuracy would therefore be:

\[
\frac{2656}{4269}\times100 = 62.22\%
\]

This is a baseline, not evidence that the model understands credit risk.

It taught me why accuracy alone is not always sufficient for evaluating classification models.

## 3. Interpreting boxplots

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

## 4. Understanding why we compare distributions

I initially approached boxplots as charts that needed to be interpreted individually.

As the analysis progressed, I began to understand that comparing distributions across loan statuses helps us investigate whether certain applicant characteristics differ between approved and rejected groups.

For example:

- Approved applicants had a higher median loan amount.
- Rejected applicants had a higher median loan term.
- Annual income medians were very close.

These findings helped me understand that patterns can differ across features.

One characteristic cannot explain every loan approval outcome.

## 5. Distinguishing observation from conclusion

One challenge was learning not to make conclusions that went beyond what the chart actually showed.

For example, observing a higher median loan term among rejected applicants does not prove that longer loan terms cause rejection.

It only identifies a difference in the dataset.

This helped me become more careful when interpreting visualisations and explaining findings.

## 6. Understanding the role of multiple features

I initially focused on comparing one feature at a time.

I later understood that a machine learning model can consider multiple features simultaneously.

For example, a loan application might involve a combination of:

- CIBIL score.
- Annual income.
- Loan amount.
- Loan term.
- Asset values.

A feature may not clearly separate approved and rejected applicants on its own but may still contribute useful information when combined with other features.

## 7. Learning through questioning rather than memorisation

One recurring challenge throughout this project has been understanding the reasoning behind each step.

I have had to stop and ask questions whenever a concept was unclear rather than simply copying code and moving forward.

This has sometimes slowed down the process, but it has helped me build a better understanding of the machine learning workflow.

## Lessons so far

The most important lessons from these challenges are:

1. A model learns from labelled examples and predicts outcomes for unseen examples.
2. Accuracy should be compared against an appropriate baseline.
3. Boxplots communicate more than just the median.
4. Overlapping distributions do not automatically make a feature irrelevant.
5. Statistical associations do not establish causation.
6. Individual feature analysis is useful, but machine learning can learn from combinations of features.
7. Understanding the reasoning behind an operation is as important as knowing the code.

## Ongoing challenges

The following areas still require practical work and deeper understanding:

- Handling missing values appropriately.
- Encoding categorical variables.
- Understanding feature scaling.
- Avoiding data leakage.
- Understanding how classification algorithms learn.
- Interpreting confusion matrices and classification metrics.
- Evaluating whether a model generalises to unseen data.

This document will be updated as I encounter and resolve further challenges.