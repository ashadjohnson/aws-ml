# How readiness is calculated

`aws-ml-course progress --explain` prints this model with your numbers.

For each domain *d*:

- **accuracy_d**: the share of your answers in *d* that were correct, weighted by recency. The newest answer has
  weight 1, the one before 0.95, then 0.95², and so on. Only the latest 60 answers count, so old mistakes fade as you
  improve.
- **confidence_d** = min(1, answered_d / 20). Accuracy is only fully trusted after 20 answers in a domain.
- **coverage_d**: the share of the domain's lessons completed and labs validated.

readiness_d = 100 × (0.75 × accuracy_d × confidence_d + 0.25 × coverage_d)

**Overall readiness** is the average of the domain scores weighted by the exam's domain weights (28/24/24/24 for
MLA-C02).

| Status | Rule |
|---|---|
| Not assessed | fewer than 10 answers in total |
| Not ready | overall below 55 |
| Developing | 55 to 69 |
| Approaching readiness | 70 to 79 |
| Exam ready | 80 or more, and every domain at 70 or more |

## Scaled exam score

Practice exams also show an approximate scaled score: 100 + 900 × fraction correct, so about 69% correct is about
720, the passing score. AWS uses an equated, compensatory scaled score and does not publish its conversion, so treat
this as a signal, not a prediction.

## Weak areas

`aws-ml-course weak-areas` lists topics and task statements with at least two answers whose recency-weighted
accuracy is below 70%, ranked by (1 − accuracy) × ln(1 + answers), so a weakness you have seen many times ranks above
one bad answer. Each comes with the
lessons to revisit.

## Why it is built this way

Assessment performance dominates because the exam tests applied judgement. Coverage keeps the score honest when you
have only answered a few questions. The confidence term stops five lucky answers from reading as mastery.
