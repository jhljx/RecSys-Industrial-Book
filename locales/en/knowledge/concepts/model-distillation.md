---
id: model-distillation
title: Pre-Ranking Model Distillation
chapter: 11
prerequisites: [pre-ranking]
lang: en
---

## Definition
Train a lightweight pre-ranking student using a high-capacity teacher's outputs or representations.

## Core judgment
Teacher supervision helps an inexpensive student approach downstream ranking quality within the serving budget.

## Engineering checks
Fix candidates and budgets; compare distillation objectives, retention, subgroup quality, P99, throughput, and teacher-version dependencies.

## Applicability and trade-offs
Distillation is useful when downstream quality is strong but online compute is limited. Compare the student's retention of valuable ranking candidates at equal cost. A biased or misaligned teacher can transmit errors; matching scores alone is insufficient.

## Validation
Align samples and candidate populations. Compare an undistilled student, different transfer objectives, and the teacher upper bound. Record retention, subgroup quality, P99, and throughput, and verify teacher, student, and feature versions.

## Common misinterpretations
A higher student AUC without improved retention, or a larger serving budget without extra gains, does not establish useful distillation. Check truncation and downstream ranking contributions.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 22–28. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=22). English preview: `ch11.pdf`, PDF pages 18–24. [English PDF](../../../../editions/en/ch11.pdf#page=18). English pagination is independent.

## Extended guidance
Offline AUC alone is insufficient. Retention of valuable ranking candidates at equal cost is a central engineering check.
