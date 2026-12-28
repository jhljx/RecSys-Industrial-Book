---
id: ch30-sparse-credit-assignment
title: Attribution Limits for Sparse Delayed Feedback
chapter: 30
prerequisites: [ch30-reward-value-alignment]
lang: en
---

## Definition

Propagate delayed signals through temporal values or advantages, while distinguishing sparse feedback, unobserved feedback, and actual negative feedback.

## Key judgment

Cumulative returns propagate future information but cannot uniquely identify each action’s causal contribution. Auxiliary rewards increase density and may also change the optimization direction.

## Engineering checks

- Measure maturity rates, positive-feedback frequencies, and delay distributions per objective; never treat labels that have not arrived as zero rewards.
- Ablate auxiliary rewards and advantage baselines; check cohort variance and real long-term metrics.

## Book evidence

English preview: `ch30.pdf`, PDF pages 6 (Section 30.2.3).

## Extended guidance

Counterfactual attribution requires additional identification conditions. The chapter does not guarantee removal of all external influences.
