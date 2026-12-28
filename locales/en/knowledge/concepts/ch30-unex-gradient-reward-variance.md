---
id: ch30-unex-gradient-reward-variance
title: Cascade Forward Execution, Gradient Stops, and Quantile Rewards
chapter: 30
prerequisites: [ch30-cascade-policy-cooperation, ch30-reward-value-alignment]
lang: en
---

## Definition

Preserve cascade forward execution while stopping specified downstream policy gradients, and rescale rewards within cohorts of similar users and items.

## Key judgment

UNEX-RL’s SG changes the backward path, while CQR changes reward scales. They control gradient and reward variance respectively; neither should be described as complete causal attribution through the cascade.

## Engineering checks

- Verify identical forward candidates and actions with and without SG; record gradients and their variance for each actor.
- Freeze or version cohort assignments and quantile statistics; check small-cohort counts, reward ranges, and actual returns, ablating SG and CQR separately.

## Book evidence

English preview: `ch30.pdf`, PDF pages 36–38 (Section 30.6.1).

## Extended guidance

Conditional quantile transforms need not preserve cross-cohort preferences over raw cumulative rewards. Approximate uniformity also depends on distributions and estimation quality.
