---
id: ch30-grade-dirichlet-exploration
title: Dirichlet Exploration over Simplex Actions
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions, ch30-state-action-contract]
lang: en
---

## Definition

Use policy weights as the mean and total concentration to control dispersion, directly sampling nonnegative fusion actions that sum to one.

## Key judgment

The Dirichlet distribution matches the geometry of weights, and concentration controls exploration. Having the policy output as its mean does not make every sample close to that output or prevent near-single-objective extremes at low concentration.

## Engineering checks

- Check that all concentration parameters are positive, and verify sample sums, means, and per-dimension variances.
- Sweep concentration and measure action entropy, extreme-weight rates, and returns; record sampling-distribution versions and verify consistent density ratios.

## Book evidence

English preview: `ch30.pdf`, PDF pages 33–36 (Section 30.5.2).

## Extended guidance

Simplex sampling does not satisfy additional business-specific weight bounds. After transformations, use the correct policy-density semantics.
