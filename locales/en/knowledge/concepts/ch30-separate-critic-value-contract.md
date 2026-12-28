---
id: ch30-separate-critic-value-contract
title: Conditions for Objective-Specific Critics and Weighted Values
chapter: 30
prerequisites: [ch30-primary-auxiliary-constraints, ch30-reward-value-alignment]
lang: en
---

## Definition

Estimate values separately for objectives with different scales and densities, then combine them under explicit policy and discount semantics.

## Key judgment

True values are linearly additive under the same policy, discounting and termination, with fixed linear reward weights. Approximate multiple critics and a single critic can nevertheless have different errors.

## Engineering checks

- Check that the policy, discount, termination, and reward weights satisfy the additivity conditions.
- Report calibration, TD variance, and sparse-objective sample counts per critic; compare with a single critic under equal budgets.

## Book evidence

English preview: `ch30.pdf`, PDF pages 16–19 (Section 30.3.4).

## Extended guidance

Multiple critics do not create more sparse-feedback samples. State-dependent reward weights cannot directly use a fixed-weight value decomposition.
