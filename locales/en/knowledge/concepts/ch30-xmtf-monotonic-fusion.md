---
id: ch30-xmtf-monotonic-fusion
title: Checking Monotonicity in Learnable Fusion Functions
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions]
lang: en
---

## Definition

At fixed user state, constrain personalized transformations of each task prediction to preserve ordering, then aggregate them into a fusion score.

## Key judgment

xMTF learns nonlinear univariate transformations through MFC and penalizes order violations with a pairwise loss. This is a soft training constraint, not a strict architectural guarantee of global monotonicity.

## Engineering checks

- Fix state and sweep each task’s input, measuring monotonicity-violation rates and behavior in unseen intervals.
- Check pair-sampling ranges, prediction-scale drift, and outer-transformation domains; compare with a simple strictly monotonic formula.

## Book evidence

English preview: `ch30.pdf`, PDF pages 19–23 (Section 30.3.5).

## Extended guidance

An additive univariate structure has expressiveness limits. It does not establish lossless representation of arbitrary multivariate monotonic functions.
