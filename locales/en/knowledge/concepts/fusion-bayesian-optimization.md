---
id: fusion-bayesian-optimization
title: Bayesian Optimization for Fusion
chapter: 25
prerequisites: [fusion-grid-random-search]
lang: en
---

## Definition
Fit a surrogate from historical parameters and rewards, then use an acquisition function to select the next configuration.

## Key judgment
For expensive offline or A/B evaluations, predicted reward and uncertainty balance exploitation and exploration while the formula stays fixed.

## Engineering checks
Record parameters, metric windows, traffic, and confidence intervals; repeat evaluations to estimate noise and verify proposed configurations meet constraints.

## Book evidence
English preview: `ch25.pdf`, PDF pages 4. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 5. [English PDF](../../../../editions/en/ch25.pdf#page=4); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=5).

## Extended guidance
High dimensionality and nonstationarity weaken surrogates. Promising suggestions still need independent online validation.
