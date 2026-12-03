---
id: position-debiasing
title: Position Debiasing
chapter: 19
prerequisites: [position-bias]
lang: en
---

## Definition
Position debiasing estimates or controls observation opportunities using display positions and interaction feedback.

## Key judgment
Prevent the model from interpreting earlier placement as intrinsically greater relevance. IPW, clipping, SNIPS, and doubly robust estimation introduce different assumptions and variance trade-offs.

## Engineering checks
Check policy versions, propensity estimation, weight truncation, variance, cohorts, and experience guardrails.

## Book evidence
English preview: `ch19.pdf`, PDF pages 4–6. Original Chinese edition: `第十九章-推荐系统偏差问题.pdf`, PDF pages 1–7. [English PDF](../../../../editions/en/ch19.pdf#page=4); [Chinese PDF](../../../../ch19%20推荐系统偏差问题/第十九章-推荐系统偏差问题.pdf#page=1).

## Extended guidance
Identification depends on assumptions and measured covariates; missing important confounders prevents a claim of unbiased causal effects.
