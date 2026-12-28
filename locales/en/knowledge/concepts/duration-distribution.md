---
id: duration-distribution
title: Watch-Time Distribution Modeling
chapter: 23
prerequisites: [duration-modeling]
lang: en
---

## Definition
Estimate conditional probabilities of different viewing durations given users and content rather than only one point value, representing uncertainty.

## Key judgment
Time targets are long-tailed, truncated, and content-length-dependent. Full distributions express uncertainty and utilities unavailable from point estimates.

## Engineering checks
Compare bucket, point, and distribution models in calibration, ordering, cohorts, outlier robustness, and inference cost.

## Book evidence
English preview: `ch23.pdf`, PDF pages 26–28. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 35–36, 22–25. [English PDF](../../../../editions/en/ch23.pdf#page=26); [Chinese PDF](../../../../editions/en/ch23.pdf#page=26).

Corresponding sections: 23.4.7.

## Extended guidance
Additional distribution-model serving cost is justified when downstream decisions actually use uncertainty.
