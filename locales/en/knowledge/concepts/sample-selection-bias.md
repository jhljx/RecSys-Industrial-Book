---
id: sample-selection-bias
title: Sample Selection Bias
chapter: 19
prerequisites: [exposure-bias]
lang: en
---

## Definition
Successive filtering changes the observable candidate set; items removed upstream cannot generate downstream feedback.

## Key judgment
Position correction alone cannot repair missing candidate support. Identify selection before choosing a correction.

## Engineering checks
Record candidate counts and policy versions at each stage, and specify the target distribution. Distinguish not retrieved, not exposed, and exposed without feedback.

## Book evidence
English preview: `ch19.pdf`, PDF pages 2–3. Original Chinese edition: `第十九章-推荐系统偏差问题.pdf`, PDF pages 3–4. [English PDF](../../../../editions/en/ch19.pdf#page=2); [Chinese PDF](../../../../ch19%20推荐系统偏差问题/第十九章-推荐系统偏差问题.pdf#page=3).

## Extended guidance
Reliable logs and sufficient coverage are prerequisites: weighting cannot recover outcomes in regions with zero support.
