---
id: value-fusion-compensation
title: Compensation and Synergy in Value Fusion
chapter: 25
prerequisites: [ranking-formula]
lang: en
---

## Definition
Directly combine task predictions. A linear sum permits one high objective to compensate for another low one; multiplicative biases and exponents alter this relationship.

## Key judgment
Define allowed business substitutions before choosing a formula. Multiplication does not automatically balance goals; biases and exponents also determine ordering.

## Engineering checks
On fixed candidates and prediction snapshots, inspect two-objective score contours, penalties for low values, calibration drift, and cohort exposure.

## Book evidence
English preview: `ch25.pdf`, PDF pages 2–3. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 2–3. [English PDF](../../../../editions/en/ch25.pdf#page=2); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=2).

## Extended guidance
Offline score shapes do not replace online business validation. Recalibrate scales after model updates.
