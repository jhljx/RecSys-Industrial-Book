---
id: data-leakage
title: Point-in-Time Feature Leakage
chapter: 15
prerequisites: [feature-engineering]
lang: en
---

## Definition
Feature leakage occurs when a training example includes information unavailable at its prediction time, exceeding the data that could actually have been used then.

## Key judgment
Future information can create offline gains that cannot be reproduced online.

## Engineering checks
Use point-in-time joins and boundary tests for event time, processing time, and backfill jobs.

## Book evidence
English preview: `ch15.pdf`, PDF pages 27–28. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 37–38. [English PDF](../../../../editions/en/ch15.pdf#page=27); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=37).

## Extended guidance
Random data splits cannot replace temporal leakage checks.
