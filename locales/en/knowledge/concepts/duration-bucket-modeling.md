---
id: duration-bucket-modeling
title: Watch-Time Bucket Modeling
chapter: 23
prerequisites: [duration-modeling]
lang: en
---

## Definition
Map continuous time to mutually exclusive bins, predict their probabilities, and optionally restore expected duration or other statistics. This differs from one-threshold binary classification.

## Key judgment
Buckets retain intensity between direct regression and binary targets. Boundaries, smoothing, and tail samples determine calibration and resolution.

## Engineering checks
Compare fixed, quantile, and adaptive bins in occupancy, boundary drift, cohort calibration, and inference cost; handle empty bins and extreme times.

## Book evidence
English preview: `ch23.pdf`, PDF pages 13–17. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 16–21. [English PDF](../../../../editions/en/ch23.pdf#page=13); [Chinese PDF](../../../../editions/en/ch23.pdf#page=13).

Corresponding sections: 23.3.1, 23.3.2, 23.4.4.

## Extended guidance
Bin definitions are a versioned training/serving contract. Update decoding and monitoring together.
