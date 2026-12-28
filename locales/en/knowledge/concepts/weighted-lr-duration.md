---
id: weighted-lr-duration
title: Weighted LR Watch-Time Recovery
chapter: 23
prerequisites: [duration-modeling]
lang: en
---

## Definition
Weight binary-classification samples by viewing time and recover duration targets from the weighted-class probability and its Odds.

## Key judgment
Weighted LR is a separate alternative to threshold classification and discrete buckets. Its output probability encodes time through weighting and must not be interpreted as ordinary CTR or viewing probability.

## Engineering checks
Compare cohort errors, ordering, and calibration with direct regression. Check zero-view samples, clipping/log weights, decoded units, and agreement between training transforms and inference.

## Book evidence
English preview: `ch23.pdf`, PDF pages 9–13. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 12–16. [English PDF](../../../../editions/en/ch23.pdf#page=9); [Chinese PDF](../../../../editions/en/ch23.pdf#page=9).

Corresponding sections: 23.2.1, 23.2.2.

## Extended guidance
Version weight functions and decoding together. After clipping or transforming raw time, do not assume Odds is an unbiased raw-time estimate without validation.
