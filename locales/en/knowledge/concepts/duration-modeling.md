---
id: duration-modeling
title: Watch-Time Prediction
chapter: 23
prerequisites: [multi-objective]
lang: en
---

## Definition
Estimate how long users may view or consume content from user, content, and request context, representing duration as a number, category, or distribution.

## Key judgment
Long tails, truncation, and content-length dependence require care beyond ordinary regression. Threshold classification, Weighted LR, and buckets are alternative label/loss paths; weighted classification is not a subsequent step of thresholding or binning.

## Engineering checks
Specify effective-view definitions, truncation, bin distributions, and content-duration normalization.

## Book evidence
English preview: `ch23.pdf`, PDF pages 1–19. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 2–21; 23. [English PDF](../../../../editions/en/ch23.pdf#page=1); [Chinese PDF](../../../../ch23%20时长预估建模/第二十三章-时长预估建模.pdf#page=2).

## Extended guidance
Lower offline error need not improve total consumption or satisfaction.
