---
id: ranking-loss-selection
title: Ranking Losses and Probability Calibration
chapter: 12
prerequisites: [ranking, listwise-ranking-loss]
lang: en
---

## Definition
Choosing ranking losses and assessing calibration involves selecting per-example, pairwise, or whole-list training objectives and testing how output scores correspond to observed event frequencies.

## Key judgment
Pointwise prediction directly learns target probabilities, pairwise training optimizes candidate order within a request, and listwise training targets the full list. When interpretable probabilities are needed, ranking metrics alone are insufficient.

## Engineering checks
Keep request grouping and candidate distributions consistent. Compare AUC, within-request ordering, calibration curves, and online utility together; inspect score scales and subgroup biases after combining losses.

## Book evidence
English preview: `ch12.pdf`, PDF pages 41–47. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 55–64. [English PDF](../../../../editions/en/ch12.pdf#page=41); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=55).

## Extended guidance
Validate loss choices with downstream fusion, thresholds, and bidding mechanisms. Improvement in one offline score does not establish that a replacement is suitable.
