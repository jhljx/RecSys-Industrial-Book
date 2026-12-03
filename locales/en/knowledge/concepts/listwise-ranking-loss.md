---
id: listwise-ranking-loss
title: Listwise Ranking Loss
chapter: 12
prerequisites: [ranking]
lang: en
---

## Definition
A listwise ranking loss trains on the candidate list within one request, comparing the full set of predictions with list-level supervision.

## Key judgment
Listwise objectives jointly optimize candidates within a request using relative distributions constructed from labels and scores. They improve within-request ordering supervision but do not inherently produce absolute click probabilities suitable for multi-task fusion.

## Engineering checks
Fix the request grouping key. Check whether global shuffling breaks lists and whether candidate truncation or labels introduce future information. Specify how lists without positives are treated and how requests are normalized. Compare pointwise, pairwise, and combined objectives on identical samples, models, and budgets, measuring list metrics, probability calibration, loss scales, and online ranking gains.

## Book evidence
English preview: `ch12.pdf`, PDF pages 43–47. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 58–64. [English PDF](../../../../editions/en/ch12.pdf#page=43); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=58). The listwise definition is on English PDF page 43 (Chinese PDF pages 58–59); the combined-loss experiment continues through English PDF page 47 (Chinese PDF pages 59–64).

## Extended guidance
Listwise objectives are not necessarily superior to pointwise objectives; their value depends on the quality of the supervised ordering and its alignment with online objectives.
