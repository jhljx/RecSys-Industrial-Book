---
id: emer-request-ranking
title: EMER Request-Level Multi-Objective Ranking
chapter: 25
prerequisites: [ltr-fusion-supervision]
lang: en
---

## Definition
A Transformer models request candidates as a list, trained from relative satisfaction and independent task-ranking supervision.

## Key judgment
Request comparisons address missing universal satisfaction labels. An advantage evaluator adapts weights; IPUT supplements item metrics with interaction efficiency per unit time.

## Engineering checks
Verify grouping, masks, exposures, and feedback windows; ablate list modeling, satisfaction, auxiliary ranking, and dynamic weights; compare offline and online outcomes.

## Book evidence
English preview: `ch25.pdf`, PDF pages 17–20. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 20–24. [English PDF](../../../../editions/en/ch25.pdf#page=17); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=20).

## Extended guidance
Real feedback is observable only for exposed items. List modeling cost varies with length; IPUT is not exact cumulative Session utility.
