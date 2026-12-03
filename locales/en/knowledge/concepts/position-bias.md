---
id: position-bias
title: Position Bias
chapter: 19
prerequisites: [exposure-bias]
lang: en
---

## Definition
The same item receives different opportunities for examination and clicks at different display positions.

## Key judgment
Observed clicks mix relevance with position-dependent attention. A higher CTR need not imply a better user–item match.

## Engineering checks
Log position and exposure context; avoid treating raw clicks or position CTR as direct relevance labels.

## Book evidence
English preview: `ch19.pdf`, PDF pages 4–6. Original Chinese edition: `第十九章-推荐系统偏差问题.pdf`, PDF pages 2–7. [English PDF](../../../../editions/en/ch19.pdf#page=4); [Chinese PDF](../../../../ch19%20推荐系统偏差问题/第十九章-推荐系统偏差问题.pdf#page=2).

## Extended guidance
Randomized exposure or interventions usually provide stronger identification evidence than observational comparisons alone.
