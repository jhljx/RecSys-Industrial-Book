---
id: user-group-bias
title: User Group Bias
chapter: 19
prerequisites: [exposure-bias]
lang: en
---

## Definition
Differences in behavioral opportunities and sample volume across groups can make training and evaluation favor high-frequency users.

## Key judgment
Overall gains can conceal deterioration for new or low-activity users. This source of bias differs from position-dependent attention.

## Engineering checks
Slice by activity, new versus established status, and history length. Inspect sample shares, sample counts, uncertainty, and cold-start signals.

## Book evidence
English preview: `ch19.pdf`, PDF pages 3–4. Original Chinese edition: `第十九章-推荐系统偏差问题.pdf`, PDF pages 5. [English PDF](../../../../editions/en/ch19.pdf#page=3); [Chinese PDF](../../../../ch19%20推荐系统偏差问题/第十九章-推荐系统偏差问题.pdf#page=5).

## Extended guidance
Cohort guardrails should consider both traffic share and absolute user experience.
