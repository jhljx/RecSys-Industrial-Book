---
id: feature-pruning
title: Group Pruning of Redundant Features
chapter: 15
prerequisites: [feature-engineering]
lang: en
---

## Definition
Group pruning organizes features with similar information and measures what useful information is lost when a whole group is removed, then reduces the feature set.

## Key judgment
Highly correlated features need not all remain, but low individual importance alone does not justify deletion. Measure marginal value over the current feature set and assess redundancy in groups before trading quality against cost.

## Engineering checks
Group by source, business meaning, or correlation. Compare offline quality, online cohorts, and computation, storage, and transfer costs before and after removal. Progress from small traffic to broader validation, checking long-tail items and sparse users.

## Book evidence
English preview: `ch15.pdf`, PDF pages 25–26. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 34–35. [English PDF](../../../../editions/en/ch15.pdf#page=25); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=34).

## Extended guidance
If features have shared consumers, inventory other models and rollback dependencies before retirement.
