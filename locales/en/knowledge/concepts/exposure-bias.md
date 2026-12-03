---
id: exposure-bias
title: Exposure Bias
chapter: 19
prerequisites: [offline-pipeline]
lang: en
---

## Definition
Only items displayed by historical policies provide observed responses, and those exposure decisions are nonuniform.

## Key judgment
Unexposed items lack observed counterfactual feedback. Learning only from historical exposure can perpetuate the old policy.

## Engineering checks
Log policy versions, exposure probabilities, and exploration decisions; distinguish absent exposure from exposure without feedback.

## Book evidence
English preview: `ch19.pdf`, PDF pages 1–3. Original Chinese edition: `第十九章-推荐系统偏差问题.pdf`, PDF pages 2. [English PDF](../../../../editions/en/ch19.pdf#page=1); [Chinese PDF](../../../../ch19%20推荐系统偏差问题/第十九章-推荐系统偏差问题.pdf#page=2).

## Extended guidance
Correction requires identifiable assumptions. Importance weights do not automatically remove every source of bias.
