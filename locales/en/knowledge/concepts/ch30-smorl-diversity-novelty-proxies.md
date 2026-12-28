---
id: ch30-smorl-diversity-novelty-proxies
title: Reward Proxies for Diversity and Novelty
chapter: 30
prerequisites: [ch30-rl-assisted-model-training, ch30-reward-value-alignment]
lang: en
---

## Definition

Approximate content differences using semantic distances from frozen item embeddings, and long-tail novelty using training-period popularity thresholds.

## Key judgment

SMORL measures diversity relative to the most recently clicked item and novelty from the popularity of the top-1 predicted item. Neither directly measures whether the user has seen the content or the experience of an entire list.

## Engineering checks

- Freeze reward embeddings and the popularity-statistics window; check missing recent clicks and cold-item handling.
- Measure accuracy, list-level semantic coverage, long-tail exposure, and cohort experience separately so one proxy reward does not dominate.

## Book evidence

English preview: `ch30.pdf`, PDF pages 31–33 (Section 30.5.1).

## Extended guidance

Low popularity does not imply an item is unseen by every user, and large embedding distance does not establish useful content. Actual experience requires additional feedback.
