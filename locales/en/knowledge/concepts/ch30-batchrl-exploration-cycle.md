---
id: ch30-batchrl-exploration-cycle
title: Closing the Data Loop between Offline Policies and Online Exploration
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions]
lang: en
---

## Definition

Collect new trajectories through controlled random exploration and noise around the policy, then train offline and update the serving policy.

## Key judgment

Random exploration broadens coverage, while local noise refines the current policy. BatchRL-MTF uses daily updates and recent trajectories: this is a specific separation of training and serving, rather than a universal refresh schedule.

## Engineering checks

- Record exploration-cohort assignments, action sources, behavior-policy versions, and trajectory counts separately.
- Verify consistency among model loading, feature construction, and logging; inspect cohort metric fluctuations and fallback for abnormal actions.

## Book evidence

English preview: `ch30.pdf`, PDF pages 7–10 (Section 30.3.1).

## Extended guidance

Exploration traffic, noise magnitude, and refresh frequency require business-budget limits. Fresh training data alone does not ensure a more stable policy.
