---
id: ch30-grade-group-relative-update
title: Within-Request Group-Relative Advantages and Constrained Policy Updates
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions]
lang: en
---

## Definition

Sample multiple fusion actions for the same request, derive advantages from relative group rewards, and update with clipped density ratios and a reference-policy constraint.

## Key judgment

GRADE starts with multiobjective LambdaLoss pretraining and then uses GRPO fine-tuning. Group comparison removes the need for an additional critic, but does not establish accurate estimation of session or cross-session returns.

## Engineering checks

- Check the roles and synchronization of new, old, and frozen reference policies, together with action probability-density calculations.
- Handle near-zero group reward standard deviation, missing valid feedback, and overflowing probability ratios; report clipping rates, KL, and gains over the supervised baseline.

## Book evidence

English preview: `ch30.pdf`, PDF pages 33–36 (Section 30.5.2).

## Extended guidance

Group-relative comparison reduces dependence on a value model while discarding absolute reward-scale information. Evaluate it with real metrics and non-RL baselines.
