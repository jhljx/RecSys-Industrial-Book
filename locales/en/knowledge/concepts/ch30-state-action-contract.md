---
id: ch30-state-action-contract
title: Fusion-State Availability and Action Boundaries
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions]
lang: en
---

## Definition

States specify observable information at decision time; actions specify the weights, formula parameters, or control variables that may be changed.

## Key judgment

Weight vectors, nonlinear function parameters, task predictions, and training-loss weights have different interfaces. More action dimensions raise exploration and serving costs; start with the smallest effective control space.

## Engineering checks

- Verify serving-time availability, timestamps, missing-feature fallback, and training/serving version consistency for every feature.
- Check nonnegativity, normalization, upper bounds, and numerical formula domains; use boundary actions to verify ranking and error handling.

## Book evidence

English preview: `ch30.pdf`, PDF pages 3–4 (Section 30.1.2).

## Extended guidance

Action normalization establishes geometric feasibility only. Business safety and comparable prediction scales require separate checks.
