---
id: ch30-reward-scalarization-contract
title: Reward Scales, Scalarization, and Constraint Selection
chapter: 30
prerequisites: [ch30-reward-value-alignment]
lang: en
---

## Definition

Normalize objectives or transform them into utilities before choosing weighted rewards, state-dependent weights, or primary–auxiliary constraints.

## Key judgment

Reward weights and ranking-fusion weights are distinct variables: the former define the value sought by the policy, while the latter control candidate ranking. Soft penalties do not guarantee return floors.

## Engineering checks

- Inspect units, long tails, occurrence rates, and weighted contributions per component; fix the training window for normalization statistics.
- Run sensitivity analysis on reward coefficients and report changes in raw objectives and constraint-violation rates.

## Book evidence

English preview: `ch30.pdf`, PDF pages 5–6 (Section 30.2.2).

## Extended guidance

Weight search cannot remove objective tradeoffs. Strict floors require separate feasibility checks and online constraint acceptance.
