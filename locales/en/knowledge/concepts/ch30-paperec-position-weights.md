---
id: ch30-paperec-position-weights
title: Personalized Position-Level Weights and Gradient Rewards
chapter: 30
prerequisites: [ch30-pareto-tradeoff-selection]
lang: en
---

## Definition

Generate objective weights from the user, current list position, and already generated list; evaluate weight coordination through the negative norm of the combined objective gradients.

## Key judgment

PAPERec alternates updates to the weight policy and single-objective models. Weights affect both training losses and online score fusion. The reward emphasizes gradient balance rather than directly measuring post-hoc user benefit.

## Engineering checks

- Check position-by-position state updates, weight normalization, and single-objective model snapshots.
- At equal candidate sizes, compare fixed weights, removal of list state, and removal of gradient rewards; report gradient balance, CTR, watch time, and inference cost separately.

## Book evidence

English preview: `ch30.pdf`, PDF pages 24–27 (Section 30.4.2).

## Extended guidance

Pareto-related proxy rewards still require real business validation. Position discounting and session or cross-session discounting have different meanings.
