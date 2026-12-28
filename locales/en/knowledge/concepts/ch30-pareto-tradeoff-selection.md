---
id: ch30-pareto-tradeoff-selection
title: Selecting Pareto Tradeoffs among Conflicting Objectives
chapter: 30
prerequisites: [rl-recsys]
lang: en
---

## Definition

Select compromises among nondominated multiobjective solutions according to user preferences and business needs, distinguishing gradient stationarity, local optimality, and measured outcomes.

## Key judgment

PAPERec combines personalized weights with gradient coordination. Pantheon iteratively searches training weights by comparing base and reference models on multiple objectives. They share a selection problem, but use a user/position-level policy and model-iteration rule search respectively.

## Engineering checks

- Fix objective directions and evaluation data; report objective vectors, nondominance relationships, and selection rules.
- Record gradient norms, training losses, offline GAUC, and online returns separately; no single measurement replaces the others.

## Book evidence

English preview: `ch30.pdf`, PDF pages 23–30 (Section 30.4).

## Extended guidance

Pareto efficiency does not identify the business’s preferred solution. In nonconvex models, stationarity is especially distinct from global Pareto optimality.
