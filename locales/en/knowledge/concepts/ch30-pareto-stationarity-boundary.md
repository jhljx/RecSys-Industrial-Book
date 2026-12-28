---
id: ch30-pareto-stationarity-boundary
title: Distinguishing Pareto Stationarity from Business Optimality
chapter: 30
prerequisites: [ch30-pareto-tradeoff-selection]
lang: en
---

## Definition

Describe first-order Pareto stationarity by whether a normalized nonnegative combination of gradients can approach zero, and distinguish it from nondominated solutions and business selection.

## Key judgment

A zero weighted gradient is a first-order multiobjective balance condition. In nonconvex problems, it neither guarantees global Pareto optimality nor implies that every online objective improves.

## Engineering checks

- Record the parameter domain, objective directions, and normalization used for gradients; check that weights lie on the simplex.
- Plot or list objective metric vectors and nondominance relationships; rule out a smaller combined gradient caused only by changing loss scales.

## Book evidence

English preview: `ch30.pdf`, PDF pages 24 (Section 30.4.1).

## Extended guidance

Gradient coordination may be combined with business constraints, but the chapter’s stationarity condition cannot replace feasibility checks for those constraints.
