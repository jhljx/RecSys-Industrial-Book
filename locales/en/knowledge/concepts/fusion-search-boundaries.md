---
id: fusion-search-boundaries
title: Objectives and Guardrails for Parameter Search
chapter: 25
prerequisites: [fusion-bayesian-optimization, fusion-cross-entropy-search]
lang: en
---

## Definition
Search optimizes only parameters of a fixed formula; its evaluation function must encode objectives and mandatory guardrails.

## Key judgment
Search cannot repair incorrect objectives or missing candidate features. An aggregate score can hide task regression.

## Engineering checks
Specify primary objectives, per-task floors, traffic, feedback waiting, and rollback thresholds; reassess optima over time and record control changes.

## Book evidence
English preview: `ch25.pdf`, PDF pages 5. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 5–6. [English PDF](../../../../editions/en/ch25.pdf#page=5); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=5).

## Extended guidance
Business weights and guardrail thresholds require business decisions rather than automatic search.
