---
lang: en
id: reranking-postprocessing
title: Final Hard-Constraint Postprocessing
chapter: 7
prerequisites: [reranking]
---

## Definition
Final reranking postprocessing applies deterministic rules to positions and display eligibility before the list is finalized.

## Core judgment
Use it for mandatory exposure or compliance constraints. Deferring every soft objective to this stage can damage optimized list scores; account for predictable constraints during search when possible.

## Engineering checks
Specify constraint priorities, insufficient-candidate behavior, position-change reasons, and the before/after list-value gap. Monitor rules that frequently override reranking.

## Book evidence
Original Chinese edition: `第七章-重排模块.pdf`, PDF pages 19–20, section 7.6. English preview: `ch07.pdf`, PDF pages 17–18. [English PDF](../../../../editions/en/ch07.pdf); [Chinese PDF](../../../../editions/en/ch07.pdf#page=17).

## Extended guidance
Associate strategy versions with outputs for auditing. This card does not select diversity algorithms.
