---
id: infonce-density-ratio
title: InfoNCE and Density Ratios
chapter: 20
prerequisites: [behavior-feedback-contrast]
lang: en
---

## Definition
InfoNCE casts context/true-successor matching as classification among positive and negative candidates.

## Key judgment
The mutual-information bound assumes marginal negatives; similar events are not automatically valid negatives.

## Engineering checks
Fix negative source and candidate count; check false negatives, temperature, ratios, gradient scales, and main-task gains.

## Book evidence
English preview: `ch20.pdf`, PDF pages 1–4. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 1–5. [English PDF](../../../../editions/en/ch20.pdf#page=1); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=1).

## Extended guidance
The bound requires marginal sampling; high similarity alone does not establish a negative.
