---
lang: en
id: pre-ranking-objective-fusion
title: Value-Based and Rank-Based Objective Fusion
chapter: 5
prerequisites: [pre-ranking]
---

## Definition

These approaches combine predictions for multiple objectives, or their individual orderings, into a pre-ranking decision signal.

## Core judgment

Value fusion retains benefit scales but depends on score magnitudes. Rank fusion reduces scale differences but loses score gaps. Choose formulas for candidate retention, not merely easy weight tuning.

## Engineering checks

Compare value, rank, and hybrid fusion on identical candidates. Check retention, extreme values, monotonicity, objective conflicts, and list changes under parameter drift.

## Book evidence

English preview: `ch05.pdf`, PDF pages 3–10. Original Chinese edition: `第五章-粗排模块.pdf`, PDF pages 4–10. [English PDF](../../../../editions/en/ch05.pdf).

## Extended guidance

Constrain weight search with business guardrails and verify traffic splits to avoid fitting only offline samples.
