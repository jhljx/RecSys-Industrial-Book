---
lang: en
id: ranking-formula
title: Multi-Objective Ranking Formulas
chapter: 6
prerequisites: [multi-objective]
---

## Definition
A multi-objective ranking formula transforms and combines predictions for different targets into a candidate ranking signal.

## Core judgment
Multiplication, rank transformations, and weight search map prediction tasks to final scores, changing scale sensitivity, monotonicity, and tradeoffs between objectives.

## Engineering checks
Hold model outputs fixed during formula ablations. Check monotonicity, extreme values, segment sensitivity, objective conflicts, and online guardrails.

## Applicability and tradeoffs
When predictions are usable but business objectives need different tradeoffs, formulas provide controlled combinations and rollback. When predictions are inaccurate, first fix labels and calibration. A formula does not replace representation sharing in multi-task models.

## Validation
Use the same predictions to compare ordering reversals, extreme values, and segment effects before and after formula changes. Verify objectives and guardrails online; record model and formula versions separately.

## Common misjudgment
Offline correlation of fused scores may conceal harm to low-exposure segments, long-tail content, or hard constraints. Track changes by segment and at the list level.

## Book evidence
Original Chinese edition: `第六章-精排模块.pdf`, PDF pages 5–12. English preview: `ch06.pdf`, PDF pages 4–11. [English PDF](../../../../editions/en/ch06.pdf); [Chinese PDF](../../../../editions/en/ch06.pdf#page=4).

## Extended guidance
Formula optimization cannot replace label and prediction-quality work. Separate model benefits from formula benefits in online experiments.
