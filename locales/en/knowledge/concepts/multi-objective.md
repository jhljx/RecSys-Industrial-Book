---
lang: en
id: multi-objective
title: Multi-Objective Modeling
chapter: 6
prerequisites: [ranking]
---

## Definition
Multi-objective modeling predicts or jointly learns several behavioral or utility targets within a recommendation task, such as clicks, watch time, and interactions.

## Core judgment
Models predict the individual targets; fusion determines the final business tradeoffs.

## Engineering checks
Check label definitions, task conflicts, score calibration, fusion monotonicity, and weight rollback.

## Applicability and tradeoffs
When behavior targets require separate interpretation, first define labels, observation windows, and training samples. Multi-task models address representation sharing and task conflicts; ranking formulas combine predictions into a final score. Adjusting formula weights does not itself improve prediction quality.

## Validation
Hold samples and model outputs fixed to compare formula monotonicity, scale sensitivity, and segment outcomes. Then hold the formula fixed to compare independent models and shared experts by task-level effectiveness and online cost. Do not change both variables in the same experiment.

## Common misjudgment
Better offline metrics for every task do not guarantee better fused business outcomes. Check label bias, calibration, extreme formula behavior, and online guardrails.

## Book evidence
Original Chinese edition: `第六章-精排模块.pdf`, PDF page 5. English preview: `ch06.pdf`, PDF pages 4–5. [English PDF](../../../../editions/en/ch06.pdf); [Chinese PDF](../../../../editions/en/ch06.pdf#page=4).

## Extended guidance
Weights affect business decisions and require experimental constraints; they are not merely model parameters.
