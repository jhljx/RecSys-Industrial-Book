---
lang: en
id: offline-online-evaluation
title: Offline and Online Evaluation
chapter: 3
prerequisites: [feedback-loop]
---

## Definition

Offline evaluation measures a method on historical or held-out data. Online evaluation observes user and business feedback in actual serving traffic.

## Core judgment

Offline metrics screen candidate methods at low cost; online metrics test real business gains. Their targets and data distributions differ, so neither substitutes for the other.

## Engineering checks

For each offline metric, specify the corresponding online objective, expected direction, failure conditions, and cohort definitions.

## Applicability and tradeoffs

Offline evaluation quickly rejects methods clearly inferior to a baseline. Online experiments test real traffic and serving constraints. Before comparison, state differences in samples, exposure mechanisms, candidate pools, and metric definitions.

## Verification

Record hypotheses, sample and label windows, offline baselines, online primary metrics, and guardrails. Before deployment, check feature/model versions and logging definitions. During experiments, monitor cohorts and failure rates, with explicit stopping and rollback conditions.

## Common misjudgments

If substantial offline gains yield no online improvement, first inspect objective alignment, sample selection, degradation, traffic allocation, and logging. Do not increase traffic based on one average metric alone.

## Book evidence

English preview: `ch03.pdf`, PDF pages 1–5. Original Chinese edition: `第三章-推荐系统评价体系.pdf`, PDF pages 1–5. [Chinese source](../../../../ch03%20推荐系统评价体系/第三章-推荐系统评价体系.pdf#page=1); [English preview](../../../../editions/en/ch03.pdf). Chinese coordinates are not English page numbers.

## Extended guidance

If offline improvements fail to translate online, first investigate objective misalignment, data bias, and serving constraints rather than simply adding model complexity.
