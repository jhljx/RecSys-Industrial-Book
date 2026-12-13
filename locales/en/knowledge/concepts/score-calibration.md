---
lang: en
id: score-calibration
title: Score Calibration
chapter: 8
prerequisites: [mixed-ranking]
---

## Definition
Score calibration maps raw model or business scores to an interpretable scale suitable for comparison.

## Core judgment
Different models and businesses usually produce incomparable raw scores. Calibration provides consistent interpretation and a basis for mixed ranking.

## Engineering checks
Check PCOC, calibration curves, and temporal drift by business and user segment. Record calibration versions and fallback when calibration fails.

## Book evidence
English preview: `ch08.pdf`, PDF pages 2–6. [English PDF](../../../../editions/en/ch08.pdf).

Original Chinese edition: `第八章-混排模块.pdf`, PDF pages 2–6. [Chinese PDF](../../../../editions/en/ch08.pdf#page=2).

## Extended guidance
Calibration improves comparability; it does not automatically resolve objective weights or ecosystem constraints.
