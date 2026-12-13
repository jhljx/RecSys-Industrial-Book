---
lang: en
id: load-pid-control
title: Load and PID Traffic Control in Mixed Ranking
chapter: 8
prerequisites: [mixed-ranking, score-calibration]
---

## Definition
Load measures business traffic or allocation. PID iteratively adjusts a control output from the difference between its target and observed load.

## Core judgment
When request variation makes static proportions unreliable, observe deviations through load statistics and apply window-based PID feedback. It controls traffic targets while leaving list-value ranking and hard insertion/guarantee decisions to their own components.

## Engineering checks
Define traffic targets, observation windows, actuator outputs, and update intervals. Check integral limits, output clipping, oscillation, measurement delays, and overrides by forced insertion. Retain a fixed-policy fallback.

## Book evidence
English preview: `ch08.pdf`, PDF pages 14–20. [English PDF](../../../../editions/en/ch08.pdf).

Original Chinese edition: `第八章-混排模块.pdf`, PDF pages 17–23, section 8.6 including PID in 8.6.2. [Chinese PDF](../../../../editions/en/ch08.pdf#page=14).

## Extended guidance
Tune Kp, Ki, Kd, and windows with traffic replay and limited online experiments. One stable simulation does not replace online guardrails and rollback verification.
