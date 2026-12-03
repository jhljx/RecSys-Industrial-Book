---
id: privileged-feature-distillation
title: PFD Privileged Feature Distillation
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
A teacher transfers information from richer training-time features to a student using only online-available inputs.

## Core judgment
Training-only teacher signals are intentional, but they must not enter the student serving path.

## Engineering checks
Check teacher and student feature allowlists and assess the student when privileged features are absent.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 27–28. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=27). English preview: `ch11.pdf`, PDF pages 22–23. [English PDF](../../../../editions/en/ch11.pdf#page=22).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
