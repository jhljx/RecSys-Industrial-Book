---
id: rocket-launching-training
title: Rocket Launching Joint Training
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
A larger auxiliary network guides a lightweight network during training; only the lightweight student is deployed.

## Core judgment
Teacher gains matter only when transferred to the deployed student within acceptable latency. Teacher metrics alone are insufficient.

## Engineering checks
Compare teacher, student, and independently trained student using identical metrics; inspect shared parameters and deployed model size.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 25–27. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=25). English preview: `ch11.pdf`, PDF pages 20–22. [English PDF](../../../../editions/en/ch11.pdf#page=20).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
