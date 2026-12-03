---
id: delayed-feedback-multitower
title: Delayed-Feedback Label-Maturity Windows
chapter: 11
prerequisites: [pre-ranking-two-tower]
lang: en
---

## Definition
Multi-tower feedback modeling must account for labels whose observation windows have not ended.

## Core judgment
Treating not-yet-converted examples as negatives too early systematically underestimates slow-feedback objectives.

## Engineering checks
Replay samples by label maturity; inspect feedback delays, observation cutoffs, and training/serving timestamps.

## Book evidence
Original Chinese edition: `第十一章-粗排模型.pdf`, PDF pages 14–19. [Chinese PDF](../../../../ch11%20粗排模型/第十一章-粗排模型.pdf#page=14). English preview: `ch11.pdf`, PDF pages 12–17. [English PDF](../../../../editions/en/ch11.pdf#page=12).

## Extended guidance
Evaluate gains with equal candidate budgets, available features, and measured online resource costs.
