---
id: consistency-modeling
title: Consistency Modeling across Recommendation Stages
chapter: 22
prerequisites: [version-consistency]
lang: en
---

## Definition
Align upstream retrieval or pre-ranking objectives with downstream ordering or final business objectives. Shared targets, labels, or teacher signals reduce objective drift across the cascade.

## Key judgment
Learning downstream preferences or final objectives reduces valuable-candidate loss caused by mismatched stage objectives.

## Engineering checks
Fix teacher/label versions and assess candidate fidelity and additional inference cost.

## Book evidence
Also: `ch05.pdf`, English PDF pages 2–4; `第五章-粗排模块.pdf`, Chinese PDF pages 2–4 (sections 5.2–5.3). [Chapter 5 English PDF](../../../../editions/en/ch05.pdf#page=2). English preview: `ch22.pdf`, PDF pages 1–3; 23–29. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 1–3; 30–37. [English PDF](../../../../editions/en/ch22.pdf#page=1); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=1).

## Extended guidance
Recalibrate when distillation targets drift.
