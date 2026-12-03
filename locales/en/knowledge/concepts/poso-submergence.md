---
id: poso-submergence
title: POSO Cold-Start Personalization
chapter: 24
prerequisites: [cold-start, personalized-network-parameters]
lang: en
---

## Definition
POSO uses cold-start codes to control personalized submodules or activation gates within a shared recommender, countering submergence of minority-group input features. Its designs cover MLP activations, MHA Key/Value, and MMoE experts.

## Key judgment
Cold start reflects both missing history and mainstream-dominated training. Bucketed accumulated views and item age/exposure codes influence intermediate computation without replicating the entire model.

## Engineering checks
By user view-count and item age/exposure buckets, inspect sample sizes, gates, and calibration. Ablate MLP, MHA Key/Value, and MMoE group gates separately; report P99 and parameter increments.

## Book evidence
English preview: `ch24.pdf`, PDF pages 1–3, 3–5, 5–6. Original Chinese edition: `第二十四章-个性化网络参数.pdf`, PDF pages 1–3, 3–6, 6. [English PDF](../../../../editions/en/ch24.pdf#page=1); [Chinese PDF](../../../../ch24%20个性化网络参数/第二十四章-个性化网络参数.pdf#page=1).

## Extended guidance
Gate conditions must be available at serving time. Future accumulated feedback must not enter training features. Returning-user codes require fresh validation.
