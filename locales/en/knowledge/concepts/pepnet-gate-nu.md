---
id: pepnet-gate-nu
title: PEPNet Prior-Driven Gates
chapter: 24
prerequisites: [personalized-network-parameters, lhuc-hidden-unit-adaptation]
lang: en
---

## Definition
PEPNet converts personalized priors into gates: EPNet modulates shared embeddings by scenario; PPNet modulates task towers using user, item, and author priors, with supporting sparse-parameter management.

## Key judgment
Gate NU draws on Chapter 15 LHUC hidden-unit modulation but addresses recommendation scenarios and tasks. Stop-gradient on the EPNet gate input does not freeze shared embeddings.

## Engineering checks
Ablate EPNet and PPNet separately. Monitor saturation, embedding updates, gradient paths, sparse-ID coverage, and P99 by scenario, user group, and task.

## Book evidence
English preview: `ch24.pdf`, PDF pages 9–10, 10, 10–11, 11. Original Chinese edition: `第二十四章-个性化网络参数.pdf`, PDF pages 10–11, 11, 11–12, 12. [English PDF](../../../../editions/en/ch24.pdf#page=9); [Chinese PDF](../../../../ch24%20个性化网络参数/第二十四章-个性化网络参数.pdf#page=10).

## Extended guidance
LHUC originally addresses speech adaptation and is a distinct model. Priors must be available online with consistent versions.
