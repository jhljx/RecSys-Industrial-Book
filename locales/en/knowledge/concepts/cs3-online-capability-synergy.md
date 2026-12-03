---
id: cs3-online-capability-synergy
title: CS3 Online Two-Tower Capability Synergy
chapter: 22
prerequisites: [pre-ranking-two-tower, version-consistency]
lang: en
---

## Definition
CS3 uses cyclic adaptive structure to refine single-tower features, cross-tower synchronization to exchange user/item information, and intermediate representations from downstream cascade models.

## Key judgment
Independent towers limit interaction. Gains from online synchronization and downstream representations must justify cache updates, version consistency, and tail latency.

## Engineering checks
Ablate CAS, CTS, and CMS separately. Verify positive/negative update conditions, EMA timing, representation versions, cache invalidation, and service degradation.

## Book evidence
English preview: `ch22.pdf`, PDF pages 17–19. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 23–25. [English PDF](../../../../editions/en/ch22.pdf#page=17); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=23).

## Extended guidance
Chapter code uses local-dictionary [MOCK] caches without distributed parameter serving or concurrent-update protocols.
