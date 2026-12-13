---
id: ch21-ads-sequence-transform
title: ADS PSRG scenario-conditioned sequence transformation
chapter: 21
prerequisites: [target-attention-ranking]
---

## Definition

PSRG generates private scales and biases from the sample's scenario features, combines them with a shared matrix, and transforms the entire behavior sequence so that base item embeddings adapt to the current request.

## Core judgment

Reusing one transformation across behavior positions within a request does not imply that an item has a unique scenario vector computable offline. The transformation also changes when implicit scenario statistics change.

## Engineering checks

Check matrix reshaping, bias broadcasting, and elementwise modulation of the shared matrix. Change scenario conditions for the same item and confirm that its representation changes. Compare a shared-only transformation with full PSRG, and check conditioning-feature freshness and sequence-length cost.

## Book evidence

English edition: `ch21.pdf`, PDF pages 75–76 (Section 21.3.8.1); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 69–70 (Section 21.3.8; focus: Section 21.3.8.1). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Design caches around actual conditioning dependencies. Sample-level parameters cannot indiscriminately be cached as static item-ID vectors.
