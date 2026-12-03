---
lang: en
id: semantic-id
title: Semantic ID
chapter: 9
prerequisites: [generative-recsys]
---

## Definition
A semantic ID is a combination of tokens obtained by discretizing an item representation, identifying the item through a sequence suitable for generative models.

## Core judgment
Discrete token sequences enable direct candidate-ID generation while introducing quantization error and ID-validity requirements.

## Engineering checks
Evaluate collisions, invalid IDs, new-item encoding, incremental updates, codebook versions, and consistency between generation and item mapping.

## Book evidence
English preview: `ch09.pdf`, PDF pages 4–10. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 4–9. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Compare with a two-tower plus ANN baseline under the same budget, rather than comparing model structures alone.
