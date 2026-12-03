---
lang: en
id: rq-vae-quantization
title: RQ-VAE Residual Quantization
chapter: 9
prerequisites: [semantic-id]
---

## Definition
RQ-VAE learns composable discrete semantic IDs through an encoder, successive residual codebooks, and a decoder.

## Core judgment
Successive residuals reduce quantization error, but nearest-code selection is nondifferentiable and needs approximate gradients. Better reconstruction does not automatically improve downstream recommendation.

## Engineering checks
Inspect codebook utilization, collisions, reconstruction error, and recommendation quality by level. Monitor STE stability and consistent encoding of new items.

## Book evidence
English preview: `ch09.pdf`, PDF pages 4–7. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 4–7. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Fix input representations, codebook capacity, and the downstream model when comparing with RQ-KMeans.
