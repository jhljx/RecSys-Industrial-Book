---
lang: en
id: diger-differentiable-id
title: DIGER Differentiable Semantic IDs
chapter: 9
prerequisites: [one-stage-generative-alignment]
---

## Definition
DIGER uses differentiable discretization to jointly optimize semantic-ID learning and downstream generative recommendation.

## Core judgment
Single-stage training can reduce mismatch between a frozen tokenizer and the recommendation objective, but approximate discrete sampling may increase training variance and codebook instability.

## Engineering checks
Compare generation quality, codebook entropy, gradient stability, and inference cost with a frozen RQ-VAE two-stage baseline.

## Book evidence
English preview: `ch09.pdf`, PDF pages 14–17. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 14–16. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Differentiable training does not replace online checks for invalid IDs and index versions.
