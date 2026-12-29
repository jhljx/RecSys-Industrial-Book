---
id: ch33-sampling
title: Candidate sampling and gradient variance
chapter: 33
prerequisites: [ch33-exposure]
lang: en
---

## Definition

Approximate the sum over candidate configurations with draws.

## Key judgment

Anchoring the logged item avoids zero ranking terms but rival gradients can still fluctuate.

## Engineering checks

- Enumerate a small catalog and compare direct draws, anchored draws and scaled gradients.

## Book evidence

English preview: `ch33.pdf`, PDF pages 6–8 (Section 33.5.3).

## Extended guidance

Validate replacement and scaling against actual retrieval.
