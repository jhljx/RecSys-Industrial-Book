---
id: ch21-star-domain-state
title: STAR parameter composition and partitioned normalization
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Share embeddings while maintaining normalization state and network parameters by business domain. Compose FC weights by elementwise combination of shared and domain-specific matrices, add their biases, and introduce a domain auxiliary network.

## Core judgment

Domain adaptation selects normalization statistics as well as weights. Synchronizing only the backbone while omitting domain state causes the same request to undergo different transformations in training and serving.

## Engineering checks

Check domain routing, PN running statistics, and weight-composition formulas. Compare calibration, sparse-domain quality, and parameter count by domain. Inference-switch tests must load shared parameters, domain parameters, and statistical state together; check fallback for unknown domains.

## Book evidence

English edition: `ch21.pdf`, PDF pages 45–50 (Section 21.3.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 43–47 (Section 21.3.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Complete version binding, unknown-domain policies, and statistical smoothing for low-sample domains are deployment decisions requiring business-data support.
