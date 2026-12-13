---
id: ch21-resflow-directed-residual
title: ResFlow directed residuals and logit monotonicity constraints
chapter: 21
prerequisites: [ch21-aitm-stage-transfer]
---

## Definition

Create directed additive connections between corresponding layers of task networks, using preceding-task representations as a learning basis for subsequent tasks. A nonpositive constraint can be applied to the final residual logit.

## Core judgment

Corresponding layers and dimensions are prerequisites for addition, and task relationships must support the direction. A nonpositive final residual can constrain end-to-end probabilities along a chain; intermediate representations need not all be nonpositive.

## Engineering checks

Check connection locations, shapes, and direction; compare top-layer-only connections with connections at every layer. Measure violations for chains requiring monotonicity and check the final residual constraint. Retain an unconstrained comparison for interaction objectives without a strict order, and record additional inference cost.

## Book evidence

English edition: `ch21.pdf`, PDF pages 36–39 (Section 21.2.3); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 35–37 (Section 21.2.3). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Lightweight connections do not automatically establish causality. Do not impose probability monotonicity on nonchain tasks solely because their sparsity differs.
