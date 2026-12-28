---
id: ch30-pantheon-representation-fusion
title: Reusing High-Dimensional Task Representations with Gradient Isolation
chapter: 30
prerequisites: [ch30-pareto-tradeoff-selection]
lang: en
---

## Definition

Reuse hidden vectors from fine-ranking task towers and independent user/item features to learn a unified fusion score, while isolating gradients into the fine-ranking model.

## Key judgment

Pantheon avoids the information compression of pXTR-only inputs by using high-dimensional representations. Its unified score enters multiple task losses; it is not a separately calibrated probability for every behavior.

## Engineering checks

- Verify the actual gradient paths through StopGradient and independent feature parameters.
- Compare pXTR and hidden-vector inputs under equal budgets; check positive-label density, score distributions, and fine-ranking prediction quality.

## Book evidence

English preview: `ch30.pdf`, PDF pages 28–30 (Section 30.4.3).

## Extended guidance

Gradient isolation does not prevent drift in input-representation versions. Manage fine-ranking and fusion-model versions jointly.
