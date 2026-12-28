---
id: ch30-xmtf-lowdim-hybrid
title: Low-Dimensional Policy Search and High-Dimensional Ranking Transfer
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions]
lang: en
---

## Definition

Split a complex fusion network into a high-dimensional inner mapping and a small set of outer controls, alternating supervised learning and reinforcement learning.

## Key judgment

xMTF lets an actor search a few outer parameters per task, then trains the inner layer from pairwise relationships in the complete fusion ranking. Transfer labels come from model rankings, rather than new user feedback.

## Engineering checks

- Freeze inner and outer layers separately for ablations; record action dimension, sampling cost, and ranking-transfer error.
- Keep teacher rankings, inner parameters, and actor/critic snapshots version-consistent; detect monotonicity violations and policy drift after alternating training.

## Book evidence

English preview: `ch30.pdf`, PDF pages 19–23 (Section 30.3.5).

## Extended guidance

Low-dimensional control reduces search cost but does not guarantee optimality. Check derivative signs of the outer quadratic transformation across the actual input domain.
