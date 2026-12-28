---
id: ch30-grade-composite-reward
title: Separating Feedback, Model-Prior, and Format Rewards
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions, ch30-reward-value-alignment]
lang: en
---

## Definition

Combine post-hoc ranking feedback, prediction-model priors, and business preferences over weight structure, while examining each source and trigger separately.

## Key judgment

GRADE uses priors to supplement sparse feedback and a soft format reward to discourage polarization. In this design, GPM relevance uses predicted scores; not every post component is an actual user label.

## Engineering checks

- Check each objective’s NDCG relevance source, treatment of zero IDCG, and prior-model version.
- Check format-reward triggers and gating intervals; ablate the three reward types separately and report raw business metrics and extreme-weight rates.

## Book evidence

English preview: `ch30.pdf`, PDF pages 33–36 (Section 30.5.2).

## Extended guidance

The format term is a soft incentive, not a guarantee of hard business constraints. Continuously validate prior/post-hoc agreement to prevent amplification by a proxy model.
