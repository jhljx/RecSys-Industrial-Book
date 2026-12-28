---
id: ch30-pantheon-iterative-pareto-search
title: Positive-Weight Search and Score Calibration across Model Iterations
chapter: 30
prerequisites: [ch30-pareto-tradeoff-selection]
lang: en
---

## Definition

Maintain base and reference fusion models, use multiobjective evaluation to promote models or adjust relative training weights, and then align score distributions.

## Key judgment

Pantheon’s IPPO is an evaluation-driven rule search, rather than a clipped PPO objective or an actor–critic policy network. A local-optimum result for strictly positive weights does not guarantee that one training run finds a better online Pareto solution.

## Engineering checks

- Fix evaluation windows and baseline snapshots; record objective-wise GAUC differences, weight adjustments, and model promotions each round.
- Check exposure volume, position effects, and cohort outcomes before and after mean–variance calibration, so score-scale changes are not mistaken for model gains.

## Book evidence

English preview: `ch30.pdf`, PDF pages 28–30 (Section 30.4.3).

## Extended guidance

Promotion across all objectives under noisy evaluation requires confidence intervals and repeat evaluation. Scaling every weight by the same factor may still change training through the optimizer and regularization.
