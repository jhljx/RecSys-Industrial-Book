---
id: ch30-rl-assisted-model-training
title: RL-Assisted Training of Recommendation Models
chapter: 30
prerequisites: [rl-recsys]
lang: en
---

## Definition

Use sequential value or multiobjective Q-learning to modify training weights, regularizers, or shared representations; the resulting prediction model carries gains into serving.

## Key judgment

RMTL uses task critics to adjust BCE training weights. SMORL regularizes a sequence encoder with multiobjective Q-learning. These training improvements require separate selection criteria from methods that directly generate online fusion weights.

## Engineering checks

- Record training branches and serving branches separately, identifying the model actually executed online.
- Ablate dynamic weights or RL regularization with identical labels, sequence splits, model capacity, and serving structure; report prediction quality and per-objective ranking outcomes.

## Book evidence

English preview: `ch30.pdf`, PDF pages 10–14 (Section 30.3.2).

English preview: `ch30.pdf`, PDF pages 31–33 (Section 30.5.1).

## Extended guidance

Transitions ordered by logs do not automatically establish that prediction actions changed actual user behavior. Training gains require independent experiments.
