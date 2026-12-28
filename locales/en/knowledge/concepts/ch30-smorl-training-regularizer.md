---
id: ch30-smorl-training-regularizer
title: Multiobjective Q-Learning as a Sequence-Model Regularizer
chapter: 30
prerequisites: [ch30-rl-assisted-model-training]
lang: en
---

## Definition

Jointly train a shared sequence encoder with next-item cross-entropy and scalarized multiobjective Q-learning, retaining the base recommendation branch for serving.

## Key judgment

SMORL’s RL training branch incorporates accuracy, diversity, and novelty objectives. Online top-k results come from the self-supervised branch, rather than an added RL actor for fusion weights.

## Engineering checks

- Verify the shared encoder and target-network updates in the two training branches; ablate the SDQL weight separately.
- Check that serving exports use only the base branch; compare accuracy, coverage, and long-tail metrics at equal latency.

## Book evidence

English preview: `ch30.pdf`, PDF pages 31–33 (Section 30.5.1).

## Extended guidance

Excluding the auxiliary branch from inference does not make training gains automatically credible. Scalarization weights still determine the final compromise.
