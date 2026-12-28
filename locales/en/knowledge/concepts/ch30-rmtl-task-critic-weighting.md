---
id: ch30-rmtl-task-critic-weighting
title: Dynamic Training Weights Driven by Task Critics
chapter: 30
prerequisites: [ch30-rl-assisted-model-training]
lang: en
---

## Definition

Estimate each prediction task’s value from session-ordered data, and transform that value into a BCE training weight for the task.

## Key judgment

RMTL’s actor outputs task predictions, while critics provide dynamic loss weights during training. A transition to the next logged sample has different semantics from an online fusion action changing the user environment.

## Engineering checks

- Construct next states from sessions and original timestamps, checking label definitions and terminal samples.
- Check the sign, numerical range, and gradient boundaries of the Q-to-weight mapping; ablate task critics and compare calibration and task-specific gains.

## Book evidence

English preview: `ch30.pdf`, PDF pages 10–14 (Section 30.3.2).

## Extended guidance

Verify the weight mapping and update equations against the implementation. Actor–critic usage alone does not establish real long-term user value.
