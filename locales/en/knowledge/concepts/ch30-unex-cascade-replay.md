---
id: ch30-unex-cascade-replay
title: Reconstructing Cascade Information after Upstream Action Changes
chapter: 30
prerequisites: [ch30-cascade-policy-cooperation]
lang: en
---

## Definition

Start from the first-stage observation, rebuild later-stage candidates, observations, and actions in order under current or target policies, and evaluate them with a global critic.

## Key judgment

UNEX-RL’s CIC addresses replay observation dependencies and cascade effects together. Reusing historical downstream observations after regenerating upstream actions mismatches actions and the environment.

## Engineering checks

- Replay the complete pipeline from a first observation and parameter snapshot, comparing with stage-by-stage online execution.
- Verify CIC for both current and target policies; check that candidate-filtering and newly acquired-information dependencies can be recovered.

## Book evidence

English preview: `ch30.pdf`, PDF pages 36–38 (Section 30.6.1).

## Extended guidance

Reconstruction requires recoverable information and consistent parameters. Unrecoverable serving state cannot simply be assumed to be known in the first-stage observation.
