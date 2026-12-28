---
id: ch30-critic-ranking-reliability
title: Diagnosing Critic Value Rankings and Misleading Policy Updates
chapter: 30
prerequisites: [ch30-stable-fusion-operations]
lang: en
---

## Definition

Beyond numerical error, check whether the critic ranks fusion actions in a way that reflects actual long-term returns.

## Key judgment

A converged critic loss can coexist with systematic errors in action ranking, causing the actor to follow incorrect value signals. Reducing training variance does not eliminate value bias.

## Engineering checks

- Within supported actions, compare predicted value rankings with observable returns; report ranking agreement and uncertainty by cohort.
- Review the final-sample rate, reward distribution, and policy drift together; suspend promotion on unreliable value signals and retain the baseline.

## Book evidence

English preview: `ch30.pdf`, PDF pages 39–40 (Section 30.7).

## Extended guidance

Industrial environments lack exact simulators, and logs do not contain complete feedback for unchosen actions. Reliability claims require explicit support conditions and controlled experiments.
