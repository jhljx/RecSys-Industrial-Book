---
id: rl-recsys
title: Reinforcement Learning for Recommendation
chapter: 28
prerequisites: [exploration]
lang: en
---

## Definition
RL recommendation treats successive requests as mutually influencing decisions, selects actions from user state, and learns cumulative returns from later feedback.

## Key judgment
RL targets sequential decisions and long-term returns, subject to representation limits, delayed feedback, and difficult offline evaluation.

## Engineering checks
Define state, action, reward, termination, behavior policy, and safe degradation.

## Book evidence
English preview: `ch28.pdf`, PDF pages 1–2, 9–11. Original Chinese edition: `第二十八章-强化学习推荐场景.pdf`, PDF pages 16. [English PDF](../../../../editions/en/ch28.pdf#page=1); [Chinese PDF](../../../../ch28%20强化学习推荐场景/第二十八章-强化学习推荐场景.pdf#page=16).

## Extended guidance
Begin production evaluation with bounded actions and controlled traffic.
