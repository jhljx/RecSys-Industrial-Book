---
id: ch31-recomind
title: Multi-step simulator errors
chapter: 31
prerequisites: [ch31-feedback]
lang: en
---

## Definition

Train a critic on interactions rolled out by a feedback simulator.

## Key judgment

The policy can exploit overestimated actions.

## Engineering checks

- Compare exit rates and reward errors by rollout depth against held-out trajectories.

## Book evidence

English preview: `ch31.pdf`, PDF pages 39–44 (Section 31.2.8).

## Extended guidance

Simulated gains are not online gains.
