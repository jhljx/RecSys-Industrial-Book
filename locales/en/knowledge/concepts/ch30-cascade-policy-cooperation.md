---
id: ch30-cascade-policy-cooperation
title: Policy Cooperation in a One-Way Candidate Cascade
chapter: 30
prerequisites: [rl-recsys]
lang: en
---

## Definition

In a recommendation pipeline that progressively filters candidates, jointly consider how upstream actions affect downstream content, observations, and policies.

## Key judgment

The defining issue is that candidates and observations change with upstream actions. UNEX-RL reconstructs the pipeline in order to maintain the relationship between training and execution; a shared reward supplies a common objective but cannot repair inconsistent replay on its own.

## Engineering checks

- Change an upstream action and check that candidates, newly acquired features, and downstream actions are reconstructed together at each stage.
- Under equal budgets, compare independent stage optimization, ordinary CTDE replay, and cascade replay; evaluate final long-term returns and compute costs per stage.

## Book evidence

English preview: `ch30.pdf`, PDF pages 36–38 (Section 30.6).

## Extended guidance

This problem has distinct execution dependencies and applicability limits, warranting a macro concept. Not every multistage model can be reconstructed completely from its first-stage observation.
