---
id: ch30-mdp-decision-horizon
title: Decision Location and Time Scale in a Fusion MDP
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions]
lang: en
---

## Definition

Treat one fusion decision as a step and define the modeling contract for state, action, feedback, next state, and the cumulative-return horizon.

## Key judgment

Request-level actions need not imply request-level objectives: the same weight decision may be evaluated by session or cross-session returns. Specify both where actions take effect and what termination means.

## Engineering checks

- Align request IDs, decision times, actions, exposures, feedback, and next states step by step along one trajectory.
- List conditions for session endings separately from termination of the entire optimization process, and check discounting across boundaries.

## Book evidence

English preview: `ch30.pdf`, PDF pages 2 (Section 30.1.1).

## Extended guidance

The chapter’s MDP is a modeling framework. Actual states may not be fully Markovian; report limited observability as an assumption.
