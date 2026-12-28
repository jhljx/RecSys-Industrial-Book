---
id: ch30-sequential-fusion-decisions
title: Personalized Fusion Decisions under Sequential Feedback
chapter: 30
prerequisites: [rl-recsys, contextual-fusion-weights]
lang: en
---

## Definition

Treat the combination of existing task predictions as a decision conditioned on user and request state, and evaluate it through subsequent feedback.

## Key judgment

Choose the time scale before the action representation. BatchRL-MTF emphasizes session-level returns, RLUR extends to cross-session return visits, xMTF expands the fusion function, and GRADE uses group-relative comparison. Their shared fusion problem has different training and value-signal boundaries.

## Engineering checks

- Diagram prediction models, fusion policies, ranking results, and subsequent states, marking the variables actually controlled by the policy.
- Fix candidate sets and prediction models; compare fixed weights, supervised dynamic weights, and RL policies, reporting immediate, session, and return-visit metrics separately.

## Book evidence

English preview: `ch30.pdf`, PDF pages 7–23 (Section 30.3).

English preview: `ch30.pdf`, PDF pages 30–36 (Section 30.5).

## Extended guidance

RL requires data that supports judgments about sequential returns. User personalization or a more complex function alone does not establish long-term gains.
