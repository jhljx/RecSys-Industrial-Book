---
id: ch33-epsilon
title: Mixture probabilities in random exploration
chapter: 33
prerequisites: [ch33-value]
lang: en
---

## Definition

Add the probabilities of all paths leading to each action.

## Key judgment

The greedy winner can also be sampled randomly. Branch probability alone is insufficient.

## Engineering checks

- For three eligible items compare total probabilities with empirical frequencies.

## Book evidence

English preview: `ch33.pdf`, PDF pages 2–3 (Section 33.2).

## Extended guidance

Nonuniform draws require the actual request weights.
