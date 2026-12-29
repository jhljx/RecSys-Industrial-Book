---
id: ch31-intent
title: Intent control across time scales
chapter: 31
prerequisites: [ch31-clock]
lang: en
---

## Definition

A slow policy selects a goal and a fast policy uses immediate feedback to pursue it.

## Key judgment

Long intervals miss shifts in interest; very short ones resemble a flat policy.

## Engineering checks

- Fix the low-level policy and vary the goal refresh interval while tracking completion.

## Book evidence

English preview: `ch31.pdf`, PDF pages 60–61 (Section 31.4.1).

## Extended guidance

Completing a goal need not improve cumulative return.
