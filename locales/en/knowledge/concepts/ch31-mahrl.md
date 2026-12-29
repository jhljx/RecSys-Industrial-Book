---
id: ch31-mahrl
title: Multiple goals and intrinsic rewards
chapter: 31
prerequisites: [ch31-intent]
lang: en
---

## Definition

The upper policy proposes goals and the lower policy learns from goal matching and external feedback.

## Key judgment

Intrinsic rewards may crowd out real gains.

## Engineering checks

- Replay goal switches and item choices separately and audit both buffers.

## Book evidence

English preview: `ch31.pdf`, PDF pages 65–69 (Section 31.4.3).

## Extended guidance

Goal collapse undermines the hierarchy.
