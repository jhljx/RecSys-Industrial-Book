---
id: ch31-gems
title: Generative slate decoding
chapter: 31
prerequisites: [ch31-support]
lang: en
---

## Definition

Pretrain a variational model on impressions and clicks, then optimize in latent space.

## Key judgment

A frozen decoder limits reachable combinations.

## Engineering checks

- Measure reconstruction accuracy separately from novel slate coverage.

## Book evidence

English preview: `ch31.pdf`, PDF pages 32–35 (Section 31.2.6).

## Extended guidance

Good reconstruction does not imply controllability.
