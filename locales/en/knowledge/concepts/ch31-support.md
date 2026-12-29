---
id: ch31-support
title: Search and constraints in large action spaces
chapter: 31
prerequisites: [ch31-action]
lang: en
---

## Definition

Restrict candidates before scoring or map latent vectors to slates.

## Key judgment

A critic cannot recover omitted actions, and proximity does not imply behavioral support.

## Engineering checks

- Enumerate optimal small-pool slates and measure retrieval recall and logged coverage.

## Book evidence

English preview: `ch31.pdf`, PDF pages 7–44 (Section 31.2).

## Extended guidance

Small-pool errors need not generalize to the catalog.
