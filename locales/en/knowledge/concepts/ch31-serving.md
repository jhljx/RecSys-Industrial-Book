---
id: ch31-serving
title: Session policy cache lifecycle
chapter: 31
prerequisites: [ch31-clock]
lang: en
---

## Definition

Scope high-level decisions by user, session and policy version.

## Key judgment

Returning after a timeout should not restore an obsolete goal.

## Engineering checks

- Replay out-of-order requests and version changes to verify invalidation and fallback.

## Book evidence

English preview: `ch31.pdf`, PDF pages 88–91 (Section 31.5).

## Extended guidance

Manage long-term profiles separately from session caches.
