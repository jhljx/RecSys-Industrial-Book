---
id: ch31-episode
title: Session boundaries and cumulative return
chapter: 31
prerequisites: []
lang: en
---

## Definition

Session boundaries determine which requests share a return.

## Key judgment

Timeouts can truncate delayed feedback.

## Engineering checks

- Compare trajectory lengths under app lifecycle and inactivity rules on the same logs.

## Book evidence

English preview: `ch31.pdf`, PDF pages 2–3 (Section 31.1.1).

## Extended guidance

Midnight need not end a session.
