---
lang: en
id: filtering
title: Filtering
chapter: 4
prerequisites: [multi-recall]
---

## Definition

Filtering removes candidates that should not proceed, using eligibility, content state, user relationships, or historical records.

## Core judgment

Filtering supports compliance, experience, and deduplication. Irreversible hard filters should precede expensive ranking.

## Engineering checks

Make filtering reasons observable and record rule versions with requests.

## Book evidence

English preview: `ch04.pdf`, PDF pages 9–11, section 4.5. Original Chinese edition: `第四章-召回与过滤模块.pdf`, PDF page 1 onward. [English PDF](../../../../editions/en/ch04.pdf#page=9).

## Extended guidance

Policy filters must prevent excessive false positives from exhausting the candidate pool.
