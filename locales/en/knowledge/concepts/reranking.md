---
lang: en
id: reranking
title: Reranking
chapter: 7
prerequisites: [ranking]
---

## Definition
Reranking adjusts an existing candidate ordering to form the displayed list, considering position, relationships between items, and list-level properties.

## Core judgment
It uses fine-ranking scores while handling list constraints, repetition, diversity, and business rules.

## Engineering checks
Separate hard constraints from soft objectives and record the reason for every position change.

## Book evidence
Original Chinese edition: `第七章-重排模块.pdf`, PDF page 1. English preview: `ch07.pdf`, PDF pages 1–2. [English PDF](../../../../editions/en/ch07.pdf); [Chinese PDF](../../../../editions/en/ch07.pdf#page=1).

## Extended guidance
Evaluate reranking benefits through the experience of the whole list.
