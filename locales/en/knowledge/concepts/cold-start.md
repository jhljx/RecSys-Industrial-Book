---
lang: en
id: cold-start
title: Cold Start
chapter: 1
prerequisites: [recsys-funnel]
---

## Definition

Cold start occurs when a system must retrieve or rank recommendations for a user or item with insufficient historical interactions.

## Core judgment

Cold start is a decision problem under limited interaction evidence. Content features, prior knowledge, exploration, and popular-item fallbacks should be considered together.

## Engineering checks

Define separate metrics for new users, new items, and new contexts, so mature-traffic averages do not hide their performance.

## Book evidence

English preview: `ch01.pdf`, PDF page 9, Section 1.5.4. Original Chinese edition: `第一章-推荐系统概述.pdf`, PDF page 5 onward; retrieval and exploration are also covered in Chapters 4 and 28. The explicit cold-start discussion is on Chinese PDF page 11. [Chinese source](../../../../ch01%20推荐系统概述/第一章-推荐系统概述.pdf#page=11); [English preview](../../../../editions/en/ch01.pdf#page=9). Chinese and English pagination are independent.

## Extended guidance

Exploration requires safety constraints and a defined budget.
