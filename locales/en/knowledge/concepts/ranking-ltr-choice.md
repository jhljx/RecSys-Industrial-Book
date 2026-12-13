---
lang: en
id: ranking-ltr-choice
title: Choosing Behavioral Prediction and LTR Objectives
chapter: 6
prerequisites: [ranking]
---

## Definition
Behavioral prediction estimates user feedback. Learning to Rank (LTR) learns ordering relationships between candidates or the order of a list.

## Core judgment
Behavioral prediction provides interpretable click, watch-time, and interaction estimates. LTR directly learns integrated ranking preferences. They complement each other; improved ranking loss does not establish accurate predictions for every target.

## Engineering checks
Hold candidates and traffic fixed, then assess calibration, within-request ranking, segment performance, and downstream fusion separately. Check the windows and definitions of LTR labels and behavioral feedback.

## Book evidence
Original Chinese edition: `第六章-精排模块.pdf`, PDF pages 2–3, section 6.2. English preview: `ch06.pdf`, PDF pages 2–3. [English PDF](../../../../editions/en/ch06.pdf); [Chinese PDF](../../../../editions/en/ch06.pdf#page=2).

## Extended guidance
Decide which predictions enter the interpretable business formula and which ranking signals supplement it; bound serving costs.
