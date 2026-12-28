---
id: duration-threshold-labels
title: Watch-Time Threshold Labels
chapter: 23
prerequisites: [duration-modeling]
lang: en
---

## Definition
Convert continuous time into one or more classification labels based on absolute time, content-length ratios, or related thresholds.

## Key judgment
Threshold classification simplifies learning but changes the target. Absolute, proportional, and multiple thresholds retain different information.

## Engineering checks
Check class balance, ordering, and calibration by content length, user group, and time distribution. Compare continuous targets; verify threshold drift and outlier handling.

## Book evidence
English preview: `ch23.pdf`, PDF pages 1–9. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 2–10. [English PDF](../../../../editions/en/ch23.pdf#page=1); [Chinese PDF](../../../../editions/en/ch23.pdf#page=1).

Corresponding sections: 23.1.1, 23.1.2, 23.1.3, 23.1.4, 23.1.5, 23.1.6.

## Extended guidance
Bind online thresholds to business utility and monitoring versions rather than adjusting them solely to raise offline AUC.
