# Vibration Trend Classifier

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ghulamchaidar/vibration-classifier-20261201/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/ghulamchaidar/vibration-classifier-20261201/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify an irregularly sampled vibration series and estimate when its
baseline changed. Python 3.13 standard library only; `main.py` reads one
JSON line from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and
writes `{"label", "onset_time"}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`.

## Idea

Work in log space on a 7-reading rolling median, so recurring operating
levels and glitches stop masking the trend. The baseline is the 75th
percentile of the first quarter (the median can sit on a low recurring
level while the change lives on the active level). Low inactive floor
readings are removed by finding the largest sorted gap; isolated glitches
are dropped against a short rolling median. Rules A/B (fewer than 15
active readings, or an active span under 14 days) return
`insufficient_data` regardless of shape, and a confirmed change needs at
least 6 pre-onset readings spanning 10 days and 7 post-onset spanning 14.

Onset is the breakpoint of the best two-segment linear fit on the lightly
smoothed series, clamped between the first rise above 1.08x baseline and
just past the first 1.20x crossing: a level crossing lags a slow ramp and
a walk-back overshoots on a slow drift, while the slope change itself sits
at the true start. The label comes from the post-onset shape: a spike is
one whose tail has given back most of the peak's elevation over the
pre-change level, a rise is one whose tail keeps climbing, anything else
that stays up is a step.

## Dev score

100/100 on the 8 public examples (all labels correct, onsets within
0.00–2.69 days of the reference brackets). Every case runs in ~40 ms,
well under the 1.2 s cap, including a 30,000-reading series (~110 ms).
