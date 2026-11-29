# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Kkajasd/vibration-trend-20261129/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Kkajasd/vibration-trend-20261129/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

`main.py` (Python 3.13 standard library only) classifies an irregularly
sampled vibration series and estimates when its baseline changed.

## How it works

All analysis is in log space with robust medians, so it is deterministic
and fast (well under the 1.2 s cap even for 30,000 readings):

1. **Inactive floor readings** — a tight low cluster separated from the bulk
   by a large log gap is dropped; those readings are not active readings.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` regardless of shape.
3. **Glitches** — isolated single readings far from both neighbours are
   dropped; the median filter then smooths daily/weekly cycles and noise.
4. **Changepoint scan** — pre/post window medians find a departure (plus a
   late-vs-early check for slow linear rises). Onset is refined by walking
   back to the first sustained crossing of a low threshold above the early
   baseline, reported as the midpoint of the bracketing readings.
5. **Shape after onset** — recovery toward baseline is `spike_recovery`,
   a still-rising post segment is `sustained_rise`, a flat plateau is
   `step_stable`; a small step whose level already recurs before onset is
   `no_change`. Confirmation counts/spans gate a change, and a short
   elevated tail with too few readings is `insufficient_data` (rule C).

## Run it

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

It reads every `.in` file in the input directory and writes the matching
`.out` file (one JSON line: `label` and `onset_time`) to the output
directory. Two runs write identical bytes.
