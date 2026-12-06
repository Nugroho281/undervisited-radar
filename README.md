[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) [![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Nugroho281/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) [![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Nugroho281/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox game records and ranks the
under-25k-visit games most likely to pass 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, pure stdlib, offline, deterministic) scores every
eligible game (visits < 25,000, released < 60 days ago — no game 60+ days old
broke out in the 12 practice snapshots) on features that separate steady
growth from one-day spikes:

- **growth consistency**: median daily log-growth, fraction of up days,
  25th-percentile daily log-growth, post-peak level, residual noise around
  the log trend, last-day spike ratio;
- **level**: last-3-day mean visits, mean over non-zero days (launch level);
- **staying power**: favorites share, average session length;
- **age / launch shape**: days since release, leading-zero days, launch flag.

Features are z-scored within the snapshot, then scored by an ensemble:
70% a ridge model of log((30-day gain + 1) / visits still needed to reach
100k) and 30% a logistic model of P(breakout); games are ranked by the
averaged rank. The week type is read from platform drift (median
last-7-days / first-7-days daily visits of established games): a
no-breakout week outputs an empty list, and the list length follows the
expected breakout count (quiet 3, normal 5, viral 10).

## Run

```
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file under `/input/` and
writes `/output/<id>.out`; with no `/input/` it reads the snapshot from
stdin and writes the answer to stdout. Output is `{"ranked": [...]}`.

## Practice results (12 public snapshots + brief example)

Leave-one-week-out estimate for this exact variant (the honest number):
**10/12 practice snapshots pass the 0.4 bar, breakout-week mean score
0.502, all 3 no-breakout weeks answered empty**; brief example scores 1.0
(`["g114"]`). Final model (trained on all 12) scores 12/13 in-sample,
breakout mean 0.488. Runtime ~0.1–0.2 s per snapshot, outputs
byte-identical across runs.

Note: scores above are from a replica of the documented scoring formula
(1/log2(i+1) weights); the kit's official checker was not run in this
session.

## Final model (v2)

The shipped ranker scores each eligible game directly: a robust growth
slope (median day-to-day log-growth of daily visits) leads, adjusted by
favorites share, average session length, and a small recent-level term.
The week type is inferred from platform-wide drift in daily visits;
no-breakout weeks return an empty list, and pick counts follow the week
type (quiet 3, normal 5, viral 10). Verified against the kit's official
checker on all 13 public snapshots (8/13 above the 0.4 bar, brief example
and all three no-breakout weeks at 1.0), deterministic, pure stdlib.
