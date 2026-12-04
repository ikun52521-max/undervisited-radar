# Undervisited Radar — Rank the Next Roblox Breakout

[![Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![entry rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ikun52521-max/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![entry reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ikun52521-max/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the [Undervisited Radar bounty on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): it reads one snapshot of Roblox game records and ranks the games under 25,000 visits most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game
with a logistic-regression forecaster fitted on the competition's 12 practice
snapshots. The features are each game's recent daily-visits level, its
sustained growth (log-linear slopes and recent-vs-earlier ratios, which
separate steady growers from one-day spikes that fade), its staying power
(favorites share and session length), its age, and how much growth it still
needs to reach 100,000 visits — plus week-level platform drift, which tells
a quiet week from a viral one. The list length adapts to the week: an empty
list when the platform is drifting down and no candidate looks strong (the
right answer for a week where nothing breaks out), 10 picks in a viral week,
and otherwise about as many picks as the expected breakout count, since
extra wrong picks dilute the score.

On the 12 practice snapshots it passes 11 of 12 at the 0.4 bar (11 of 12 at
0.2, 7 of 12 at 0.6) and calls all three no-breakout weeks correctly; the
example case scores 1.0. Each run takes about 0.05 s and is deterministic.

## Run

The grader runs `python3 main.py`, which reads `/input/<id>.in` and writes
`/output/<id>.out` as `{"ranked": [...]}`. Locally:

```sh
python3 main.py <input-dir> <output-dir>
```

## License

MIT — see [LICENSE](LICENSE).

---
Optional: earn referral rewards, a second way to make money — join make.fun
with my referral link: https://make.fun/r/hyfder3x
