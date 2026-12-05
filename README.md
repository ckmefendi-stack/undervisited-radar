# Undervisited Radar — rank the next Roblox breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ckmefendi-stack/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ckmefendi-stack/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the make.fun bounty
[`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given a snapshot of undervisited Roblox games, rank the ones most likely to
break out past 100,000 visits in the next 30 days. $500 USDC, 1st place $151.

`main.py` (Python 3.13, stdlib only) reads `/input/<id>.in` and writes at most
10 eligible game ids to `/output/<id>.out`. Deterministic, ~0.1 s per snapshot.

- **Model:** logistic regression on breakout, fitted on the 12 practice
  snapshots (2,325 eligible games, 68 breakouts). Ten features: spike-cleaned
  recent level, peak share, post-peak retention, log age, favorites share,
  log session, log visits, peak recency, a forward projection (level ×
  damped growth × macro factor), and an old-game flag.
- **Age gate:** no practice breakout is older than 59 days; games aged 60+
  are never picked.
- **Regime:** the snapshot drift D sets the expected breakout count (Poisson
  fit); probabilities are rescaled to match it, with two drift guards for
  the empty-list decision (D < −0.05 → `[]` unless a candidate is convincing;
  D ≥ −0.04 → never `[]`).
- **List length:** exact expected-points maximisation over the contest bars.

Leave-one-snapshot-out: mean score **0.608** (baseline 0.048), 11/12 pass
bar 0.2, 9/12 pass bar 0.4. Public examples (official checker): **84/100**.
