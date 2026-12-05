# Undervisited Radar — GBT Breakout Ranker (v2)

Ranks the games under 25,000 visits most likely to pass 100,000 visits
within 30 days of a snapshot, likeliest first (at most 10 picks).

## How it works

- **Features (16 per game):** spike-cleaned exponential level, growth, weighted
  slope, acceleration, up-fraction, peak share, post-peak retention,
  tail jump, log age, favourite z-score, log session length, log visits,
  snapshot drift D, peak recency, forward log-projection, and an old-game
  flag. All computed from the snapshot alone (stdlib only).
- **Model:** gradient-boosted trees — 40 depth-2 trees, learning rate 0.08,
  min leaf 50, thresholds at 8 quantiles — over 10 of the 16 features
  (log level, peak share, post-peak retention, log age, favourite z,
  log session, log visits, peak recency, log projection, old flag).
  Fitted on the 12 public practice snapshots (eligible games only).
- **Regime rescale:** probabilities are rescaled so their sum matches the
  expected breakout count for the week's drift D
  (ln E[M] = 0.88 + 8.75 * D), capped at 0.95 each.
- **List length:** `choose_k` picks k in 0..10 by expected contest points —
  a Poisson-binomial model of breakouts outside the top-k plus an exact
  2^k enumeration of hit/miss patterns over the top-k, scored against the
  0.2 / 0.4 / 0.6 bars.
- **Guards:** games 60+ days old are never picked. If the drift is below
  -0.05 and no candidate reaches 0.5, the answer is the empty list; if
  k comes out 0 in a live week (drift >= -0.04) with candidates available,
  one pick is forced.

## Measured results (12 public practice snapshots)

- **Leave-one-snapshot-out:** mean score 0.629; 12/12 pass the 0.2 bar,
  10/12 pass 0.4, 5/12 pass 0.6; 80/96 dev points.
- **In-sample (validate.py, 13 examples incl. ex1):** 84/100, every case
  deterministic, slowest run 0.081 s (cap 2 s).
- **Contract:** at most 10 unique eligible ids, valid JSON, ex1 exactly
  `["g114"]`; two runs byte-identical.

## Entry point

`main.py` (Python 3.13, stdlib only). Reads `/input/<id>.in`, writes
`/output/<id>.out` as `{"ranked": [...]}`.
