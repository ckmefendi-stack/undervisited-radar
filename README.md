# Undervisited Radar — v2 (gradient-boosted trees)

Ranks the games likeliest to pass 100,000 visits within 30 days after a
snapshot, among games under 25,000 visits. Pure Python standard library,
deterministic, no network.

## How it works

- **Features (16 per game):** spike-cleaned recent level, log growth,
  time-weighted log slope, acceleration, up-day share, peak share,
  post-peak retention, tail jump, log age, favorites-share z-score,
  log session length, log visits, macro drift, peak recency, log forward
  projection, old-game flag. Names, creators, ids and dates carry no
  signal and are never used.
- **Model:** gradient-boosted trees — 40 depth-2 trees, learning rate
  0.08, min leaf 50 — over ten of those features (raw values, no
  standardisation). Fitted on the 12 public practice snapshots.
- **Regime rescale:** probabilities are rescaled so their sum matches
  E[M|drift] from a Poisson fit (ln E[M] = 0.88 + 8.75·D), where D is
  the snapshot's median log drift.
- **List length:** dynamic k\* (0–10) chosen by exact expected-points
  maximisation over the contest bars (Poisson-binomial DP + exact
  2^k enumeration). Games aged 60+ days are never picked.
- **Empty-list guard:** a week with drift below −0.05 and no candidate
  above 0.5 sends an empty list; a week with drift at or above −0.04
  never sends one.

## Validation (12 practice snapshots, leave-one-snapshot-out)

| metric | v2 (this) | v1 (logistic) |
|---|---|---|
| LOSO mean score | 0.641 | 0.608 |
| pass bar 0.2 | 12/12 | 11/12 |
| pass bar 0.4 | 9/12 | 9/12 |
| pass bar 0.6 | 7/12 | 5/12 |
| dev points | 72/96 | 72/96 |

Public examples (`validate.py`, in-sample): 76/100, all deterministic,
slowest run 0.08 s (cap 2 s).

## Layout

- `main.py` — the whole entry: features, GBT predictor (trees are data
  in `WEIGHTS`), rescale, `choose_k`, guards, file I/O.
- `LICENSE` — MIT.
- `.makefun/owner.json` — payout-wallet claim file.
