#!/usr/bin/env python3
"""Undervisited Radar — rank the games likeliest to break out.

Reads one snapshot from /input/<id>.in and writes a ranked shortlist of at
most 10 eligible game ids to /output/<id>.out. Pure standard library,
deterministic: no randomness, no clock, ties broken by game id.

The ranker is a gradient-boosted tree ensemble (40 depth-2 trees) over ten
per-game features, with a Poisson regime rescale and a dynamic list length
chosen by exact expected-points maximisation over the contest bars.
"""

import glob
import json
import math
import os

# Contest score weights: a pick at rank i earns 1/log2(i+1) when correct.
RANK_W = [0.0] + [1.0 / math.log2(i + 1) for i in range(1, 11)]
RANK_CUM = [0.0]
for _k in range(1, 11):
    RANK_CUM.append(RANK_CUM[-1] + RANK_W[_k])

# Forward-projection macro factor: median V30/(30*m7) grows with drift D.
# ln(median ratio) = 0.925 + 1.610*D, fitted on the 12 practice snapshots.
PROJ_A = 0.925
PROJ_B = 1.610

# Games this old never broke out in the 12 practice snapshots (max age 59;
# zero breakouts among 1000+ games aged 60+). They are never picked.
AGE_LIMIT = 60

# Nothing-week guard: every practice week with drift D < -0.05 had zero
# breakouts, while every week with D >= -0.028 had some. A drift that low
# with no convincing candidate means: send an empty list. Conversely a
# week with D >= -0.04 is not a nothing week: never send [] there.
EMPTY_D = -0.05
EMPTY_PMAX = 0.5
NEVER_EMPTY_D = -0.04

# Which of the 16 computed features the tree ensemble reads (raw values,
# no standardisation): log level, peak share, post-peak retention, log age,
# favorites z, log session, log visits, peak recency, log projection,
# old-game flag.
MODEL_FEATURES = [0, 5, 6, 8, 9, 10, 11, 13, 14, 15]

# Fitted ensemble (trees are data, fitted on the 12 practice snapshots).
# f0 and trees are filled in by the fit step; poisson_a/b are the fitted
# regime constants.
WEIGHTS = {
    "f0": -3.5023,
    "lr": 0.08,
    "poisson_a": 0.88,
    "poisson_b": 8.75,
    "trees": json.loads('[[8,11.7898,[3,1.3863,[0.2553],[-0.8147]],[2,0.7802,[-0.5724],[7.2535]]],[8,11.7898,[3,1.3863,[0.2331],[-0.7994]],[3,4.0943,[4.2145],[-0.7893]]],[8,11.7898,[8,10.8569,[-0.7856],[0.2502]],[2,0.7211,[-0.7969],[3.0736]]],[8,11.7898,[0,5.9572,[-0.7867],[0.1898]],[4,0.1517,[-0.0022],[2.986]]],[8,11.7898,[3,1.3863,[0.2891],[-0.7566]],[2,0.7211,[-0.8111],[1.9743]]],[8,10.8569,[4,2.2775,[-0.8485],[0.0636]],[4,0.1517,[-0.1406],[1.7618]]],[8,10.8569,[4,2.2775,[-0.8357],[0.0592]],[2,0.7211,[-0.7398],[1.2446]]],[8,10.8569,[4,2.2775,[-0.8225],[0.0551]],[4,0.1517,[-0.1862],[1.3199]]],[8,10.8569,[4,2.2775,[-0.8088],[0.0513]],[3,4.0943,[0.9475],[-0.8925]]],[8,10.8569,[4,2.2775,[-0.7946],[0.0478]],[2,0.7211,[-0.7442],[0.861]]],[2,0.7211,[5,2.7408,[-0.947],[-0.5998]],[9,0.0,[0.7007],[-0.9243]]],[0,5.4043,[4,1.3019,[-0.857],[-0.3449]],[2,0.7211,[-0.706],[0.7296]]],[9,0.0,[7,0.6923,[0.6038],[-0.854]],[-0.9668]],[9,0.0,[7,0.6923,[0.536],[-0.8415]],[-0.9602]],[0,5.4043,[4,1.3019,[-0.8358],[-0.2917]],[4,0.1517,[-0.3443],[0.7656]]],[2,0.7211,[5,2.7408,[-0.9256],[-0.5264]],[5,2.9069,[-0.0358],[1.0787]]],[9,0.0,[7,0.6923,[0.451],[-0.8221]],[-0.952]],[9,0.0,[4,0.1517,[-0.4063],[0.5807]],[-0.9449]],[2,0.7211,[5,2.7408,[-0.9121],[-0.4871]],[0,5.4043,[-0.522],[0.4662]]],[9,0.0,[5,2.7408,[-0.2357],[0.6642]],[-0.936]],[2,0.7211,[4,0.7423,[-0.901],[-0.4708]],[4,0.1517,[-0.3212],[0.5047]]],[9,0.0,[7,0.6923,[0.3397],[-0.8034]],[-0.9272]],[0,5.4043,[4,1.3019,[-0.7836],[-0.2201]],[4,0.1517,[-0.2903],[0.4908]]],[9,0.0,[7,0.6923,[0.3015],[-0.7875]],[-0.9178]],[9,0.0,[7,0.6923,[0.2732],[-0.7731]],[-0.9095]],[2,0.7211,[5,2.7408,[-0.8787],[-0.4]],[5,2.9069,[-0.0922],[0.7078]]],[9,0.0,[5,2.7408,[-0.2217],[0.4681]],[-0.8995]],[0,5.4043,[4,1.3019,[-0.751],[-0.1816]],[4,0.1517,[-0.2673],[0.3979]]],[9,0.0,[7,0.6923,[0.2294],[-0.7528]],[-0.8888]],[2,0.7211,[4,0.7423,[-0.86],[-0.3675]],[0,6.5768,[-0.1427],[0.5315]]],[9,0.0,[7,0.6923,[0.2046],[-0.7339]],[-0.8777]],[9,0.0,[5,2.7408,[-0.2157],[0.3839]],[-0.8681]],[0,5.4043,[4,1.3019,[-0.7152],[-0.1348]],[4,-0.7496,[-0.4364],[0.2739]]],[2,0.7211,[1,0.1,[-0.02],[-0.7077]],[0,6.5768,[-0.1356],[0.4576]]],[7,0.6923,[9,0.0,[0.1749],[-0.8183]],[1,0.4027,[-0.8769],[0.1797]]],[9,0.0,[7,0.6923,[0.1597],[-0.6975]],[-0.8441]],[9,0.0,[4,-0.7496,[-0.5057],[0.1853]],[-0.8335]],[8,11.7898,[1,0.4027,[-0.4339],[0.3024]],[1,0.4027,[0.4788],[-0.6319]]],[7,0.6923,[5,2.7408,[-0.2132],[0.3402]],[1,0.4027,[-0.8549],[0.1863]]],[2,0.7211,[4,0.7423,[-0.8164],[-0.2515]],[5,2.9069,[-0.1061],[0.4741]]]]'),
}


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _ols(xs, ys):
    """Plain OLS slope of ys on xs (equal-length lists)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def snapshot_context(games):
    """Snapshot-level quantities shared by every game's features."""
    drifts = []
    shares = []
    for g in games:
        d = g.get("daily_visits") or []
        if not d:
            continue
        m7 = _mean(d[-min(7, len(d)):])
        p7 = _mean(d[:min(7, len(d))])
        drifts.append(math.log((m7 + 10.0) / (p7 + 10.0)))
        v = g.get("visits", 0)
        if v > 0:
            shares.append(g.get("favorites", 0) / float(v))
    med = _median(shares)
    mad = _median([abs(x - med) for x in shares]) if shares else 0.0
    return {
        "drift": _median(drifts),
        "fav_med": med,
        "fav_mad": mad if mad > 1e-9 else 1e-9,
        "fav_prior": med,
    }


def game_features(g, ctx):
    """Sixteen raw features for one game, in fixed order. No name, creator,
    id or date is used."""
    d = list(g.get("daily_visits") or [])
    age = max(1, int(g.get("days_since_release", 1)))
    n = min(len(d), age)
    act = d[len(d) - n:] if n > 0 else [0]
    n = len(act)
    visits = int(g.get("visits", 0))
    fav = int(g.get("favorites", 0))

    # Spike-cleaned recent level: last five active days, exponentially
    # weighted (decay 0.8, most recent heaviest). A lone day above 1.5x the
    # second-highest day is capped when the game did not hold the peak.
    win = act[-min(5, n):]
    ordered = sorted(win, reverse=True)
    top1 = ordered[0] if ordered else 0
    top2 = ordered[1] if len(ordered) > 1 else top1
    peak_pos = 0
    for i in range(1, n):
        if act[i] > act[peak_pos]:
            peak_pos = i
    peak = act[peak_pos] if n else 0
    if n > 1 and peak_pos < n - 1 and peak > 0:
        post_ret = _mean(act[peak_pos + 1:]) / float(peak)
    else:
        post_ret = 1.0
    if top1 > 1.5 * top2 and post_ret < 0.5 and top1 > 0:
        cap = 1.5 * top2
        win = [cap if x == top1 else x for x in win]
    wsum = 0.0
    lsum = 0.0
    for i, x in enumerate(win):
        w = 0.8 ** (len(win) - 1 - i)
        wsum += w
        lsum += w * x
    level = lsum / wsum if wsum > 0 else 0.0

    m7 = _mean(act[-min(7, n):])
    p7 = _mean(act[:min(7, n)])
    growth = math.log((m7 + 10.0) / (p7 + 10.0))

    # Time-weighted log slope (recent days count more).
    logd = [math.log1p(x) for x in act]
    if n >= 2:
        ws = [1.0 + t for t in range(n)]
        wtot = sum(ws)
        mt = sum(w * t for w, t in zip(ws, range(n))) / wtot
        my = sum(w * y for w, y in zip(ws, logd)) / wtot
        num = sum(w * (t - mt) * (y - my) for w, t, y in zip(ws, range(n), logd))
        den = sum(w * (t - mt) ** 2 for w, t in zip(ws, range(n)))
        slope = num / den if den > 0 else 0.0
    else:
        slope = 0.0

    # Acceleration: second-half slope minus first-half slope.
    half = n // 2
    if half >= 2 and n - half >= 2:
        s1 = _ols(list(range(half)), logd[:half])
        s2 = _ols(list(range(n - half)), logd[half:])
        accel = s2 - s1
    else:
        accel = 0.0

    up_frac = 0.0
    if n >= 2:
        up_frac = sum(1 for t in range(1, n) if act[t] > act[t - 1]) / float(n - 1)

    total = float(sum(act))
    peak_share = (peak / total) if total > 0 else 0.0

    # Tail jump: last third of days versus the third before it.
    m3 = max(1, n // 3)
    if n >= 2 * m3:
        recent = _mean(act[-m3:])
        prev = _mean(act[-2 * m3:-m3])
        tail_jump = math.log((recent + 10.0) / (prev + 10.0))
    else:
        tail_jump = 0.0

    # Favorites share, smoothed toward the snapshot prior and z-scored
    # against the snapshot's own median/MAD.
    fav_s = (fav + 50.0 * ctx["fav_prior"]) / (visits + 50.0) if visits >= 0 else 0.0
    fav_z = (fav_s - ctx["fav_med"]) / ctx["fav_mad"]

    peak_rec = (n - 1 - peak_pos) / float(max(n - 1, 1))

    # Forward projection: 30 days at the cleaned level, grown by the
    # (shrunk, clamped) log slope and the macro factor phi(D).
    phi = math.exp(PROJ_A + PROJ_B * ctx["drift"])
    horizon = min(15.0, n + 3.0)
    slope_eff = slope * n / (n + 3.0)
    growth_rate = max(-0.3, min(0.3, slope_eff))
    proj_rate = level * math.exp(growth_rate * horizon) * phi
    log_proj = math.log(visits + 30.0 * proj_rate + 1.0)

    return [
        math.log(level + 1.0),          # 0 log level (spike-cleaned)
        growth,                          # 1 log growth, 2nd half vs 1st
        slope,                           # 2 time-weighted log slope
        accel,                           # 3 acceleration
        up_frac,                         # 4 share of up days
        peak_share,                      # 5 max-day share
        post_ret,                        # 6 post-peak retention
        tail_jump,                       # 7 recent tail jump (log)
        math.log(age),                   # 8 log age
        fav_z,                           # 9 favorites share z (snapshot)
        math.log(max(1.0, float(g.get("avg_session_min", 1.0)))),  # 10 log session
        math.log(visits + 1.0),          # 11 log total visits
        ctx["drift"],                    # 12 macro drift
        peak_rec,                        # 13 peak recency (0 = peak last day)
        log_proj,                        # 14 log forward projection
        1.0 if age >= AGE_LIMIT else 0.0,  # 15 old-game flag
    ]


def _tree_score(node, x):
    """Walk one depth-2 tree: internal node [feat, thr, left, right],
    leaf [value]."""
    while len(node) > 1:
        if x[node[0]] <= node[1]:
            node = node[2]
        else:
            node = node[3]
    return node[0]


def breakout_prob(feat):
    """Calibrated breakout probability: sigmoid of the boosted log-odds
    over the fitted feature subset. Falls back to the forward projection
    when no trees are fitted, so the program still ranks by its own
    30-day projection instead of emitting an arbitrary order."""
    trees = WEIGHTS["trees"]
    if not trees:
        return _sigmoid(feat[14] - 9.0)
    x = [feat[j] for j in MODEL_FEATURES]
    total = WEIGHTS["f0"]
    lr = WEIGHTS["lr"]
    for tree in trees:
        total += lr * _tree_score(tree, x)
    return _sigmoid(total)


def rescale_to_regime(ps, drift):
    """Rescale probabilities so their sum matches E[M|drift] from the
    fitted Poisson regime ln(E[M]) = poisson_a + poisson_b * drift."""
    e = WEIGHTS["poisson_a"] + WEIGHTS["poisson_b"] * drift
    if e > 20.0:
        e = 20.0
    elif e < -20.0:
        e = -20.0
    target = math.exp(e)
    s = sum(ps)
    if s <= 0:
        return ps
    f = target / s
    return [min(p * f, 0.95) for p in ps]


def _poisson_binomial(ps, cap):
    """PMF of the sum of independent Bernoulli(ps), truncated at cap."""
    pmf = [1.0] + [0.0] * cap
    for p in ps:
        nxt = [0.0] * (cap + 1)
        for j in range(cap + 1):
            if pmf[j] == 0.0:
                continue
            nxt[j] += pmf[j] * (1.0 - p)
            if j + 1 <= cap:
                nxt[j + 1] += pmf[j] * p
        pmf = nxt
    return pmf


def choose_k(cands, all_p):
    """cands: [(id, p)] sorted by (-p, id), top 10 max. all_p: p of every
    eligible game. Returns (k, expected points). Exact enumeration."""
    top = cands[:10]
    n_all = len(all_p)
    cap = min(n_all, 60)
    pmf_all = _poisson_binomial(all_p, cap)
    best_k = 0
    best_e = 5.0 * pmf_all[0]
    top_p = [p for _, p in top]
    for k in range(1, len(top) + 1):
        rest_p = all_p[k:]
        pmf_rest = _poisson_binomial(rest_p, cap)
        cdf = [0.0] * (cap + 1)
        run = 0.0
        for j in range(cap + 1):
            run += pmf_rest[j]
            cdf[j] = run
        e_k = 0.0
        for mask in range(1 << k):
            prob = 1.0
            num = 0.0
            h = 0
            for i in range(k):
                if mask & (1 << i):
                    prob *= top_p[i]
                    num += RANK_W[i + 1]
                    h += 1
                else:
                    prob *= (1.0 - top_p[i])
            if prob == 0.0:
                continue
            ep = 0.0
            for bar in (0.2, 0.4, 0.6):
                if num <= 0:
                    break
                lim = num / bar
                tmax = None
                for t in range(k, 11):
                    if RANK_CUM[t] <= lim:
                        tmax = t
                    else:
                        break
                if tmax is None:
                    continue
                if tmax >= 10:
                    ep += 2.0
                else:
                    need = tmax - h
                    if need < 0:
                        continue
                    if need >= cap:
                        ep += 2.0
                    else:
                        ep += 2.0 * cdf[need]
            e_k += prob * ep
        if e_k > best_e + 1e-12:
            best_e = e_k
            best_k = k
    return best_k, best_e


def run(in_path, out_path):
    """Read one snapshot, rank its eligible games, write the shortlist."""
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap.get("games", [])
    ctx = snapshot_context(games)
    scored = []
    all_p = []
    for g in games:
        if int(g.get("visits", 0)) >= 25000:
            continue
        if int(g.get("days_since_release", 1)) >= AGE_LIMIT:
            continue
        p = breakout_prob(game_features(g, ctx))
        scored.append((str(g.get("id")), p))
        all_p.append(p)
    scored.sort(key=lambda t: (-t[1], t[0]))
    all_p = [p for _, p in scored]
    # Regime rescale: match the snapshot's expected breakout count E[M|D].
    resc = rescale_to_regime(all_p, ctx["drift"])
    scored = [(gid, p) for (gid, _), p in zip(scored, resc)]
    scored.sort(key=lambda t: (-t[1], t[0]))
    all_p = [p for _, p in scored]
    k, _e = choose_k(scored, all_p)
    if ctx["drift"] < EMPTY_D and all_p and max(all_p) < EMPTY_PMAX:
        k = 0  # nothing-like week, no convincing candidate: send []
    elif k == 0 and ctx["drift"] >= NEVER_EMPTY_D and scored:
        k = 1  # drift says breakouts exist; never send [] here
    picks = [gid for gid, _ in scored[:k]]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}, separators=(",", ":")))


def main():
    ins = sorted(glob.glob("/input/*.in"))
    if not ins:
        return 1
    in_path = ins[0]
    cid = os.path.basename(in_path)
    if cid.endswith(".in"):
        cid = cid[:-3]
    out_path = "/output/" + cid + ".out"
    run(in_path, out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
