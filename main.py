#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (/input/<id>.in), writes a ranked shortlist of at most
10 eligible game ids (/output/<id>.out). Pure stdlib, deterministic.
Model: gradient-boosted trees on breakout, fitted on the 12 practice
snapshots; calibrated breakout probabilities; dynamic list length chosen
by exact expected-points maximisation over the contest bars.
"""
import glob
import json
import math
import os

# 1/log2(i+1) for rank i (1-based); WCUM[k] = sum of the first k weights.
W = [0.0] + [1.0 / math.log2(i + 1) for i in range(1, 11)]
WCUM = [0.0]
for _i in range(1, 11):
    WCUM.append(WCUM[-1] + W[_i])


# Forward-projection macro factor: median V30/(30*m7) grows with drift D.
# Fitted on the 12 practice snapshots: ln(median ratio) = 0.925 + 1.610*D
# (residual std 0.106). See work/train.py.
PHI_A = 0.925
PHI_B = 1.610
# No breakout in the 12 practice snapshots has age >= 60 (max age 59;
# 0 breakouts among 1000+ games aged >= 60). Games at/above this age are
# gated out of the pick list.
AGE_GATE = 60

# Nothing-week guard: in the 12 practice snapshots every week with drift
# D < -0.05 had zero breakouts, while every week with D >= -0.028 had some.
# If the drift is that low and no candidate is convincing, send an empty
# list (worth 5 points if truly nothing broke out) instead of gambling.
# Conversely, if D >= -0.04 the week is not a nothing week: never send [].
NOTHING_D = -0.05
NOTHING_PMAX = 0.5
NEVER_EMPTY_D = -0.04

# Fitted weights (filled by work/fit_gbt_v2.py; do not edit by hand).
# WEIGHTS-BEGIN
WEIGHTS = {"model":"gbt","f0":-3.5023,"lr":0.08,"trees":[[8,11.7898,[3,1.3863,[0.2553],[-0.8147]],[2,0.7802,[-0.5724],[7.2535]]],[8,11.7898,[3,1.3863,[0.2331],[-0.7994]],[3,4.0943,[4.2145],[-0.7893]]],[8,11.7898,[8,10.8569,[-0.7856],[0.2502]],[2,0.7211,[-0.7969],[3.0736]]],[8,11.7898,[0,5.9572,[-0.7867],[0.1898]],[4,0.1517,[-0.0022],[2.986]]],[8,11.7898,[3,1.3863,[0.2891],[-0.7566]],[2,0.7211,[-0.8111],[1.9743]]],[8,10.8569,[4,2.2775,[-0.8485],[0.0636]],[4,0.1517,[-0.1406],[1.7618]]],[8,10.8569,[4,2.2775,[-0.8357],[0.0592]],[2,0.7211,[-0.7398],[1.2446]]],[8,10.8569,[4,2.2775,[-0.8225],[0.0551]],[4,0.1517,[-0.1862],[1.3199]]],[8,10.8569,[4,2.2775,[-0.8088],[0.0513]],[3,4.0943,[0.9475],[-0.8925]]],[8,10.8569,[4,2.2775,[-0.7946],[0.0478]],[2,0.7211,[-0.7442],[0.861]]],[2,0.7211,[5,2.7408,[-0.947],[-0.5998]],[9,0.0,[0.7007],[-0.9243]]],[0,5.4043,[4,1.3019,[-0.857],[-0.3449]],[2,0.7211,[-0.706],[0.7296]]],[9,0.0,[7,0.6923,[0.6038],[-0.854]],[-0.9668]],[9,0.0,[7,0.6923,[0.536],[-0.8415]],[-0.9602]],[0,5.4043,[4,1.3019,[-0.8358],[-0.2917]],[4,0.1517,[-0.3443],[0.7656]]],[2,0.7211,[5,2.7408,[-0.9256],[-0.5264]],[5,2.9069,[-0.0358],[1.0787]]],[9,0.0,[7,0.6923,[0.451],[-0.8221]],[-0.952]],[9,0.0,[4,0.1517,[-0.4063],[0.5807]],[-0.9449]],[2,0.7211,[5,2.7408,[-0.9121],[-0.4871]],[0,5.4043,[-0.522],[0.4662]]],[9,0.0,[5,2.7408,[-0.2357],[0.6642]],[-0.936]],[2,0.7211,[4,0.7423,[-0.901],[-0.4708]],[4,0.1517,[-0.3212],[0.5047]]],[9,0.0,[7,0.6923,[0.3397],[-0.8034]],[-0.9272]],[0,5.4043,[4,1.3019,[-0.7836],[-0.2201]],[4,0.1517,[-0.2903],[0.4908]]],[9,0.0,[7,0.6923,[0.3015],[-0.7875]],[-0.9178]],[9,0.0,[7,0.6923,[0.2732],[-0.7731]],[-0.9095]],[2,0.7211,[5,2.7408,[-0.8787],[-0.4]],[5,2.9069,[-0.0922],[0.7078]]],[9,0.0,[5,2.7408,[-0.2217],[0.4681]],[-0.8995]],[0,5.4043,[4,1.3019,[-0.751],[-0.1816]],[4,0.1517,[-0.2673],[0.3979]]],[9,0.0,[7,0.6923,[0.2294],[-0.7528]],[-0.8888]],[2,0.7211,[4,0.7423,[-0.86],[-0.3675]],[0,6.5768,[-0.1427],[0.5315]]],[9,0.0,[7,0.6923,[0.2046],[-0.7339]],[-0.8777]],[9,0.0,[5,2.7408,[-0.2157],[0.3839]],[-0.8681]],[0,5.4043,[4,1.3019,[-0.7152],[-0.1348]],[4,-0.7496,[-0.4364],[0.2739]]],[2,0.7211,[1,0.1,[-0.02],[-0.7077]],[0,6.5768,[-0.1356],[0.4576]]],[7,0.6923,[9,0.0,[0.1749],[-0.8183]],[1,0.4027,[-0.8769],[0.1797]]],[9,0.0,[7,0.6923,[0.1597],[-0.6975]],[-0.8441]],[9,0.0,[4,-0.7496,[-0.5057],[0.1853]],[-0.8335]],[8,11.7898,[1,0.4027,[-0.4339],[0.3024]],[1,0.4027,[0.4788],[-0.6319]]],[7,0.6923,[5,2.7408,[-0.2132],[0.3402]],[1,0.4027,[-0.8549],[0.1863]]],[2,0.7211,[4,0.7423,[-0.8164],[-0.2515]],[5,2.9069,[-0.1061],[0.4741]]]],"feat_idx":[0,5,6,8,9,10,11,13,14,15],"poisson_a":0.88,"poisson_b":8.75}
# WEIGHTS-END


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


def _ols_slope(xs, ys):
    """Unweighted OLS slope of ys on xs (lists of equal length)."""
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
    ds = []
    fav_shares = []
    for g in games:
        d = g.get("daily_visits") or []
        n = len(d)
        if n == 0:
            continue
        m7 = _mean(d[-min(7, n):])
        p7 = _mean(d[:min(7, n)])
        ds.append(math.log((m7 + 10.0) / (p7 + 10.0)))
        v = g.get("visits", 0)
        if v > 0:
            fav_shares.append(g.get("favorites", 0) / float(v))
    med = _median(fav_shares)
    mad = _median([abs(x - med) for x in fav_shares]) if fav_shares else 0.0
    return {
        "D": _median(ds),
        "fav_med": med,
        "fav_mad": mad if mad > 1e-9 else 1e-9,
        "fav_prior": med,
    }


def features(g, ctx):
    """14 raw features for one game, in fixed order. No name/creator/id use."""
    d = list(g.get("daily_visits") or [])
    age = max(1, int(g.get("days_since_release", 1)))
    n = min(len(d), age)
    act = d[len(d) - n:] if n > 0 else [0]
    n = len(act)
    visits = int(g.get("visits", 0))
    fav = int(g.get("favorites", 0))

    # recent level, spike-cleaned (last 5 active days, EW decay 0.8)
    win = act[-min(5, n):]
    srt = sorted(win, reverse=True)
    m1 = srt[0] if srt else 0
    m2 = srt[1] if len(srt) > 1 else m1
    # post-peak retention (needs the peak position first)
    kpk = 0
    for i in range(1, n):
        if act[i] > act[kpk]:
            kpk = i
    peak = act[kpk] if n else 0
    if n > 1 and kpk < n - 1 and peak > 0:
        post_ret = _mean(act[kpk + 1:]) / float(peak)
    else:
        post_ret = 1.0
    if m1 > 1.5 * m2 and post_ret < 0.5 and m1 > 0:
        cap = 1.5 * m2
        win = [cap if x == m1 else x for x in win]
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

    # time-weighted log slope (recent days weighted more)
    ys = [math.log1p(x) for x in act]
    if n >= 2:
        ws = [1.0 + t for t in range(n)]
        wtot = sum(ws)
        mt = sum(w * t for w, t in zip(ws, range(n))) / wtot
        my = sum(w * y for w, y in zip(ws, ys)) / wtot
        num = sum(w * (t - mt) * (y - my) for w, t, y in zip(ws, range(n), ys))
        den = sum(w * (t - mt) ** 2 for w, t in zip(ws, range(n)))
        slope = num / den if den > 0 else 0.0
    else:
        slope = 0.0

    # acceleration: second-half slope minus first-half slope
    half = n // 2
    if half >= 2 and n - half >= 2:
        s1 = _ols_slope(list(range(half)), ys[:half])
        s2 = _ols_slope(list(range(n - half)), ys[half:])
        accel = s2 - s1
    else:
        accel = 0.0

    up_frac = 0.0
    if n >= 2:
        up_frac = sum(1 for t in range(1, n) if act[t] > act[t - 1]) / float(n - 1)

    tot = float(sum(act))
    peak_share = (peak / tot) if tot > 0 else 0.0

    # tail jump: last third vs previous third (log ratio, smoothed)
    m3 = max(1, n // 3)
    if n >= 2 * m3:
        recent = _mean(act[-m3:])
        prev = _mean(act[-2 * m3:-m3])
        tail_jump = math.log((recent + 10.0) / (prev + 10.0))
    else:
        tail_jump = 0.0

    # favorites share, snapshot-relative z (empirical-Bayes smoothed)
    fav_s = (fav + 50.0 * ctx["fav_prior"]) / (visits + 50.0) if visits >= 0 else 0.0
    fav_z = (fav_s - ctx["fav_med"]) / ctx["fav_mad"]

    peak_rec = (n - 1 - kpk) / float(max(n - 1, 1))

    # forward projection: visits + 30 days at the spike-cleaned level,
    # grown by the log slope (shrunk for short windows: a slope over 3 days
    # must not be projected 15 days out) and the macro factor phi(D)
    phi = math.exp(PHI_A + PHI_B * ctx["D"])
    horizon = min(15.0, n + 3.0)
    slope_eff = slope * n / (n + 3.0)
    proj_rate = level * math.exp(max(-0.3, min(0.3, slope_eff)) * horizon) * phi
    log_proj = math.log(visits + 30.0 * proj_rate + 1.0)

    return [
        math.log(level + 1.0),   # 0 log_level (spike-cleaned)
        growth,                   # 1 log growth, 2nd half vs 1st
        slope,                    # 2 time-weighted log slope
        accel,                    # 3 acceleration
        up_frac,                  # 4 share of up days
        peak_share,               # 5 max-day share
        post_ret,                 # 6 post-peak retention
        tail_jump,                # 7 recent tail jump (log)
        math.log(age),            # 8 log age
        fav_z,                    # 9 favorites share z (snapshot)
        math.log(max(1.0, float(g.get("avg_session_min", 1.0)))),  # 10 log session
        math.log(visits + 1.0),   # 11 log total visits
        ctx["D"],                 # 12 macro drift
        peak_rec,                 # 13 peak recency (0 = peak last day)
        log_proj,                 # 14 log forward projection
        1.0 if age >= AGE_GATE else 0.0,  # 15 old-game gate
    ]


def _tree_value(node, x):
    """Walk one serialized tree to its leaf value.
    Internal node: [feat, thr, left, right]; leaf: [val]. Feature indices
    are positions within the fitted 10-feature subset."""
    while len(node) > 1:
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node[0]


def predict(feat):
    """Calibrated breakout probability for one game's raw features.
    Gradient-boosted trees: p = sigmoid(f0 + lr * sum of tree values)
    over the fitted feature subset WEIGHTS['feat_idx']."""
    w = WEIGHTS
    x = [feat[j] for j in w["feat_idx"]]
    f = w["f0"]
    for tree in w["trees"]:
        f += w["lr"] * _tree_value(tree, x)
    if f >= 0:
        return 1.0 / (1.0 + math.exp(-f))
    e = math.exp(f)
    return e / (1.0 + e)


def rescale_to_regime(ps, D):
    """Rescale probabilities so their sum matches E[M|D] from the fitted
    Poisson regime ln(E[M]) = poisson_a + poisson_b * D."""
    w = WEIGHTS
    e = w["poisson_a"] + w["poisson_b"] * D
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
    # k = 0: 5 points iff no breakout at all.
    pmf_all = _poisson_binomial(all_p, cap)
    best_k = 0
    best_e = 5.0 * pmf_all[0]
    top_p = [p for _, p in top]
    for k in range(1, len(top) + 1):
        # rest = all eligible games except the top k (all_p is in cands order)
        rest_p = all_p[k:]
        pmf_rest = _poisson_binomial(rest_p, cap)
        # CDF of rest count for fast threshold lookups.
        cdf = [0.0] * (cap + 1)
        run = 0.0
        for j in range(cap + 1):
            run += pmf_rest[j]
            cdf[j] = run
        e_k = 0.0
        # enumerate hit/miss patterns over the top-k picks
        for mask in range(1 << k):
            prob = 1.0
            num = 0.0
            h = 0
            for i in range(k):
                if mask & (1 << i):
                    prob *= top_p[i]
                    num += W[i + 1]
                    h += 1
                else:
                    prob *= (1.0 - top_p[i])
            if prob == 0.0:
                continue
            # expected points over the rest-count distribution
            ep = 0.0
            for bar in (0.2, 0.4, 0.6):
                if num <= 0:
                    break
                # largest total m with score >= bar: W[max(k,min(m,10))] <= num/bar
                lim = num / bar
                # largest t in [k..10] with WCUM[t] <= lim (None: unreachable)
                tmax = None
                for t in range(k, 11):
                    if WCUM[t] <= lim:
                        tmax = t
                    else:
                        break
                if tmax is None:
                    continue
                # m <= tmax when tmax < 10; any m when tmax == 10
                if tmax >= 10:
                    ep += 2.0
                else:
                    need = tmax - h  # rest count must be <= need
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
    with open(in_path, "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap.get("games", [])
    ctx = snapshot_context(games)
    scored = []
    all_p = []
    for g in games:
        if int(g.get("visits", 0)) >= 25000:
            continue
        if int(g.get("days_since_release", 1)) >= AGE_GATE:
            continue  # no practice breakout is this old; never a pick
        p = predict(features(g, ctx))
        scored.append((str(g.get("id")), p))
        all_p.append(p)
    scored.sort(key=lambda t: (-t[1], t[0]))
    all_p = [p for _, p in scored]
    # regime rescale: match the snapshot's expected breakout count E[M|D]
    resc = rescale_to_regime(all_p, ctx["D"])
    scored = [(gid, p) for (gid, _), p in zip(scored, resc)]
    scored.sort(key=lambda t: (-t[1], t[0]))
    all_p = [p for _, p in scored]
    k, _e = choose_k(scored, all_p)
    if ctx["D"] < NOTHING_D and all_p and max(all_p) < NOTHING_PMAX:
        k = 0  # nothing-like week, no convincing candidate: send []
    elif k == 0 and ctx["D"] >= NEVER_EMPTY_D and scored:
        k = 1  # drift says breakouts exist; never send [] here
    picks = [gid for gid, _ in scored[:k]]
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
    os.makedirs("/output", exist_ok=True)
    run(in_path, "/output/" + cid + ".out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
