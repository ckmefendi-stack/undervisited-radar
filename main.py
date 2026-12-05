"""Undervisited Radar v2 — gradient-boosted breakout ranker.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. The ranker scores every eligible game (visits < 25,000) with
a gradient-boosted tree model (40 depth-2 trees over 10 raw features), rescales
the probabilities to the week's expected breakout count (Poisson regime fit),
then picks the list length that maximises the expected contest points. An age
gate drops games 60+ days old, and two drift guards handle weeks where
nothing is expected to break out. Stdlib only; deterministic (no randomness,
no clock); ties break by (-probability, id).
"""

import glob
import json
import math
import os

WEIGHTS = {"f0":-3.5023,"lr":0.08,"trees":[[14,11.9777,[8,1.3863,[0.6708],[-0.8173]],[5,0.2861,[9.276],[-0.0938]]],[14,11.9777,[14,11.0127,[-0.7878],[0.7064]],[6,0.7455,[-0.7843],[4.5316]]],[14,11.0127,[9,2.4629,[-0.8603],[-0.0098]],[9,0.4169,[0.2098],[3.0347]]],[14,11.0127,[9,2.4629,[-0.8476],[-0.0092]],[6,0.7,[-0.7211],[2.0645]]],[14,11.9777,[8,1.3863,[0.6556],[-0.7724]],[5,0.2861,[2.5904],[-0.2804]]],[14,11.0127,[9,2.4629,[-0.8253],[0.0294]],[9,-0.0589,[-0.1723],[1.7484]]],[14,11.0127,[9,2.4629,[-0.8114],[0.0274]],[6,0.7,[-0.7214],[1.2926]]],[14,11.0127,[8,2.3979,[-0.1459],[-0.8412]],[9,-0.0589,[-0.2182],[1.3012]]],[14,11.0127,[9,2.4629,[-0.7846],[0.0724]],[15,0.0,[0.9697],[-0.8654]]],[14,11.9777,[8,1.3863,[0.5773],[-0.7208]],[5,0.2861,[1.4311],[-0.376]]],[14,11.0127,[9,1.4921,[-0.8089],[-0.0704]],[9,-0.0589,[-0.2807],[0.9654]]],[15,0.0,[13,0.5556,[0.6974],[-0.739]],[-0.9645]],[0,5.1139,[0,4.1454,[-0.9338],[-0.5227]],[6,0.7,[-0.7383],[0.6713]]],[15,0.0,[13,0.5556,[0.5793],[-0.7173]],[-0.9557]],[15,0.0,[13,0.5556,[0.5156],[-0.6997]],[-0.9493]],[0,6.0957,[10,2.7973,[-0.8669],[0.2041]],[6,0.7,[-0.8496],[0.7744]]],[0,5.1139,[0,4.1454,[-0.9144],[-0.4755]],[9,-0.0589,[-0.4247],[0.6255]]],[15,0.0,[13,0.7692,[0.4003],[-0.8104]],[-0.9389]],[15,0.0,[9,0.4169,[-0.3414],[0.5651]],[-0.9319]],[14,11.9777,[8,1.3863,[0.3697],[-0.6345]],[6,0.7455,[-0.785],[0.675]]],[15,0.0,[10,2.7973,[-0.1847],[0.6759]],[-0.9216]],[0,5.1139,[5,0.1136,[-0.4006],[-0.9092]],[9,-0.0589,[-0.3934],[0.4804]]],[6,0.7,[5,0.0988,[0.1887],[-0.7945]],[0,6.0957,[-0.2947],[0.5495]]],[15,0.0,[13,0.7692,[0.302],[-0.7929]],[-0.9102]],[15,0.0,[13,0.7692,[0.2745],[-0.778]],[-0.9021]],[6,0.6477,[10,3.1645,[-0.9009],[-0.1199]],[10,2.4765,[-0.3524],[0.4071]]],[15,0.0,[10,2.7973,[-0.1836],[0.525]],[-0.8921]],[14,11.9777,[8,1.3863,[0.2719],[-0.5763]],[5,0.2861,[0.5821],[-0.3635]]],[15,0.0,[9,-0.0589,[-0.3984],[0.3241]],[-0.8786]],[6,0.6477,[10,3.1645,[-0.8844],[-0.0972]],[0,6.0957,[-0.2622],[0.3882]]],[13,0.5556,[10,2.7973,[-0.1657],[0.5163]],[9,2.4629,[-0.8198],[0.097]]],[15,0.0,[13,0.7692,[0.2055],[-0.741]],[-0.8655]],[0,5.1139,[5,0.1136,[-0.1753],[-0.8902]],[9,-0.0589,[-0.356],[0.3283]]],[6,0.6477,[10,3.1645,[-0.8682],[-0.0882]],[9,-0.8514,[-0.5463],[0.2225]]],[15,0.0,[13,0.7692,[0.1824],[-0.7208]],[-0.853]],[15,0.0,[13,0.7692,[0.167],[-0.7045]],[-0.843]],[0,6.0957,[10,2.7973,[-0.7918],[0.2176]],[13,0.3846,[0.3907],[-0.5972]]],[6,0.6477,[10,3.1645,[-0.8488],[-0.0708]],[9,-0.8514,[-0.5278],[0.1943]]],[15,0.0,[13,0.7692,[0.1457],[-0.6728]],[-0.829]],[0,5.1139,[5,0.1136,[-0.06],[-0.877]],[10,2.9497,[-0.0809],[0.513]]]]}

USE_FEATURES = [0, 5, 6, 8, 9, 10, 11, 13, 14, 15]
POISSON_A = 0.88
POISSON_B = 8.75
AGE_GATE = 60
ELIGIBLE_MAX = 25000


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _ols_slope(ys):
    """Unweighted OLS slope of ys against its own index 0..len-1."""
    m = len(ys)
    if m < 2:
        return 0.0
    tbar = (m - 1) / 2.0
    ybar = sum(ys) / m
    num = 0.0
    den = 0.0
    for t, y in enumerate(ys):
        dt = t - tbar
        num += dt * (y - ybar)
        den += dt * dt
    if den == 0:
        return 0.0
    return num / den


def _weighted_slope(ys):
    """OLS slope of ys against its index, weighted 1+t for day t."""
    m = len(ys)
    if m < 2:
        return 0.0
    ws = [1.0 + t for t in range(m)]
    wsum = sum(ws)
    tbar = sum(w * t for w, t in zip(ws, range(m))) / wsum
    ybar = sum(w * y for w, y in zip(ws, ys)) / wsum
    num = 0.0
    den = 0.0
    for t, y in enumerate(ys):
        w = ws[t]
        dt = t - tbar
        num += w * dt * (y - ybar)
        den += w * dt * dt
    if den == 0:
        return 0.0
    return num / den


def _accel(logs):
    """Second-half OLS slope minus first-half OLS slope of log series."""
    n = len(logs)
    h = n // 2
    first = logs[:h]
    second = logs[h:]
    if len(first) < 2 or len(second) < 2:
        return 0.0
    return _ols_slope(second) - _ols_slope(first)


def snapshot_context(games):
    """Per-snapshot regime and favourite-share statistics over ALL games."""
    drifts = []
    shares = []
    for g in games:
        daily = g["daily_visits"]
        m7 = sum(daily[-7:]) / len(daily[-7:])
        p7 = sum(daily[:7]) / len(daily[:7])
        drifts.append(math.log((m7 + 10.0) / (p7 + 10.0)))
        v = g["visits"]
        if v > 0:
            shares.append(g["favorites"] / v)
    drift = _median(drifts)
    fav_med = _median(shares)
    devs = [abs(s - fav_med) for s in shares]
    fav_mad = _median(devs)
    if fav_mad < 1e-9:
        fav_mad = 1e-9
    return {
        "D": drift,
        "fav_med": fav_med,
        "fav_mad": fav_mad,
        "fav_prior": fav_med,
    }


def game_features(game, ctx):
    """16 raw features for one game, in the fixed order of the spec."""
    daily = game["daily_visits"]
    age = max(1, game["days_since_release"])
    n = min(len(daily), age)
    act = daily[len(daily) - n:] if n > 0 else []
    visits = game["visits"]
    fav = game["favorites"]
    drift = ctx["D"]

    # --- spike-cleaned level over the last 5 active days ---
    win = act[-5:]
    m1 = max(win) if win else 0
    m2 = 0
    if len(win) >= 2:
        m2 = sorted(win, reverse=True)[1]
    peak = 0
    kpk = 0
    if act:
        peak = max(act)
        kpk = act.index(peak)
    if n <= 1 or peak == 0 or kpk >= n - 1:
        post_ret = 1.0
    else:
        after = act[kpk + 1:]
        post_ret = (sum(after) / len(after)) / peak
    if m1 > 1.5 * m2 and post_ret < 0.5 and m1 > 0:
        cap = 1.5 * m2
        win = [cap if x == m1 else x for x in win]
    wlen = len(win)
    if wlen == 0:
        level = 0.0
    else:
        num = 0.0
        den = 0.0
        for i, x in enumerate(win):
            w = 0.8 ** (wlen - 1 - i)
            num += w * x
            den += w
        level = num / den

    # --- growth, slope, acceleration over the active window ---
    if act:
        m7 = sum(act[-7:]) / len(act[-7:])
        p7 = sum(act[:7]) / len(act[:7])
    else:
        m7 = 0.0
        p7 = 0.0
    growth = math.log((m7 + 10.0) / (p7 + 10.0))
    logs = [math.log(1.0 + x) for x in act]
    slope = _weighted_slope(logs)
    accel = _accel(logs)
    if n < 2:
        up_frac = 0.0
    else:
        up = sum(1 for t in range(1, n) if act[t] > act[t - 1])
        up_frac = up / (n - 1)
    total = sum(act)
    peak_share = (peak / total) if total > 0 else 0.0
    m3 = max(1, n // 3)
    if n >= 2 * m3:
        last = act[-m3:]
        prev = act[-2 * m3:-m3]
        tail_jump = math.log(
            (sum(last) / len(last) + 10.0) / (sum(prev) / len(prev) + 10.0)
        )
    else:
        tail_jump = 0.0

    # --- favourites, recency, forward projection ---
    fav_z = (
        ((fav + 50.0 * ctx["fav_prior"]) / (visits + 50.0)) - ctx["fav_med"]
    ) / ctx["fav_mad"]
    peak_rec = (n - 1 - kpk) / max(n - 1, 1)
    phi = math.exp(0.925 + 1.610 * drift)
    horizon = min(15, n + 3)
    slope_eff = slope * n / (n + 3)
    se = _clamp(slope_eff, -0.3, 0.3)
    proj_rate = level * math.exp(se * horizon) * phi
    log_proj = math.log(visits + 30.0 * proj_rate + 1.0)
    is_old = 1.0 if age >= 60 else 0.0

    return [
        math.log(level + 1.0),              # 0 log_level
        growth,                              # 1 growth
        slope,                               # 2 slope
        accel,                               # 3 accel
        up_frac,                             # 4 up_frac
        peak_share,                          # 5 peak_share
        post_ret,                            # 6 post_ret
        tail_jump,                           # 7 tail_jump
        math.log(age),                       # 8 log_age
        fav_z,                               # 9 fav_z
        math.log(max(1, game["avg_session_min"])),  # 10 log_sess
        math.log(visits + 1.0),             # 11 log_visits
        drift,                               # 12 D
        peak_rec,                            # 13 peak_rec
        log_proj,                            # 14 log_proj
        is_old,                              # 15 is_old
    ]


def _tree_value(tree, feats):
    """Walk one depth-2 tree; internal node [feat, thr, left, right], leaf [val]."""
    node = tree
    while len(node) == 4:
        feat, thr, left, right = node
        if feats[feat] <= thr:
            node = left
        else:
            node = right
    return node[0]


def predict_proba(feats, weights):
    """GBT probability: sigmoid(f0 + lr * sum of tree values).

    Falls back to the forward projection alone when no trees are fitted:
    log_proj (feature 14) is ln(visits + 30 * projected rate + 1), so a
    breakout (100,000 visits) sits near ln(100000) = 11.5; the gentle
    logistic around that point keeps the program ranking sensibly even
    with an empty weights table instead of crashing.
    """
    trees = weights.get("trees") if isinstance(weights, dict) else None
    if not trees:
        return _sigmoid((feats[14] - 11.5) * 1.5)
    total = 0.0
    for tree in trees:
        total += _tree_value(tree, feats)
    return _sigmoid(weights["f0"] + weights["lr"] * total)


def rescale_probs(probs, drift):
    """Rescale all eligible probabilities to the regime's expected count."""
    e = _clamp(POISSON_A + POISSON_B * drift, -20.0, 20.0)
    target = math.exp(e)
    s = sum(probs)
    if s <= 0:
        return list(probs)
    factor = target / s
    return [min(0.95, p * factor) for p in probs]


# Contest score weights: rank i earns 1/log2(i+1); WCUM[k] sums the first k.
W = [0.0] + [1.0 / math.log2(i + 1) for i in range(1, 11)]
WCUM = [0.0]
for _i in range(1, 11):
    WCUM.append(WCUM[-1] + W[_i])
BARS = (0.2, 0.4, 0.6)


def _poisson_binomial_cdf(probs, cap=60):
    """cdf[x] = P(M <= x) for a Poisson-binomial count M over probs."""
    dist = [1.0] + [0.0] * cap
    hi = 0
    for p in probs:
        top = min(cap, hi + 1)
        for m in range(top, 0, -1):
            dist[m] = dist[m] * (1.0 - p) + dist[m - 1] * p
        dist[0] = dist[0] * (1.0 - p)
        hi = top
    cdf = []
    run = 0.0
    for m in range(cap + 1):
        run += dist[m]
        cdf.append(run)
    return cdf


def _expected_for_k(k, topk_probs, cdf):
    """Expected contest points (sum over 3 bars x 2 pts) for a fixed k."""
    total = 0.0
    npat = 1 << k
    for mask in range(npat):
        prob = 1.0
        earned = 0.0
        h = 0
        for i in range(k):
            if mask & (1 << i):
                prob *= topk_probs[i]
                earned += W[i + 1]
                h += 1
            else:
                prob *= 1.0 - topk_probs[i]
        if prob == 0.0 or earned <= 0.0:
            continue
        pts = 0.0
        for bar in BARS:
            limit = earned / bar
            tmax = -1
            for t in range(10, k - 1, -1):
                if WCUM[t] <= limit:
                    tmax = t
                    break
            if tmax < 0:
                continue
            if tmax >= 10:
                pts += 2.0
            else:
                need = tmax - h
                if need < 0:
                    continue
                if need > 60:
                    need = 60
                pts += 2.0 * cdf[need]
        total += prob * pts
    return total


def choose_k(elig, cands, drift):
    """Pick the list length (0..10) with the highest expected contest points.

    elig: [(prob, id)] for every eligible game. cands: [(prob, id)] for the
    age-gated candidates, sorted by (-prob, id). Ties go to the smaller k.
    """
    p_none = 1.0
    for p, _ in elig:
        p_none *= 1.0 - p
    best_k = 0
    best_val = 5.0 * p_none
    cand_probs = [p for p, _ in cands]
    for k in range(1, 11):
        if k > len(cands):
            break
        topk_ids = set(gid for _, gid in cands[:k])
        outside = [p for p, gid in elig if gid not in topk_ids]
        cdf = _poisson_binomial_cdf(outside, 60)
        val = _expected_for_k(k, cand_probs[:k], cdf)
        if val > best_val:
            best_val = val
            best_k = k
    return best_k


def rank_snapshot(snapshot, weights):
    """Rank one snapshot: returns the list of game ids to submit."""
    games = snapshot["games"]
    ctx = snapshot_context(games)
    drift = ctx["D"]
    raw = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        feats = game_features(g, ctx)
        p = predict_proba(feats, weights)
        age = max(1, g["days_since_release"])
        raw.append((p, g["id"], age))
    if not raw:
        return []
    scaled = rescale_probs([p for p, _, _ in raw], drift)
    elig = [(scaled[i], raw[i][1]) for i in range(len(raw))]
    cands = [(scaled[i], raw[i][1]) for i in range(len(raw)) if raw[i][2] < AGE_GATE]
    cands.sort(key=lambda c: (-c[0], c[1]))
    max_prob = max((p for p, _ in cands), default=0.0)
    k = choose_k(elig, cands, drift)
    # Zero-week guards: empty list in a dead week, never empty in a live one.
    if drift < -0.05 and max_prob < 0.5:
        k = 0
    if k == 0 and drift >= -0.04 and cands:
        k = 1
    if k > len(cands):
        k = len(cands)
    return [gid for _, gid in cands[:k]]


def main():
    ins = sorted(glob.glob("/input/*.in"))
    if not ins:
        return
    in_path = ins[0]
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank_snapshot(snapshot, WEIGHTS)
    base = os.path.basename(in_path)
    stem = base[:-3] if base.endswith(".in") else base
    os.makedirs("/output", exist_ok=True)
    out_path = os.path.join("/output", stem + ".out")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
