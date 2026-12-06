#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date", "games": [...]}) and writes a ranked
shortlist of at most 10 eligible game ids (visits < 25000) most likely to
pass 100,000 visits within the following 30 days.

Method (fitted on the 12 public practice snapshots, leave-one-week-out
validated): per game, features capture steady vs spiky growth (median daily
log-growth, fraction of up days, post-peak level, residual noise around the
log trend), level (last-3-day mean, mean over non-zero days), staying power
(favorites share, session length), age and launch shape. Features are
z-scored within the snapshot, then scored by an ensemble: 70% a ridge model
of log((30-day gain + 1) / visits still needed to reach 100k) and 30% a
logistic model of P(breakout); games are ranked by the averaged rank. The
week type is read from platform drift (median last-7/first-7 daily visits
of established games): a no-breakout week outputs an empty list, and the
list length follows the expected breakout count (quiet 3, normal 5,
viral 10). Games 60+ days old never broke out in practice, so they are
excluded. Pure stdlib, offline, deterministic.
"""

import json
import math
import os
import statistics
import sys

FEATS = ['med_diff', 'frac_up', 'p25_diff', 'postmax', 'log_last3', 'fav', 'sess', 'log_age', 'slope', 'resid_sd', 'log_g7', 'lead0', 'log_nz_mean', 'nnz', 'is_launch', 'spike_ratio']
RIDGE_MU = [0.000000, -0.000000, -0.000000, -0.000000, -0.000000, 0.000000, 0.000000, 0.000000, -0.000000, -0.000000, -0.000000, -0.000000, 0.000000, -0.000000, -0.000000, -0.000000]
RIDGE_SD = [1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000]
RIDGE_W = [0.179025, 0.020189, 0.044500, 0.403127, 0.652295, 0.056313, 0.098740, 0.019453, 0.116207, -0.288732, 0.079918, -0.045382, 0.559463, 0.045382, 0.189104, -0.163239]
RIDGE_B = -2.746015
LOG_MU = [0.044079, 0.043283, 0.035183, 0.029337, 0.040503, 0.027489, 0.063674, 0.027844, -0.025831, -0.044026, -0.020865, -0.044203, 0.028449, 0.044203, -0.033257, -0.033960]
LOG_SD = [1.004570, 1.003802, 0.971247, 1.029096, 0.985603, 0.993995, 1.026020, 0.995850, 0.970676, 0.977452, 0.968403, 0.982638, 0.966516, 0.982638, 0.969892, 0.927921]
LOG_W = [0.633188, -0.384537, 0.227808, 0.482571, 0.791408, 0.500147, 0.117101, 0.243729, 0.151569, -0.814401, 0.445823, -0.064825, 0.628078, 0.064825, 0.516281, -0.178709]
LOG_B = -3.214062
ENS_W = 0.7
LENGTHS = {"quiet": 3, "normal": 5, "viral": 10}


def slog(d):
    n = len(d)
    xs = list(range(n))
    ys = [math.log(v + 1) for v in d]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


def feats(g):
    d = g["daily_visits"]
    n = len(d)
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    ys = [math.log(v + 1) for v in d]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
    resid = [y - (my + sl * (x - mx)) for x, y in zip(xs, ys)]
    resid_sd = statistics.pstdev(resid) if len(resid) > 1 else 0.0
    diffs = [math.log(d[t]) - math.log(d[t - 1])
             for t in range(1, n) if d[t - 1] > 0 and d[t] > 0]
    frac_up = sum(1 for x in diffs if x > 0) / max(len(diffs), 1)
    med_diff = statistics.median(diffs) if diffs else 0.0
    srt = sorted(diffs)
    p25_diff = srt[len(srt) // 4] if srt else 0.0
    mp = d.index(max(d))
    if mp < n - 1:
        post = sum(d[mp + 1:]) / max(n - mp - 1, 1)
        postmax = post / max(max(d), 1)
    else:
        postmax = 1.0
    lead0 = 0
    for v in d:
        if v == 0:
            lead0 += 1
        else:
            break
    early_max = max(d[:11]) if n > 11 else max(d)
    nz = [v for v in d if v > 0]
    nz_mean = sum(nz) / len(nz) if nz else 0.0
    pre = d[:-1]
    spike_ratio = d[-1] / max(statistics.median(pre), 1) if pre else 1.0
    return {
        "id": g["id"], "age": g["days_since_release"],
        "slope": sl, "slope7": slog(d[-7:]),
        "log_last3": math.log(last3 + 1), "log_last7": math.log(last7 + 1),
        "log_g7": math.log((last7 + 5) / (first7 + 5)),
        "fav": g["favorites"] / max(g["visits"], 1),
        "sess": g["avg_session_min"], "log_age": math.log(g["days_since_release"]),
        "log_visits": math.log(g["visits"] + 1),
        "resid_sd": resid_sd, "frac_up": frac_up, "med_diff": med_diff,
        "p25_diff": p25_diff, "postmax": postmax, "lead0": lead0,
        "recency": 1.0 if mp >= 12 else (0.5 if mp >= 10 else 0.0),
        "fade": math.log((early_max + 1) / (last3 + 1)),
        "nnz": len(nz), "log_nz_mean": math.log(nz_mean + 1),
        "is_launch": 1.0 if len(nz) <= 4 else 0.0,
        "spike_ratio": spike_ratio,
    }


def week_type(games):
    def drift(gs):
        return statistics.median(
            [sum(g["daily_visits"][-7:]) / max(sum(g["daily_visits"][:7]), 1)
             for g in gs])
    est = [g for g in games if g["visits"] >= 25000] or games
    de = drift(est)
    dm = drift(games)
    if de < 0.89 or dm < 0.94:
        return "none"
    if de < 0.985:
        return "quiet"
    if de < 1.11:
        return "normal"
    return "viral"


def lin(mu, sd, w, b, row):
    z = b
    for j, v in enumerate(row):
        z += w[j] * (v - mu[j]) / sd[j]
    return z


def rank(snap):
    games = snap["games"]
    wt = week_type(games)
    if wt == "none":
        return []
    cands = [feats(g) for g in games
             if g["visits"] < 25000 and g["days_since_release"] < 60]
    if not cands:
        return []
    cands.sort(key=lambda f: f["id"])
    mu = {k: sum(f[k] for f in cands) / len(cands) for k in FEATS}
    sd = {k: statistics.pstdev([f[k] for f in cands]) or 1.0 for k in FEATS}
    ridge = {}
    logi = {}
    for f in cands:
        row = [(f[k] - mu[k]) / sd[k] for k in FEATS]
        ridge[f["id"]] = lin(RIDGE_MU, RIDGE_SD, RIDGE_W, RIDGE_B, row)
        z = lin(LOG_MU, LOG_SD, LOG_W, LOG_B, row)
        logi[f["id"]] = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    rr = {g: i for i, g in enumerate(sorted(ridge, key=lambda g: (-ridge[g], g)))}
    rl = {g: i for i, g in enumerate(sorted(logi, key=lambda g: (-logi[g], g)))}
    order = sorted(ridge, key=lambda g: (ENS_W * rr[g] + (1.0 - ENS_W) * rl[g], g))
    return order[:LENGTHS[wt]]


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1], None
    inp = "/input"
    if os.path.isdir(inp):
        names = sorted(n for n in os.listdir(inp) if n.endswith(".in"))
        if names:
            return os.path.join(inp, names[0]), os.path.join(
                "/output", names[0][:-3] + ".out")
    data = sys.stdin.read()
    return None, data


def main():
    path, out_or_data = find_input()
    if path is None:
        snap = json.loads(out_or_data)
        out_path = None
    else:
        with open(path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        out_path = None
        if len(sys.argv) > 2:
            out_path = sys.argv[2]
        elif out_or_data:
            out_path = out_or_data
    picks = rank(snap)
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
