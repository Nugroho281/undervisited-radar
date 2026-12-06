#!/usr/bin/env python3
"""Undervisited Radar: rank small games likeliest to pass 100k visits in 30 days.

Model: for each eligible game (visits < 25000) the ranking score is a direct
weighted combination of the robust daily log-growth slope (median of the
day-to-day log differences), the favorites share, the average session
length, and the recent visit level. Breakouts in quiet and normal weeks are
separated from the field mainly by slope magnitude, not by a compounded
level projection, so the slope leads the score. The platform-wide drift of
daily visits identifies the week kind (quiet / normal / viral) and sets how
many picks are listed; in the weakest weeks nothing breaks out and the
answer is an empty list. Pure stdlib, deterministic.
"""
import json
import math
import os
import sys

# Tunable parameters (defaults are the shipped ones, swept on the practice
# snapshots against the official checker).
P = {
    "w_slope": 1.0,      # weight of the robust daily log-growth slope
    "w_fav": 1.5,        # weight of the favorites share
    "w_sess": 0.005,     # weight of the average session length (minutes)
    "w_level": 0.1,      # weight of log1p(recent daily-visit level)
    "drift_empty": 0.915,  # platform drift below this -> no-breakout week
    "drift_normal": 1.0,   # drift below this -> quiet week
    "drift_viral": 1.13,   # drift at/above this -> viral week
    "picks_quiet": 3,
    "picks_normal": 5,
    "picks_viral": 10,
}
_env = os.environ.get("RADAR_PARAMS")
if _env:
    try:
        P.update(json.loads(_env))
    except Exception:
        pass


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    return xs[m] if n % 2 else 0.5 * (xs[m - 1] + xs[m])


def _slope(dv):
    """Robust daily log-growth: median day-to-day log difference.

    Only consecutive pairs with both days positive contribute, so launch
    ramps (leading zeros) and one-day spikes do not dominate the estimate.
    """
    diffs = [math.log(b) - math.log(a)
             for a, b in zip(dv, dv[1:]) if a > 0 and b > 0]
    return _median(diffs) if diffs else 0.0


def rank_games(games):
    # Platform drift: median ratio of last-half to first-half daily visits
    # over games with a meaningful first half. Identifies the week kind.
    ratios = []
    for g in games:
        dv = g.get("daily_visits") or []
        if len(dv) >= 4:
            h = len(dv) // 2
            first = sum(dv[:h])
            last = sum(dv[-h:])
            if first >= 20:
                ratios.append(last / first)
    drift = _median(ratios) if ratios else 1.0

    if drift < P["drift_empty"]:
        return []

    scored = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= 25000:
            continue
        dv = g.get("daily_visits") or []
        if not dv:
            continue
        fav = (g.get("favorites", 0) / visits) if visits > 0 else 0.0
        sess = g.get("avg_session_min", 0.0)
        level = sum(dv[-3:]) / max(1, min(3, len(dv)))
        score = (P["w_slope"] * _slope(dv)
                 + P["w_fav"] * fav
                 + P["w_sess"] * sess
                 + P["w_level"] * math.log1p(level))
        scored.append((score, str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))

    if not scored:
        return []
    if drift < P["drift_normal"]:
        k = P["picks_quiet"]
    elif drift < P["drift_viral"]:
        k = P["picks_normal"]
    else:
        k = P["picks_viral"]
    return [gid for _, gid in scored[:k]]


def solve(data):
    return {"ranked": rank_games(data.get("games", []))}


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(argv[2], "w", encoding="utf-8") as f:
            json.dump(solve(data), f)
        return 0
    # Harness style: every /input/<id>.in -> /output/<id>.out
    in_dir, out_dir = "/input", "/output"
    if os.path.isdir(in_dir):
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                    data = json.load(f)
                out_name = name[:-3] + ".out"
                with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
                    json.dump(solve(data), f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
