"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads the single *.in snapshot from $MAKEFUN_INPUT_DIR (else /input) and
writes $MAKEFUN_OUTPUT_DIR/<id>.out (else /output/<id>.out) with
{"ranked": [game ids, likeliest first, at most 10]}.

Method, fitted on the kit's 12 practice snapshots (their 30-day outcomes):
each game's daily series is first cleaned of lone spikes (a day >= 4x the
previous day, previous day > 0, value >= 200, cuts the series there -- a
spike fades within days and must not read as growth), then a log-linear
growth slope is fitted and shrunk toward a prior mean by its standard
error (a 2-day launch's "slope" is mostly noise; a 14-day slope is trusted).
A log-normal model of the game's visits over the next 30 days, fitted by
least squares on log future visits, turns the features into a breakout
probability: P(visits + future >= 100,000). Games are ranked by that
probability. A snapshot whose platform-wide daily totals are flat or
falling (last 3 days / first 3 days < 1.08) is a week where nothing broke
out, so the answer is the empty list. In a quiet week (expected breakouts
<= 3) the list is trimmed to that many picks, because extra wrong picks
dilute the score when few games break out.

Standard library only, deterministic, no network.
"""

import json
import math
import os

# Fitted on the 12 practice snapshots: log(future 30-day visits) =
# BETA . [1, log(level), slope, recent_slope, fav*10, session/10,
#         log(days_since_release), log(nonzero days),
#         log(level) if <= 4 nonzero days else 0, 1 if <= 4 nonzero days
#         else 0], residual sigma. The last two terms discount a high level
# from a launch only a few days old: its first days are often a launch
# spike, so the level is worth less than the same level from a game with
# two weeks of history.
BETA = [3.0106553755107557, 0.9998620002615815, 8.782202838945127,
        -0.6312116497923381, 0.16812547318569093, 0.10249593404944993,
        0.012171613051684465, 0.0537585955250781, -0.18841598509410776,
        0.8773268517945962]
SIGMA = 0.5988755677641174

BREAKOUT_BAR = 100000
ELIGIBLE_BELOW = 25000
EMPTY_RATIO = 1.08
PICK_THRESHOLD = 0.2
QUIET_EXPECTED = 3.0
MAX_PICKS = 10

# Slope shrinkage: daily log-noise and prior spread of true slopes.
S_NOISE = 0.30
TAU = 0.12
PRIOR_SLOPE = 0.05


def truncate_spike(daily):
    """Cut a series at a lone-spike onset: a day >= 4x the previous day
    (previous day > 0) and >= 200 visits. Days from the onset on are the
    spike fading, not growth."""
    for i in range(1, len(daily)):
        if daily[i - 1] > 0 and daily[i] >= 4 * daily[i - 1] and daily[i] >= 200:
            return daily[:i]
    return list(daily)


def _ols_slope(xs, ys):
    if len(xs) < 2:
        return 0.0, 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, sxx


def _shrink(slope, sxx):
    """Shrink a log-slope estimate toward the prior mean by its standard
    error: short histories are mostly noise, long ones are trusted."""
    if sxx <= 0:
        return PRIOR_SLOPE
    se2 = S_NOISE * S_NOISE / sxx
    w = TAU * TAU / (TAU * TAU + se2)
    return w * slope + (1.0 - w) * PRIOR_SLOPE


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_probability(game):
    daily = truncate_spike(game["daily_visits"])
    nz = [(i, v) for i, v in enumerate(daily) if v > 0]
    if not nz:
        return 0.0
    level = sum(v for _, v in nz[-3:]) / len(nz[-3:])
    slope, sxx = _ols_slope([i for i, _ in nz],
                            [math.log(v) for _, v in nz])
    slope = _shrink(slope, sxx)
    rslope, sxx5 = _ols_slope([i for i, _ in nz[-5:]],
                              [math.log(v) for _, v in nz[-5:]])
    rslope = _shrink(rslope, sxx5)
    visits = game["visits"]
    log_level = math.log(max(1.0, level))
    short = 1.0 if len(nz) <= 4 else 0.0
    x = [1.0, log_level, slope, rslope,
         game["favorites"] / max(1, visits) * 10.0,
         game.get("avg_session_min", 13.0) / 10.0,
         math.log(max(1, game["days_since_release"])),
         math.log(max(1, len(nz))),
         log_level * short, short]
    mu = sum(b * v for b, v in zip(BETA, x))
    need = BREAKOUT_BAR - visits
    if need <= 0:
        return 1.0
    return 1.0 - _norm_cdf((math.log(need) - mu) / SIGMA)


def platform_ratio(games):
    n = min(len(g["daily_visits"]) for g in games)
    totals = [0] * n
    for g in games:
        for i in range(n):
            totals[i] += g["daily_visits"][i]
    return sum(totals[-3:]) / max(1, sum(totals[:3]))


def rank(snapshot):
    games = snapshot["games"]
    if platform_ratio(games) < EMPTY_RATIO:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            continue
        scored.append((breakout_probability(g), g["id"]))
    scored.sort(reverse=True)
    expected = sum(p for p, _ in scored)
    picks = [gid for p, gid in scored if p >= PICK_THRESHOLD][:MAX_PICKS]
    if expected <= QUIET_EXPECTED:
        picks = picks[:max(2, int(round(expected)))]
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in input dir")
    stem = names[0][:-3]
    with open(os.path.join(in_dir, names[0]), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w",
              encoding="utf-8") as fh:
        json.dump({"ranked": rank(snapshot)}, fh)


if __name__ == "__main__":
    main()
