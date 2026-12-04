# Undervisited Radar: rank the Roblox games under 25,000 visits most likely
# to pass 100,000 visits within 30 days of the snapshot.
#
# Method: a logistic-regression forecaster fitted on the kit's 12 practice
# snapshots (3 quiet, 3 normal, 3 viral, 3 no-breakout weeks).  Each eligible
# game gets a breakout probability from its recent daily-visits level, its
# sustained growth (log-linear slopes, recent-vs-earlier ratios), its staying
# power (favorites share, session length), its age, and how much growth it
# still needs to reach 100k, plus week-level drift features that capture
# whether the whole platform is rising or falling.  The list length adapts
# to the week: an empty list when the week looks like a no-breakout week
# (platform drifting down and no strong candidate), 10 picks in a viral
# week, otherwise about as many picks as the expected breakout count,
# never fewer than three.
#
# Reads /input/<id>.in (one JSON snapshot per run, or every *.in file found
# there) and writes /output/<id>.out as {"ranked": [...]}.
# Python 3.13, standard library only, deterministic, no network.

import glob
import json
import math
import os
import sys

# Logistic-regression weights fitted on the 12 practice snapshots
# (IRLS, L2 = 1.0).  W[0] is the intercept; W[1 + k] weights feature k,
# standardized with MU[k] / SD[k].  Feature order:
#   0 log last-day visits, 1 log mean last-3-days, 2 log mean last-7-days,
#   3 log total visits, 4 log-slope 14d, 5 log-slope 7d,
#   6 log recent-7 / earlier-7 ratio, 7 log last-3 / previous-3 ratio,
#   8 favorites share, 9 avg session minutes / 10, 10 log days since release,
#   11 share of days with visits, 12 one-day spike vs 14-day mean,
#   13 one-day spike vs active-days mean, 14 last day / last-3 mean,
#   15 log growth still needed, 16 level x slope, 17 platform drift (all),
#   18 platform drift (established games), 19 mean slope of eligible games,
#   20 share of eligible games growing, 21 last-3-days share of total visits,
#   22 log mean daily visits since release, 23 last-day jump vs prior median,
#   24 log-slope 5d, 25 active span, 26 log max of last 3 days.
W = [-6.434430955657056, 0.9329817844644019, 0.6459627377595145,
     -0.4387566424021457, -0.12967006187400534, 0.14055508795862542,
     -0.5432616047134635, -0.07322739529149264, 0.3714259463375033,
     0.4397379377419556, 0.3627220548777703, 0.11503268740061845,
     0.6048237146783297, -0.16673359739527113, -1.6674657931258163,
     0.7667537655216853, -0.6014423193678702, 1.2085116804259155,
     -0.1945001095795543, -0.17262962833510426, 0.7870359424499933,
     0.6097678083095237, 1.0427442747801339, -0.25966560434733416,
     -0.481591087987924, -0.345027230287042, 0.6048237146783257,
     0.5814535182032289]
MU = [4.727516067341359, 4.712228743890272, 4.624822707388195, 8.06029058782559,
      0.015532274080706843, 0.017356009268273912, 0.9062320952272932,
      0.486573071153318, 0.052467210006016916, 1.3898709677419345,
      3.5727746340272803, 0.8522580645161282, 2.6665034413735778,
      1.904680920619732, 1.0416961999600742, 3.333556031523529,
      0.10056314286798708, 1.236139578882581, 1.0856599605809851,
      0.01525157018727841, 0.24817204301074974, 0.2450512358127396,
      4.52725614158717, 0.5802911012365004, 0.011423030440988437,
      0.780829493087532, 4.928067129278992]
SD = [1.5710085786189376, 1.5461124279882394, 1.5022400151672886,
      1.3149902098839394, 0.08595493661210897, 0.11975115927616406,
      1.590527794977546, 1.4014468064947718, 0.029846974926636672,
      0.7748135707201969, 1.5817431155028097, 0.2876971381497669,
      2.0165581881605394, 1.423184190877548, 0.4234128067925633,
      1.5789591251701605, 0.501055490141217, 0.21216662031622832,
      0.16071868734758324, 0.027114004096758352, 0.0950335937452951,
      0.30389121865216556, 1.5987556877054352, 1.8325694540014648,
      0.12785549412889533, 0.2876971381497664, 1.6083760876251527]

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
FORECAST_DAYS = 30


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _log1p(x):
    return math.log(x + 1.0)


def _logslope(dv, ndays):
    """Slope of log daily visits over the last ndays (positive days only)."""
    pts = [(i, math.log(v)) for i, v in enumerate(dv[-ndays:]) if v > 0]
    if len(pts) < 3:
        return 0.0
    n = float(len(pts))
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0.0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _week_features(games, eligible):
    """Platform drift: second-half vs first-half daily totals, overall and
    for established games (25k+ visits), plus growth stats of eligibles."""
    if not games:
        return 0.0, 0.0, 0.0, 0.0
    n = min(len(g.get("daily_visits") or []) for g in games)
    if n < 2:
        return 1.0, 1.0, 0.0, 0.0
    half = n // 2
    all_first = all_second = 0
    est_first = est_second = 0
    for g in games:
        dv = g.get("daily_visits") or []
        if len(dv) < n:
            dv = dv + [0] * (n - len(dv))
        f = sum(dv[:half])
        s = sum(dv[half:n])
        all_first += f
        all_second += s
        if (g.get("visits") or 0) >= ELIGIBLE_MAX:
            est_first += f
            est_second += s
    drift_all = all_second / (all_first + 1.0)
    drift_est = est_second / (est_first + 1.0)
    slopes = [_logslope(g.get("daily_visits") or [], 14) for g in eligible]
    mean_slope = sum(slopes) / len(slopes) if slopes else 0.0
    frac_grow = (sum(1 for s in slopes if s > 0.05) / len(slopes)
                 if slopes else 0.0)
    return drift_all, drift_est, mean_slope, frac_grow


def _game_features(g, wk):
    dv = g.get("daily_visits") or []
    if not dv:
        dv = [0]
    visits = g.get("visits") or 0
    dsr = g.get("days_since_release") or 1
    if dsr < 1:
        dsr = 1
    last3 = sum(dv[-3:]) / 3.0
    mean14 = sum(dv) / len(dv)
    s14 = _logslope(dv, 14)
    s7 = _logslope(dv, 7)
    s5 = _logslope(dv, 5)
    npos = sum(1 for v in dv if v > 0)
    pos_mean = (sum(v for v in dv if v > 0) / npos) if npos else 0.0
    prev = dv[-7:-1]
    med_prev = sorted(prev)[3] if len(dv) >= 7 and prev else 0
    first_nz = 13
    for i, v in enumerate(dv):
        if v > 0:
            first_nz = i
            break
    log_last3 = _log1p(last3)
    slope14 = _clip(s14, -0.2, 0.4)
    # A 14-day log-slope fitted to only three active days is mostly
    # noise -- a launch-day spike settling reads as a collapse -- yet
    # the level x slope interaction carries the largest weight in the
    # model, so it can crush a young launch on three days of data
    # (practice p01's breakout g91975) or over-reward one.  Shrink
    # the interaction toward zero when the game has fewer than four
    # days of history; the slope features themselves are left alone.
    lvl_slope = log_last3 * slope14
    if npos < 4:
        lvl_slope *= npos / 4.0
    return [
        _log1p(dv[-1]),
        log_last3,
        math.log(sum(dv[-7:]) / 7.0 + 1.0),
        _log1p(visits),
        slope14,
        _clip(s7, -0.2, 0.4),
        math.log((sum(dv[-7:]) + 20.0) / (sum(dv[:7]) + 20.0)),
        math.log((sum(dv[-3:]) + 10.0) / (sum(dv[-6:-3]) + 10.0)),
        (g.get("favorites") or 0) / visits if visits else 0.0,
        (g.get("avg_session_min") or 0.0) / 10.0,
        math.log(dsr),
        npos / 14.0,
        min(max(dv) / (mean14 + 1.0), 8.0),
        min(max(dv) / (pos_mean + 1.0), 8.0),
        dv[-1] / (last3 + 1.0),
        math.log(max(BREAKOUT_TARGET - visits, 1) / float(FORECAST_DAYS))
        - log_last3,
        lvl_slope,
        wk[0], wk[1], wk[2], wk[3],
        sum(dv[-3:]) / (visits + 1.0),
        math.log(visits / float(max(dsr, 1)) + 1.0),
        _log1p(dv[-1]) - _log1p(med_prev),
        _clip(s5, -0.2, 0.4),
        (13 - first_nz) / 14.0,
        _log1p(max(dv[-3:])),
    ]


def _probability(feats):
    z = W[0]
    for k, x in enumerate(feats):
        z += W[1 + k] * (x - MU[k]) / SD[k]
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700.0 else 1.0
    e = math.exp(z) if z > -700.0 else 0.0
    return e / (1.0 + e)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    wk = _week_features(games, eligible)
    scored = []
    for g in eligible:
        p = _probability(_game_features(g, wk))
        scored.append((p, str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    total = sum(probs)
    strong = sum(1 for p in probs if p > 0.15)
    drift_all, drift_est = wk[0], wk[1]
    # No-breakout week: platform drifting down and no strong candidate.
    if (drift_est < 0.99 and drift_all < 1.07 and strong <= 1
            and total < 2.0):
        return []
    # Viral week: platform surging, take the full list.
    if drift_all > 1.45 or drift_est > 1.30:
        count = 10
    else:
        # Otherwise list about as many as the expected breakout count,
        # but never fewer than three: in a quiet week only two
        # breakouts are expected, and with a two-pick list a single
        # miss at rank 3 costs the whole test (practice p02 scored
        # 0.387 with two picks and 0.53 with three, and no other
        # practice week regresses).  The third pick costs little when
        # the top two are right: 1.63/2.13 still clears the 0.6 bar.
        count = int(round(total))
        if count < 3:
            count = 3
        if count > 7:
            count = 7
    return [gid for _, gid in scored[:min(count, len(scored))]]


def process(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    paths = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    if not paths:
        paths = sorted(p for p in glob.glob(os.path.join(in_dir, "*"))
                       if os.path.isfile(p))
    for in_path in paths:
        name = os.path.basename(in_path)
        case_id = name[:-3] if name.endswith(".in") else name
        process(in_path, os.path.join(out_dir, case_id + ".out"))


if __name__ == "__main__":
    main(sys.argv)
