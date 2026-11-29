"""Vibration Trend Classification and Onset Estimation.

Reads an irregularly sampled vibration series (JSON: timestamps, values)
and writes {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3 standard library, deterministic, no
network, no randomness.

Method, in log space (values are positive amplitudes, changes are
multiplicative):
  1. Floor detection: inactive periods log very low floor readings.  The
     low cluster is separated from the active readings by a large gap in
     the sorted log values.  Gaps are tried largest-first; a gap counts as
     a floor split only when the low group is much lower than the high
     group and is either extremely low or recurs after the high group has
     started (a step's pre-group never recurs, so a step is not mistaken
     for a floor).
  2. Glitch removal: an isolated reading far from the median of its
     neighbours and far from both adjacent readings is a sensor glitch.
     Glitches still count as active readings for the data rules, they are
     only excluded from level estimation.
  3. Transient removal: a short run (<=5 readings) raised clearly above
     the level before and after it, which then returns, is a restart
     transient.  A spike is longer or taller, a step never returns.
  4. Rules A/B: fewer than 15 active readings, or an active span under 14
     days, is insufficient_data.
  5. A spike is a peak well above the early baseline that falls back
     toward it by the end, with several clearly elevated readings near
     the peak and recovered readings after it.
  6. Otherwise the first sustained departure from the early baseline is
     found on a rolling-median series.  A brief bump that does not persist
     is skipped and the scan continues.  A sustained departure must meet
     the confirmation counts (6+ readings before onset spanning 10+ days,
     7+ at/after onset spanning 14+ days) or it is insufficient_data
     (rule C: a late-only departure with 2-5 elevated readings).
  7. Step vs rise: how many readings the level takes to go from 25% to
     75% of the total rise.  A step jumps between adjacent readings (a
     gap does not make it a rise); a short ramp is few readings over few
     days; a rise climbs through intermediate levels for many readings.
  8. Onset: the midpoint between the last baseline-consistent reading and
     the first clearly elevated reading (the reference onsets are exactly
     such midpoints).  The crossing threshold adapts to the early
     variability so daily/weekly cycles do not trigger it early.
"""

import glob
import json
import math
import os
import statistics
import sys

LOG = math.log
CHANGE = 0.15  # log threshold for a significant level change


def median(xs):
    return statistics.median(xs)


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    i = (len(s) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def detect_floor(ts, vs):
    """Indices judged inactive floor readings (low cluster, large log gap)."""
    n = len(vs)
    if n < 4:
        return set()
    order = sorted(range(n), key=lambda i: vs[i])
    logs = [LOG(vs[i]) for i in order]
    gaps = []
    for i in range(n - 1):
        gaps.append((logs[i + 1] - logs[i], i))
    gaps.sort(reverse=True)
    min_upper = max(3, int(0.05 * n))
    for gap, i in gaps:
        if gap < LOG(1.5):
            break
        low_idx = order[:i + 1]
        high_idx = order[i + 1:]
        if len(high_idx) < min_upper:
            continue
        low_med = median([vs[j] for j in low_idx])
        high_med = median([vs[j] for j in high_idx])
        if low_med >= 0.35 * high_med:
            continue
        if low_med < 0.2 * high_med:
            return set(low_idx)
        t_first_high = min(ts[j] for j in high_idx)
        later = sum(1 for j in low_idx if ts[j] > t_first_high)
        if later >= 3 or later >= 0.2 * len(low_idx):
            return set(low_idx)
    return set()


def remove_glitches(ts, ys):
    """Isolated glitches: far from the neighbour median and far from both
    adjacent readings, so a short spike's readings protect each other."""
    n = len(ys)
    bad = set()
    if n < 5:
        return bad
    for i in range(n):
        neigh = [ys[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        if len(neigh) < 2:
            continue
        if abs(ys[i] - median(neigh)) <= 0.8:
            continue
        adj = []
        if i - 1 >= 0:
            adj.append(abs(ys[i] - ys[i - 1]))
        if i + 1 < n:
            adj.append(abs(ys[i] - ys[i + 1]))
        if adj and min(adj) > 0.8:
            bad.add(i)
    return bad


def remove_transients(ct, cy):
    """Short elevated runs (<=5 readings) clearly above the level before
    and after them, which then returns: restart transients.  Only small
    peaks (<0.6 log) are removed, so a tall spike is left for the spike
    check; a step never returns, so it is never caught."""
    n = len(cy)
    bad = set()
    if n < 12:
        return bad
    flag = [False] * n
    for i in range(n):
        before = cy[max(0, i - 8):i]
        after = cy[i + 1:min(n, i + 9)]
        if len(before) < 3 or len(after) < 3:
            continue
        bm = median(before)
        am = median(after)
        if abs(bm - am) > 0.15:
            continue
        d = cy[i] - min(bm, am)
        if 0.3 < d < 0.6:
            flag[i] = True
    i = 0
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flag[j + 1]:
            j += 1
        if j - i + 1 <= 5:
            for k in range(i, j + 1):
                bad.add(k)
        i = j + 1
    return bad


def rolling_median(ys, w):
    n = len(ys)
    half = w // 2
    return [median(ys[max(0, i - half):min(n, i + half + 1)])
            for i in range(n)]


def check_confirm(ct, first_e):
    """A confirmed change needs 6+ readings strictly before onset spanning
    10+ days, and 7+ at/after onset spanning 14+ days."""
    if first_e < 6:
        return False
    if ct[first_e - 1] - ct[0] < 10.0:
        return False
    if len(ct) - first_e < 7:
        return False
    if ct[-1] - ct[first_e] < 14.0:
        return False
    return True


def crossing_onset(ct, sm, b0, delta, start=0):
    """First index >= start where the smoothed level exceeds b0+delta;
    onset is the midpoint of the bracketing readings."""
    for k in range(start, len(ct)):
        if sm[k] - b0 >= delta:
            if k == 0:
                return ct[0], k
            return 0.5 * (ct[k - 1] + ct[k]), k
    return None, None


def spike_onset(ct, cy, b0, first_e):
    """Midpoint between the last baseline-consistent reading before the
    first elevated reading and that reading."""
    j = first_e - 1
    while j >= 0 and abs(cy[j] - b0) > 0.15:
        j -= 1
    if j < 0:
        return ct[first_e]
    return 0.5 * (ct[j] + ct[first_e])


def classify(ts, vs):
    n = len(ts)
    floor = detect_floor(ts, vs)
    act_idx = [i for i in range(n) if i not in floor]
    if len(act_idx) < 15:
        return "insufficient_data", None
    at = [ts[i] for i in act_idx]
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    ay = [LOG(vs[i]) for i in act_idx]
    gl = remove_glitches(at, ay)
    ct = [t for k, t in enumerate(at) if k not in gl]
    cy = [y for k, y in enumerate(ay) if k not in gl]
    cn = len(ct)
    if cn < 15 or ct[-1] - ct[0] < 14.0:
        return "insufficient_data", None
    # transient-removed series for level estimation (counting intact)
    tr = remove_transients(ct, cy)
    ct2 = [t for k, t in enumerate(ct) if k not in tr]
    cy2 = [y for k, y in enumerate(cy) if k not in tr]
    if len(ct2) >= 15 and ct2[-1] - ct2[0] >= 14.0:
        ct, cy, cn = ct2, cy2, len(ct2)

    sm = rolling_median(cy, 7)
    sm3 = rolling_median(cy, 3)
    k0 = max(5, cn // 4)
    b0 = median(sm[:k0])
    b1 = median(sm[-k0:])
    bp = max(sm3)
    ipk = sm3.index(bp)
    devs = [abs(x - b0) for x in sm[:k0]]
    delta = max(CHANGE, 1.35 * quantile(devs, 0.9))

    # ---- spike: a peak well above baseline that falls back toward it
    if bp - b0 >= 0.5 and b1 - b0 < 0.6 * (bp - b0) and bp - b1 >= 0.25:
        thr_e = b0 + 0.3
        t_pk = ct[ipk]
        near = [k for k in range(cn)
                if abs(ct[k] - t_pk) <= 10.0 and cy[k] > thr_e]
        if len(near) >= 3 and ct[near[-1]] - ct[near[0]] >= 2.0:
            after = [k for k in range(ipk, cn) if cy[k] < b0 + 0.25]
            first_e = near[0]
            if len(after) >= 3 and check_confirm(ct, first_e):
                return "spike_recovery", spike_onset(ct, cy, b0, first_e)

    # ---- first sustained departure from the early baseline
    dep = None
    for k in range(cn):
        if sm[k] - b0 >= CHANGE:
            dep = k
            break
    if dep is None:
        return late_tail_check(ct, cy)
    return handle_departure(ct, cy, sm, b0, b1, delta, dep)


def handle_departure(ct, cy, sm, b0, b1, delta, dep):
    cn = len(ct)
    # no net change by the end: the departure is a bump, not a step/rise
    if b1 - b0 < CHANGE:
        return skip_bump(ct, cy, sm, b0, b1, delta, dep)
    t_dep = ct[dep]
    post14 = [cy[k] for k in range(dep, cn) if ct[k] - t_dep <= 14.0]
    if len(post14) >= 3 and median(post14) - b0 < CHANGE:
        # brief bump: spike-like or transient
        bump = [k for k in range(dep, cn)
                if ct[k] - t_dep <= 14.0 and cy[k] > b0 + CHANGE]
        if bump:
            pk = max(cy[k] for k in bump)
            if pk - b0 >= 0.6 and len(bump) >= 4 \
                    and ct[bump[-1]] - ct[bump[0]] >= 2.0:
                after = [k for k in range(bump[-1], cn)
                         if cy[k] < b0 + 0.25]
                if len(after) >= 3 and check_confirm(ct, bump[0]):
                    return "spike_recovery", spike_onset(ct, cy, b0, bump[0])
        return skip_bump(ct, cy, sm, b0, b1, delta, dep)

    if not check_confirm(ct, dep):
        return "insufficient_data", None

    onset, _ = crossing_onset(ct, sm, b0, delta, start=dep)
    if onset is None:
        onset = ct[dep]

    # step vs rise: how many readings the level takes to go from 25% to
    # 75% of the total rise.  A step jumps between adjacent readings (a
    # gap does not make it a rise); a short ramp is few readings over few
    # days; a rise climbs through intermediate levels for many readings.
    lo25 = b0 + 0.25 * (b1 - b0)
    hi75 = b0 + 0.75 * (b1 - b0)
    k25 = k75 = None
    for k in range(dep, cn):
        if k25 is None and sm[k] >= lo25:
            k25 = k
        if k25 is not None and sm[k] >= hi75:
            k75 = k
            break
    if k25 is None:
        return "step_stable", onset
    if k75 is None:
        return "sustained_rise", onset
    n_mid = k75 - k25
    t_mid = ct[k75] - ct[k25]
    if n_mid <= 3 or (n_mid <= 6 and t_mid <= 7.0):
        return "step_stable", onset
    return "sustained_rise", onset


def skip_bump(ct, cy, sm, b0, b1, delta, dep):
    """Skip past the bump at dep and rescan for a later departure."""
    cn = len(ct)
    nxt = dep
    while nxt < cn and sm[nxt] - b0 >= CHANGE * 0.5:
        nxt += 1
    if nxt >= cn:
        return late_tail_check(ct, cy)
    dep2 = None
    for k in range(nxt, cn):
        if sm[k] - b0 >= CHANGE:
            dep2 = k
            break
    if dep2 is None:
        return late_tail_check(ct, cy)
    return handle_departure(ct, cy, sm, b0, b1, delta, dep2)


def late_tail_check(ct, cy):
    """No departure vs the initial baseline.  A late tail elevated vs the
    immediately preceding level, with only 2-5 elevated readings, is
    rule C: insufficient_data rather than no_change."""
    n = len(ct)
    k0 = max(5, n // 5)
    pre_level = median(cy[-2 * k0:-k0]) if n > 2 * k0 else median(cy[:k0])
    tail = []
    for k in range(n - 1, -1, -1):
        if cy[k] - pre_level >= CHANGE:
            tail.append(k)
        else:
            break
    if 2 <= len(tail) <= 5:
        return "insufficient_data", None
    return "no_change", None


def solve_one(data):
    """Classify one parsed input object; never raises."""
    try:
        ts = data["timestamps"]
        vs = data["values"]
        if not isinstance(ts, list) or not isinstance(vs, list):
            return "insufficient_data", None
        if len(ts) != len(vs) or len(ts) < 4:
            return "insufficient_data", None
        pairs = []
        for t, v in zip(ts, vs):
            if isinstance(t, bool) or isinstance(v, bool):
                continue
            if not isinstance(t, (int, float)) \
                    or not isinstance(v, (int, float)):
                continue
            if not math.isfinite(t) or not math.isfinite(v) or v <= 0:
                continue
            pairs.append((float(t), float(v)))
        if len(pairs) < 4:
            return "insufficient_data", None
        pairs.sort(key=lambda p: p[0])
        ts2 = [p[0] for p in pairs]
        vs2 = [p[1] for p in pairs]
        if len(set(ts2)) < 4 or ts2[-1] - ts2[0] <= 0:
            return "insufficient_data", None
        return classify(ts2, vs2)
    except Exception:
        return "insufficient_data", None


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if len(argv) > 1:
        files = [argv[1]]
    else:
        files = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(out_dir, stem + ".out")
        label, onset = "insufficient_data", None
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            data = json.loads(text)
            label, onset = solve_one(data)
        except Exception:
            label, onset = "insufficient_data", None
        if onset is not None:
            onset = float(onset)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
