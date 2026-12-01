#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} per matching .out file in
MAKEFUN_OUTPUT_DIR (default /output). Pure standard library.

Method (all on log-amplitudes, so multiplicative structure is additive):

1. Floor removal. Inactive periods log near-constant low floor readings that
   sit far below the active level. The sorted values show a large
   multiplicative gap between the floor cluster and the rest; a low cluster is
   dropped when the gap is wide and either the low values recur in several
   separate time-blocks (a recurring floor level) or they sit far below the
   active level (a long inactive run). A real pre-step baseline survives:
   it is one contiguous block at a substantial fraction of the later level.
2. Glitch removal (trend only). Isolated single readings far from a short
   rolling median, while their neighbours agree with it, are dropped.
   Counts and spans still use every non-floor reading, glitches included.
3. Insufficient data, rules A/B: fewer than 15 active readings, or an active
   span under 14 days.
4. Departure scan. A rolling median smooths the active series; the
   baseline is the 75th percentile of the first quarter of the trend
   readings (the median of that quarter can sit on a low recurring
   operating level while the change lives on the active level). The
   first point whose smoothed level exceeds 1.20x baseline with the
   next six points confirming it is a candidate departure. A short low
   bump that decays straight back (a restart transient) is discarded
   and scanning resumes after it. If that scan finds nothing, a
   fallback compares the medians of the 8 readings before and after
   each split: a persistent shift of 12% or more is a departure at
   the split, which catches small steps the 1.20x rule never sees.
5. Onset. For a fallback split, the split itself. Otherwise walk back
   from the candidate to where the smoothed series first rose above
   1.08x baseline; the onset is the midpoint between that reading
   and the previous one.
6. Confirmation. A claimed change needs >= 6 pre-onset active readings
   spanning >= 10 days and >= 7 post-onset active readings spanning >= 14
   days, otherwise it is insufficient data (this is also what rule C asks
   for: a 2-5 reading tail at the very end is not a confirmed change).
7. Shape. If the level falls clearly from its peak and ends near the
   baseline, it is a spike that recovered. Else if the level is still rising
   through the end, it is a sustained rise. Else it is a step onto a stable
   higher plateau. No departure at all is no change.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def quantile_of(sorted_xs, q):
    """q-quantile of an already sorted list (linear interpolation)."""
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    j = int(pos)
    frac = pos - j
    if j + 1 < len(sorted_xs):
        return sorted_xs[j] * (1 - frac) + sorted_xs[j + 1] * frac
    return sorted_xs[j]


def rolling_median(vals, win):
    """Centered rolling median with a shrinking window at the edges."""
    n = len(vals)
    if n == 0:
        return []
    half = win // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(vals[lo:hi]))
    return out


def kink_onset(t, y, lo, hi):
    """Best two-segment linear-fit breakpoint in y[lo:hi+1] against t.

    Returns the split index k (first index of the second segment) that
    minimises the total least-squares error of a line fit to each side,
    or None when the window is too small. The breakpoint sits at the
    slope change itself, which is where a rise, step or spike starts,
    where a level crossing can lag (slow ramp) or a walk-back can
    overshoot (slow drift before the change).
    """
    n = hi - lo + 1
    if n < 8:
        return None

    def sse(i0, i1):
        cnt = i1 - i0
        if cnt < 2:
            return 0.0
        sx = sum(t[i0:i1])
        sy = sum(y[i0:i1])
        sxx = sum(v * v for v in t[i0:i1])
        sxy = sum(t[j] * y[j] for j in range(i0, i1))
        den = cnt * sxx - sx * sx
        if den == 0:
            mean = sy / cnt
            return sum((v - mean) ** 2 for v in y[i0:i1])
        a = (cnt * sxy - sx * sy) / den
        bb = (sy - a * sx) / cnt
        return sum((y[j] - (a * t[j] + bb)) ** 2 for j in range(i0, i1))

    best_k = None
    best = None
    for k in range(lo + 4, hi - 2):
        tot = sse(lo, k) + sse(k, hi + 1)
        if best is None or tot < best:
            best = tot
            best_k = k
    return best_k


def count_blocks(flags):
    """Number of maximal True-runs in a boolean list."""
    blocks = 0
    prev = False
    for f in flags:
        if f and not prev:
            blocks += 1
        prev = f
    return blocks


def remove_floor(ts, vs):
    """Drop low inactive floor readings. Returns kept (ts, vs) lists."""
    cur_t = list(ts)
    cur_v = list(vs)
    for _ in range(2):
        n = len(cur_v)
        if n < 5:
            break
        s = sorted(cur_v)
        best_i = -1
        best_ratio = 1.0
        for i in range(n - 1):
            if s[i] <= 0:
                continue
            r = s[i + 1] / s[i]
            if r > best_ratio:
                best_ratio = r
                best_i = i
        if best_i < 0 or best_ratio < 2.5:
            break
        lo_vals = s[: best_i + 1]
        hi_vals = s[best_i + 1:]
        if len(lo_vals) < 2 or len(hi_vals) < 3:
            break
        thresh = lo_vals[-1]
        is_lo = [v <= thresh for v in cur_v]
        blocks = count_blocks(is_lo)
        lo_med = median(lo_vals)
        hi_med = median(hi_vals)
        is_floor = blocks >= 3 or lo_med < 0.15 * hi_med
        if not is_floor:
            break
        keep_t = []
        keep_v = []
        for t, v, f in zip(cur_t, cur_v, is_lo):
            if not f:
                keep_t.append(t)
                keep_v.append(v)
        if len(keep_t) == len(cur_t):
            break
        cur_t, cur_v = keep_t, keep_v
    return cur_t, cur_v


def deglitch(ts, vs):
    """Drop isolated single readings far from a short rolling median."""
    n = len(vs)
    if n < 5:
        return list(ts), list(vs)
    logs = [math.log(v) if v > 0 else 0.0 for v in vs]
    med = rolling_median(logs, 5)
    keep_t = []
    keep_v = []
    for i in range(n):
        dev = abs(logs[i] - med[i])
        if dev <= math.log(2.0):
            keep_t.append(ts[i])
            keep_v.append(vs[i])
            continue
        # A glitch is isolated: its neighbours agree with the local median.
        neigh_ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n and abs(logs[j] - med[i]) > math.log(1.6):
                neigh_ok = False
        if neigh_ok:
            continue
        keep_t.append(ts[i])
        keep_v.append(vs[i])
    if len(keep_t) < 3:
        return list(ts), list(vs)
    return keep_t, keep_v


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    # Times are strictly increasing per the brief; sort defensively.
    order = sorted(range(n), key=lambda i: ts[i])
    ts = [ts[i] for i in order]
    vs = [vs[i] for i in order]

    # --- active readings: everything that is not a low floor reading.
    a_ts, a_vs = remove_floor(ts, vs)
    n_active = len(a_ts)
    # Rule A.
    if n_active < 15:
        return "insufficient_data", None
    # Rule B (glitches kept as timestamps: a_* still holds them).
    if a_ts[-1] - a_ts[0] < 14.0:
        return "insufficient_data", None

    # --- trend series: active readings with isolated glitches removed.
    t_ts, t_vs = deglitch(a_ts, a_vs)
    if len(t_ts) < 15:
        t_ts, t_vs = a_ts, a_vs
    logs = [math.log(v) if v > 0 else 0.0 for v in t_vs]
    sm = rolling_median(logs, 7)
    m = len(sm)
    # Baseline: the 75th percentile of the first quarter of the trend
    # readings. The median of that quarter can sit on a low recurring
    # operating level while the change lives on the active level; the
    # upper quartile tracks the active level instead. (All in log space,
    # so a baseline below 1 is an ordinary negative number, never a
    # reason to give up: the old `base <= 0` guard was a domain error.)
    k = min(m, max(6, m // 4))
    base = quantile_of(sorted(logs[:k]), 0.75)
    if not math.isfinite(base):
        return "no_change", None
    log_base = base
    strong = log_base + math.log(1.20)
    mild = log_base + math.log(1.08)
    low = log_base + math.log(1.10)

    # --- departure scan with restart-transient rejection.
    onset_idx = None
    i = 0
    while i < m:
        if sm[i] > strong:
            nxt = sm[i:i + 6]
            if len(nxt) >= 3 and median(nxt) > strong:
                # Elevated run from i (smoothed above 1.10x baseline).
                j = i
                while j < m and sm[j] > low:
                    j += 1
                run = sm[i:j]
                if len(run) < 8 and median(run) < log_base + math.log(1.30):
                    # Brief bump decaying straight back: a restart
                    # transient, not a change. Resume scanning after it.
                    i = max(j, i + 1)
                    continue
                onset_idx = i
                break
        i += 1
    # Fallback: a small persistent level shift the fixed-ratio scan
    # misses (a step of only ~15-25% never crosses 1.20x baseline, and
    # smoothing dilutes it further). Compare the medians of the 8 trend
    # readings before and after each split; a shift that also persists
    # over the next 20 readings is a departure, at the split itself.
    from_fallback = False
    if onset_idx is None:
        win = 8
        need = math.log(1.12)
        keep = math.log(1.10)
        for i in range(win, m - win + 1):
            pre_med = median(logs[i - win:i])
            post_med = median(logs[i:i + win])
            if post_med - pre_med < need:
                continue
            if median(logs[i:i + 20]) - pre_med < keep:
                continue
            onset_idx = i
            from_fallback = True
            break
    if onset_idx is None:
        return "no_change", None

    # --- onset: for a fallback split, the split itself; otherwise walk
    # back to the first rise above 1.08x baseline.
    if from_fallback:
        b = onset_idx
        onset = 0.5 * (t_ts[b - 1] + t_ts[b]) if b > 0 else t_ts[0]
    else:
        b = onset_idx
        while b > 0 and sm[b - 1] > mild:
            b -= 1
        if b > 0:
            onset = 0.5 * (t_ts[b - 1] + t_ts[b])
        else:
            onset = t_ts[0]

    # --- refine onset with the kink: the walk-back can overshoot on a
    # slow drift before the change, and the trigger can lag a slow ramp.
    # The breakpoint of the best two-segment fit on the lightly smoothed
    # series sits at the slope change itself. (A fallback split is
    # already a change point, so it is left alone.) The kink is kept
    # between the walk-back and just past the trigger: the smoothed
    # series looks a few readings ahead, so the true onset can sit a
    # reading or two past the trigger, but never far past it.
    if not from_fallback:
        sm3 = rolling_median(logs, 3)
        kk = kink_onset(t_ts, sm3, max(0, onset_idx - 30), min(m - 1, onset_idx + 40))
        if kk is not None:
            b = min(max(kk, b), onset_idx + 2)
            onset = 0.5 * (t_ts[b - 1] + t_ts[b]) if b > 0 else t_ts[0]

    # --- confirmation counts/spans on active readings (glitches included).
    pre = [t for t in a_ts if t < onset]
    post = [t for t in a_ts if t >= onset]
    pre_span = (pre[-1] - a_ts[0]) if pre else 0.0
    post_span = (a_ts[-1] - post[0]) if post else 0.0
    if len(pre) < 6 or pre_span < 10.0 or len(post) < 7 or post_span < 14.0:
        return "insufficient_data", None

    # --- shape of the post-onset series (smoothed log levels).
    post_sm = sm[b:]
    if len(post_sm) < 3:
        return "no_change", None
    tail_n = max(3, len(post_sm) // 4)
    level_end = median(post_sm[-tail_n:])
    mid_n = max(3, len(post_sm) // 3)
    mid_start = max(0, (len(post_sm) - mid_n) // 2)
    level_mid = median(post_sm[mid_start:mid_start + mid_n])
    level_peak = max(post_sm)
    # Recovery is judged against the level that prevailed just before
    # the change, not the global baseline: a spike that recovers
    # "mostly" can still sit above a baseline taken from an earlier,
    # lower regime.
    pre_level = median(sm[max(0, b - 10):b]) if b > 0 else log_base

    # Spike that recovered: clear elevation, clear fall from the peak, and
    # the tail has given back most of the peak's elevation over the
    # pre-change level (judged in linear amplitude: "recovers fully or
    # mostly" is about how much of the rise is gone, not an absolute
    # ratio to a baseline taken from an earlier, lower regime).
    pre_lin = math.exp(pre_level)
    if (
        level_peak > log_base + math.log(1.40)
        and level_peak > level_end + math.log(1.25)
        and math.exp(level_end) < pre_lin + 0.5 * (math.exp(level_peak) - pre_lin)
    ):
        return "spike_recovery", onset
    # Still rising through the end: tail level clearly above the middle, or
    # a clear positive log-slope over the second half with a real total
    # rise (a small drift in the tail is not a rise).
    rising = level_end > level_mid + math.log(1.15)
    if not rising and len(post_sm) >= 6:
        half = post_sm[len(post_sm) // 2:]
        half_t = t_ts[b + len(post_sm) // 2:]
        if len(half) >= 4 and half_t[-1] > half_t[0]:
            slope = (half[-1] - half[0]) / (half_t[-1] - half_t[0])
            rising = slope > 0.004 and half[-1] > half[0] + math.log(1.15)
    if rising:
        return "sustained_rise", onset
    return "step_stable", onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(in_dir, name)
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            ts = [float(x) for x in data["timestamps"]]
            vs = [float(x) for x in data["values"]]
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "insufficient_data", None
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None or not math.isfinite(onset):
                onset = ts[0] if ts else 0.0
            onset = min(max(onset, ts[0]), ts[-1])
            onset = round(float(onset), 4)
        else:
            onset = None
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
