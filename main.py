"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line per .in file in MAKEFUN_INPUT_DIR (default /input)
with keys timestamps / values, writes one JSON line per matching .out file
in MAKEFUN_OUTPUT_DIR (default /output) with keys label / onset_time.

Method (log space, all robust medians, deterministic, O(n log n)):
  1. inactive floor readings: a tight low cluster separated from the bulk by
     a large log gap is dropped (they are not active readings);
  2. rules A/B on active readings (count / span) -> insufficient_data;
  3. isolated glitches (one reading far from both neighbours) are dropped;
  4. median-filtered series; a changepoint scan (pre/post window medians)
     plus a late-vs-early check finds a departure;
  5. onset is refined by walking back from the split to the first sustained
     crossing of a low threshold above the early baseline;
  6. shape after onset decides the label: recovery -> spike_recovery,
     still rising -> sustained_rise, flat plateau -> step_stable;
  7. confirmation rules (pre/post counts and spans) gate a change, and a
     short elevated tail with too few readings -> insufficient_data (rule C).
Only the Python standard library is used; no randomness, no I/O besides the
input/output directories, so two runs write identical bytes.
"""
import json
import math
import os
from statistics import median


def med(a):
    return median(a)


def detect_floor(t, vals):
    """Threshold value: readings <= it are inactive floor readings, or None.

    A low cluster is a floor only if it is separated from the bulk by a
    large log gap, is much lower (ratio >= 3.5), tight, AND has floor-like
    time structure -- otherwise a low baseline before a step/spike would
    be mistaken for a floor. Time-structure gates (any one suffices):
      (a) a short low run (1-5 readings) flanked by high readings: an
          isolated floor blip inside active sampling;
      (b) high readings both before and after the low group's whole time
          range at similar levels: a floor block mid-series;
      (c) overwhelming separation (ratio >= 20) with the low group spanning
          over 6x the high group's time span: a long inactive period.
    """
    pairs = sorted(zip(t, vals), key=lambda p: p[0])
    s = sorted(vals)
    n = len(s)
    if n < 8:
        return None
    lg = [math.log(x) for x in s]
    best = None
    for i in range(2, n - 3):
        gap = lg[i] - lg[i - 1]
        if gap < 0.35:
            continue
        rng = lg[i - 1] - lg[0]
        if rng > 1.6 or (gap < 1.0 and rng > 1.0):
            continue
        if med(lg[i:]) - med(lg[:i]) < math.log(3.5):
            continue
        if best is None or gap > best[0]:
            best = (gap, i)
    if best is None:
        return None
    thr = s[best[1] - 1]
    ratio = med(lg[best[1]:]) - med(lg[:best[1]])
    low_t = [p[0] for p in pairs if p[1] <= thr]
    high_t = [p[0] for p in pairs if p[1] > thr]
    if not low_t or not high_t:
        return None
    # (a) short low run flanked by high readings, in time order.
    labels = [0 if p[1] <= thr else 1 for p in pairs]
    i = 0
    ok_a = False
    while i < len(labels):
        if labels[i] == 0:
            j = i
            while j < len(labels) and labels[j] == 0:
                j += 1
            if 1 <= j - i <= 5 and i > 0 and j < len(labels):
                ok_a = True
                break
            i = j
        else:
            i += 1
    # (b) high readings on both sides of the low group's time range.
    ok_b = False
    lo0, lo1 = low_t[0], low_t[-1]
    before = [p[1] for p in pairs if p[1] > thr and p[0] < lo0]
    after = [p[1] for p in pairs if p[1] > thr and p[0] > lo1]
    if before and after:
        if abs(med([math.log(x) for x in before])
               - med([math.log(x) for x in after])) < 0.3:
            ok_b = True
    # (c) extreme separation with a long inactive span.
    ok_c = (ratio >= math.log(20)
            and (lo1 - lo0) > 6.0 * (high_t[-1] - high_t[0]))
    if ok_a or ok_b or ok_c:
        return thr
    return None


def drop_glitches(t, y):
    """Drop isolated single readings far from both neighbours."""
    n = len(y)
    keep = [True] * n
    for i in range(n):
        if 0 < i < n - 1:
            if (abs(y[i] - y[i - 1]) > 0.6 and abs(y[i] - y[i + 1]) > 0.6
                    and abs(y[i - 1] - y[i + 1]) < 0.35):
                keep[i] = False
        elif i == 0 and n > 2:
            if abs(y[0] - y[1]) > 0.6 and abs(y[1] - y[2]) < 0.35:
                keep[i] = False
        elif i == n - 1 and n > 2:
            if abs(y[-1] - y[-2]) > 0.6 and abs(y[-2] - y[-3]) < 0.35:
                keep[i] = False
    return ([t[i] for i in range(n) if keep[i]],
            [y[i] for i in range(n) if keep[i]])


def medfilt(y, w=2):
    n = len(y)
    return [med(y[max(0, i - w):i + w + 1]) for i in range(n)]


def roughness(y):
    """Robust local roughness of the log series (small for smooth cycles)."""
    d = [abs(y[i] - 0.5 * (y[i - 1] + y[i + 1]))
         for i in range(1, len(y) - 1)]
    if not d:
        return 0.05
    return max(0.03, min(0.25, 1.4826 * med(d) / 1.225))


def mask_transients(t, s, b0, det):
    """Drop brief elevated runs that start right after a long gap (restarts).

    A genuine spike is multi-day and does not start with a restart gap.
    """
    n = len(s)
    keep = [True] * n
    i = 0
    while i < n:
        if s[i] > b0 + det:
            j = i
            while j + 1 < n and s[j + 1] > b0 + det * 0.5:
                j += 1
            gap_before = (t[i] - t[i - 1]) if i > 0 else 999.0
            tail = s[j + 1:min(n, j + 4)] if j + 1 < n else []
            back = bool(tail) and med(tail) < b0 + det * 0.5
            if t[j] - t[i] < 5.0 and gap_before >= 5.0 and (back or j + 1 >= n):
                for k in range(i, j + 1):
                    keep[k] = False
            i = j + 1
        else:
            i += 1
    return ([t[i] for i in range(n) if keep[i]],
            [s[i] for i in range(n) if keep[i]])


def best_split(s):
    """Split maximising post-minus-pre window medians (grid scan)."""
    n = len(s)
    best_k, best_sc = -1, 0.0
    step = max(1, n // 800)
    for k in range(6, n - 5, step):
        w = min(10, k, n - k)
        sc = med(s[k:k + w]) - med(s[k - w:k])
        if sc > best_sc:
            best_sc, best_k = sc, k
    return best_k, best_sc


def walk_back(s, k, thr):
    """Earliest index of the sustained run above thr ending at/before k."""
    j = k
    dips = 0
    while j > 0:
        if s[j - 1] > thr:
            j -= 1
            dips = 0
        elif dips == 0:
            dips = 1
            j -= 1
        else:
            break
    while j < k and s[j] <= thr:
        j += 1
    return j


def walk_back_from(s, k, thr):
    """Walk back from the first index at/after k above thr (search forward)."""
    n = len(s)
    i0 = k
    while i0 < min(n, k + 15) and s[i0] <= thr:
        i0 += 1
    if i0 >= n or s[i0] <= thr:
        i0 = k
    return walk_back(s, i0, thr)


def ols_slope(x, y):
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((x[i] - mx) * (y[i] - my) for i in range(n))
    den = sum((x[i] - mx) ** 2 for i in range(n))
    return num / den if den > 0 else 0.0


def confirmed(active_t, onset):
    pre = [x for x in active_t if x < onset]
    post = [x for x in active_t if x >= onset]
    return (len(pre) >= 6 and len(post) >= 7
            and len(pre) > 1 and len(post) > 1
            and pre[-1] - pre[0] >= 10.0 and post[-1] - post[0] >= 14.0)


def shape_label(t, s, oi, b0, det):
    post_t, post = t[oi:], s[oi:]
    npost = len(post)
    if npost == 0:
        return "no_change"
    peak = max(post)
    pk_i = post.index(peak)
    end_med = med(post[-max(5, npost // 4):])
    mid_med = med(post[npost // 3:(2 * npost) // 3]) if npost >= 6 else end_med
    d_peak = peak - b0
    d_end = end_med - b0
    span = post_t[-1] - post_t[0] if npost > 1 else 0.0
    rise_amt = ols_slope(post_t, post) * span if span > 0 else 0.0
    if (d_peak > det and d_end < 0.50 * d_peak
            and peak - end_med > 0.25 * d_peak and pk_i < 0.85 * npost):
        return "spike_recovery"
    if rise_amt > max(0.18, 0.25 * d_end) and end_med > mid_med + 0.03:
        return "sustained_rise"
    return "step_stable"


def classify(t_all, v_all):
    floor = detect_floor(t_all, v_all)
    act = [(t, math.log(v)) for t, v in zip(t_all, v_all)
           if floor is None or v > floor]
    if not act:
        return "insufficient_data", None
    active_t = [a[0] for a in act]
    # Rules A / B take precedence over any shape.
    if len(act) < 15 or active_t[-1] - active_t[0] < 14.0:
        return "insufficient_data", None
    t, y = drop_glitches(active_t, [a[1] for a in act])
    if len(y) < 8:
        return "insufficient_data", None
    s = medfilt(y)
    sig = roughness(y)
    det = max(0.16, 3.0 * sig)
    b0 = med(s[:max(8, len(s) // 5)])
    t, s = mask_transients(t, s, b0, det)
    if len(s) < 8:
        return "no_change", None
    late_med = med(s[-max(5, len(s) // 5):])
    k, score = best_split(s)
    # Local baseline: everything before the split (the early median can sit
    # on a lower operating level than the level just before onset).
    b0 = med(s[:k]) if k >= 8 else med(s[:max(8, len(s) // 5)])
    d_total = late_med - b0
    detected = k >= 0 and score > det
    if not detected and d_total > det and k >= 0 and score > 0.7 * det:
        detected = True  # slow linear rise: no single split jumps, ends differ
    if not detected:
        b0t = med(s[:max(8, len(s) // 5)])
        return tail_check(t, s, active_t, b0t, det)
    rough = shape_label(t, s, k, b0, det)
    low_thr = min(0.12, max(0.06, 0.05 * d_total)) if d_total > 0 else 0.06
    if rough == "sustained_rise":
        on_thr = low_thr
    elif rough == "spike_recovery":
        pk = max(s[k:k + 10]) if k + 1 < len(s) else max(s[k:])
        on_thr = max(0.08, 0.3 * (pk - b0))
    else:  # step: cross half the plateau jump, so pre-step drift is not onset
        win = med(s[k:k + 10]) if k + 1 < len(s) else late_med
        on_thr = max(0.08, 0.5 * (win - b0))
    oi = walk_back_from(s, k, b0 + on_thr)
    # A gradual ramp / earlier stage: prefer the low-threshold onset when the
    # segment between the two onsets rises clearly over more than 3 days.
    oi_low = walk_back_from(s, k, b0 + low_thr)
    if oi_low < oi and t[oi] - t[oi_low] > 3.0:
        seg = s[oi_low:oi]
        half = max(1, len(seg) // 2)
        if len(seg) >= 4 and med(seg[half:]) - med(seg[:half]) > 0.1:
            oi = oi_low
    onset = (t[oi - 1] + t[oi]) / 2.0 if oi > 0 else t[0]
    b0f = med(s[:oi]) if oi >= 5 else b0
    label = shape_label(t, s, oi, b0f, det)
    # Recurring operating levels near the new level in the pre period:
    # a small step that already existed before is not a change.
    if label == "step_stable":
        end_med = med(s[oi:][-max(5, (len(s) - oi) // 4):])
        pre = s[:oi]
        if (end_med - b0 < 0.35 and pre
                and sum(1 for x in pre if abs(x - end_med) < 0.12) / len(pre) > 0.30):
            return "no_change", None
    if not confirmed(active_t, onset):
        return "insufficient_data", None
    return label, onset


def tail_check(t, s, active_t, b0, det):
    """No changepoint found: is the very tail a rule-C insufficient case?"""
    n = len(s)
    # Elevated run at the end (allow one dip).
    j = n - 1
    dips = 0
    while j >= 0:
        if s[j] > b0 + det:
            j -= 1
            dips = 0
        elif dips == 0 and j > 0:
            dips = 1
            j -= 1
        else:
            break
    tail = s[j + 1:]
    if not (2 <= len(tail) <= 5):
        return "no_change", None
    first_tail_t = t[j + 1]
    # Restart transient right after a long gap does not trigger rule C.
    if j >= 0 and first_tail_t - t[j] >= 5.0:
        return "no_change", None
    # Return to an earlier high regime does not trigger rule C.
    tail_med = med(tail)
    early = s[:max(5, int(0.7 * n))]
    for i in range(0, max(1, len(early) - 4)):
        if abs(med(early[i:i + 5]) - tail_med) < 0.12:
            return "no_change", None
    return "insufficient_data", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": (round(float(onset), 4) if onset is not None
                              else None)}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
