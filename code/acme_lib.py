"""Real workload (AcmeTrace Seren trace, CC BY 4.0) for the temporal scheduler and its capacity-aware variant (manuscript Sections 4.4 and 5.10)."""
import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

import numpy as np, pandas as pd, sys
sys.path.insert(0, HERE); import uc_lib as U
SEREN = os.path.join(ROOT, "data", "AcmeTrace", "data", "job_trace", "trace_seren.csv")  # see get_acmetrace.sh
SLACK = {"Debug": 0, "Pretrain": 0, "SFT": 6, "MLLM": 6, "Eval": 12, "Other": 2}
H = U.HOURS

def load_jobs(slack_map=SLACK):
    d = pd.read_csv(SEREN, usecols=["gpu_num", "type", "submit_time", "duration"])
    d = d[(d.gpu_num > 0) & d.duration.notna()].copy()
    t = pd.to_datetime(d.submit_time, utc=True, format="mixed") + pd.Timedelta(hours=7)          # Western Indonesian Time (UTC+7)
    d["arrival"] = ((t.dt.dayofyear - 1) * 24 + t.dt.hour).astype(int)
    d["dur"] = np.maximum(1, np.ceil(d.duration / 3600)).astype(int)
    d["slack"] = d.type.map(slack_map).fillna(0).astype(int)
    d = d[d.arrival < H - 1].copy()
    d["dur"] = np.minimum(d.dur, H - d.arrival)                                                  # truncate at the end of the year
    d["w"] = d.gpu_num * (d.duration / 3600.0) / d.dur          # block energy = the job's GPU-hours
    return d.sort_values("arrival", kind="stable").reset_index(drop=True)

def agnostic(j):
    hrs = np.repeat(j.arrival.to_numpy(), j.dur.to_numpy()) + (np.arange(j.dur.sum()) - np.repeat(np.cumsum(j.dur.to_numpy()) - j.dur.to_numpy(), j.dur.to_numpy()))
    return np.bincount(hrs, weights=np.repeat(j.w.to_numpy(), j.dur.to_numpy()), minlength=H)[:H]

def temporal(j, sig):
    """Temporal scheduler without a capacity limit: cheapest contiguous block starting in [a, a+slack]."""
    arr, dur, sl, w = (j[c].to_numpy() for c in ["arrival", "dur", "slack", "w"])
    start = arr.copy(); c = np.concatenate([[0.0], np.cumsum(sig)]); cpad = np.r_[c, np.full(200 + dur.max(), c[-1])]
    for d in np.unique(dur[sl > 0]):
        W = cpad[d:d + H + 30] - cpad[:H + 30]
        for s_ in np.unique(sl[(dur == d) & (sl > 0)]):
            k = (dur == d) & (sl == s_)
            am = np.lib.stride_tricks.sliding_window_view(W, s_ + 1).argmin(axis=1)
            start[k] = np.minimum(arr[k] + am[arr[k]], H - d)
    hrs = np.repeat(start, dur) + (np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur))
    return np.bincount(np.clip(hrs, 0, H - 1), weights=np.repeat(w, dur), minlength=H)[:H]

def temporal_cap(j, sig, cap):
    """Capacity-aware variant: jobs in arrival order; cheapest block that stays within capacity; if none fits, run at arrival and count a violation."""
    load = np.zeros(H); c = np.concatenate([[0.0], np.cumsum(sig)]); viol = 0
    for a, d, s, w in zip(j.arrival.to_numpy(), j.dur.to_numpy(), j.slack.to_numpy(), j.w.to_numpy()):
        if s == 0:
            load[a:a + d] += w; continue
        best, best_cost, first = None, np.inf, None
        for st in range(a, min(a + s, H - d) + 1):
            if load[st:st + d].max() + w <= cap + 1e-9:
                if first is None: first = st
                cost = c[st + d] - c[st]
                if cost < best_cost: best, best_cost = st, cost
        st = best if best is not None else a
        if best is None: viol += 1
        load[st:st + d] += w
    return load, viol
