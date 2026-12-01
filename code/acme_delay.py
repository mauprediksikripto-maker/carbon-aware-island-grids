"""Delay cost of carbon-aware scheduling on the AcmeTrace Seren replay: added waiting time per job (start - arrival)."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import numpy as np, pandas as pd, acme_lib as A, uc_lib as U
H = U.HOURS

def starts_temporal(j, sig):
    arr, dur, sl = (j[c].to_numpy() for c in ["arrival", "dur", "slack"])
    start = arr.copy(); c = np.concatenate([[0.0], np.cumsum(sig)]); cpad = np.r_[c, np.full(200 + dur.max(), c[-1])]
    for d in np.unique(dur[sl > 0]):
        W = cpad[d:d + H + 30] - cpad[:H + 30]
        for s_ in np.unique(sl[(dur == d) & (sl > 0)]):
            k = (dur == d) & (sl == s_)
            am = np.lib.stride_tricks.sliding_window_view(W, s_ + 1).argmin(axis=1)
            start[k] = np.minimum(arr[k] + am[arr[k]], H - d)
    return start

def starts_cap(j, sig, cap):
    load = np.zeros(H); c = np.concatenate([[0.0], np.cumsum(sig)]); out = np.empty(len(j), dtype=int)
    for i, (a, d, s, w) in enumerate(zip(j.arrival.to_numpy(), j.dur.to_numpy(), j.slack.to_numpy(), j.w.to_numpy())):
        st = a
        if s > 0:
            best, bc = None, np.inf
            for t in range(a, min(a + s, H - d) + 1):
                if load[t:t + d].max() + w <= cap + 1e-9:
                    cost = c[t + d] - c[t]
                    if cost < bc: best, bc = t, cost
            st = best if best is not None else a
        load[st:st + d] += w; out[i] = st
    return out

def stats(j, st, label):
    wait = st - j.arrival.to_numpy(); e = (j.w * j.dur).to_numpy(); m = j.slack.to_numpy() > 0
    return dict(case=label, mean_wait_all_h=wait.mean(), mean_wait_deferrable_h=wait[m].mean(),
                p95_wait_deferrable_h=np.percentile(wait[m], 95), share_deferrable_delayed=(wait[m] > 0).mean(),
                energy_weighted_wait_h=(wait * e).sum() / e.sum(), max_wait_h=wait.max())

if __name__ == "__main__":
    j = A.load_jobs(); j24 = A.load_jobs({k: (0 if k in ("Debug", "Pretrain") else 24) for k in A.SLACK})
    cap = A.agnostic(j).max(); rows = []
    for g in ["Jawa_Bali", "Sumatera"]:
        for k in range(3):
            seed = U.NS["GRID_SEED"][g] + k; tr = U.dispatch(U.with_reserve(U.GRIDS[g]), np.random.default_rng(seed), 1.0)
            e = U.ar1(H, 0.10, seed + 7)
            for s, col in [("ACI", "avg_ci"), ("MEF", "mef")]:
                sig = tr[col].to_numpy(np.float64) * (1 + e)
                for lab, st, jj in [(s, starts_temporal(j, sig), j), (s + "_cap", starts_cap(j, sig, cap), j), (s + "|slack24", starts_temporal(j24, sig), j24)]:
                    r = stats(jj, st, lab); r.update(grid=g, seed=seed); rows.append(r)
            print(g, seed, flush=True)
    d = pd.DataFrame(rows); out = os.path.join(ROOT, "results", "checks", "acme_delay_rows.csv"); d.to_csv(out, index=False)
    print(d.groupby(["grid", "case"]).mean(numeric_only=True).drop(columns="seed").round(2).to_string())
