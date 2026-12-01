"""Independent clustered unit-commitment evaluator for the ACI and MEF schedules (manuscript Sections 4.4 and 5.9).
Signals, grid inputs, jobs and the scheduler are taken directly from carbon_aware_v10_p2b.py by executing a slice of its source."""
import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)

import numpy as np, pandas as pd, zlib, re
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

L_SRC = os.path.join(HERE, "carbon_aware_v10_p2b.py")
src = open(L_SRC).read()
NS = {"np": np, "pd": pd, "zlib": zlib, "SEED": 42, "HOURS": 24 * 365}
a = src.index('EF = {"coal": 0.95'); b = src.index("# %% [md]\n# ### Optional: load real hourly traces")
exec(src[a:b], NS)                                   # EF, GRIDS, P2B_*, p2b_shape, demand/solar/wind_profile, dispatch
NS["GRID_SEED"] = {n: 42 + zlib.crc32(n.encode()) % 1000 for n in NS["GRIDS"]}
PEAKER_X = 3
def with_reserve(p): q = dict(p); q["peaker"] = p["peaker"] * PEAKER_X; return q
HOURS, SEED, GRIDS, dispatch = NS["HOURS"], 42, NS["GRIDS"], NS["dispatch"]
EF = {"coal": 0.95, "ccgt": 0.445, "peaker": 0.70}

# ---------------- jobs and temporal scheduler (same logic as the planner's plan/temporal and scaled_loads) ----------------
ISLANDS = ["Jawa_Bali", "Sumatera", "Sulawesi"]
def make_jobs(rng, n=20_000):
    return pd.DataFrame(dict(arrival=rng.integers(0, HOURS - 72, n), dur=rng.integers(1, 7, n), kw=rng.uniform(5, 50, n),
                             slack=rng.choice([0, 2, 6, 12, 24], n, p=[.2] * 5), home=rng.choice(ISLANDS, n, p=[.7, .2, .1]),
                             lat_budget=rng.choice([10, 30, 50], n, p=[.4, .4, .2])))
def ar1(n, sigma, seed):
    r = np.random.default_rng(seed); z = r.standard_normal(n); e = np.zeros(n)
    for t in range(1, n): e[t] = 0.9 * e[t - 1] + np.sqrt(1 - 0.81) * sigma * z[t]
    return e
def load_profile(jj, sig=None, policy="temporal"):
    arr, dur, sl, mw = jj.arrival.to_numpy(), jj.dur.to_numpy(), jj.slack.to_numpy(), jj.kw.to_numpy() / 1000.0
    start = arr.copy()
    if policy == "temporal":
        c = np.concatenate([[0.0], np.cumsum(sig)])
        for d in np.unique(dur):
            W = c[d:] - c[:-d]
            for s_ in np.unique(sl[dur == d]):
                if s_ == 0: continue
                k = (dur == d) & (sl == s_)
                am = np.lib.stride_tricks.sliding_window_view(W, s_ + 1).argmin(axis=1)
                start[k] = arr[k] + am[arr[k]]
    offs = np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur)
    return np.bincount(np.repeat(start, dur) + offs, weights=np.repeat(mw, dur), minlength=HOURS)[:HOURS]

def policy_loads(g, seed, shares, noise_seed):
    """Planner signals (ACI, MEF) for realization `seed`, AR(1) forecast noise with common random numbers, loads per share."""
    p = with_reserve(GRIDS[g]); tr = dispatch(p, np.random.default_rng(seed), 1.0)
    e = ar1(HOURS, 0.10, noise_seed)
    jj = make_jobs(np.random.default_rng(SEED)); jj = jj[jj.home == g]
    raw = {"agnostic": load_profile(jj, policy="agnostic"),
           "ACI": load_profile(jj, tr.avg_ci.to_numpy(np.float64) * (1 + e)),
           "MEF": load_profile(jj, tr.mef.to_numpy(np.float64) * (1 + e))}
    meanD = float(tr.demand.mean()); out = {}
    for sh in shares:
        f = sh * meanD / raw["agnostic"].mean(); out[sh] = {k: v * f for k, v in raw.items()}
    return p, tr, out

def planner_delta(p, seed, L):
    tr = dispatch(p, np.random.default_rng(seed), 1.0, extra_load=L)
    return float((tr.coal * EF["coal"] + tr.ccgt * EF["ccgt"] + tr.peaker * EF["peaker"]).sum())

# ---------------- clustered unit commitment (MILP, rolling horizon) ----------------
UNIT = {"Jawa_Bali": dict(coal=625, ccgt=500, peaker=100), "Sumatera": dict(coal=150, ccgt=250, peaker=50)}
CL = ["coal", "ccgt", "peaker"]
PMIN = {"ccgt": 0.5, "peaker": 0.2}
UT = {"coal": 8, "ccgt": 4, "peaker": 1}; DT = {"coal": 8, "ccgt": 4, "peaker": 1}
RAMP = {"coal": 0.5, "ccgt": 0.8, "peaker": 1.0}
COST = {"coal": 30.0, "ccgt": 90.0, "peaker": 250.0}; SU_COST = {"coal": 20000.0, "ccgt": 5000.0, "peaker": 500.0}
KAPPA = {"coal": 0.10, "ccgt": 0.15, "peaker": 0.20}; SU_FUEL = {"coal": 0.5, "ccgt": 0.2, "peaker": 0.05}
VOLL = 10000.0

def uc_system(g, p, seed):
    """UC inputs from the same planner realization: demand, must-run (geothermal, hydro, solar, wind), capacities."""
    tr = dispatch(p, np.random.default_rng(seed), 1.0)
    must = (p["geo"] * 0.9 + p["hydro_cf_mw"] + tr.solar + tr.wind).to_numpy(np.float64)
    u = UNIT[g]; N = {c: max(1, int(round(p[c] / u[c]))) for c in CL}
    pmin = {"coal": p["coal_min"], **PMIN}
    return dict(D=tr.demand.to_numpy(np.float64), must=must, N=N, Pu=u, pmin=pmin, gmust=float(p.get("ccgt_must", 0.0)))

def solve_window(S, D, must, init, H):
    """Variables per hour and cluster: n (integer), p, su, sd; plus curtailment and unserved energy per hour."""
    C = len(CL); nv_t = 4 * C + 2; nv = nv_t * H
    idx = lambda t, k: t * nv_t + k                                   # k: 0..C-1 n, C..2C-1 p, 2C.. su, 3C.. sd, 4C curt, 4C+1 uns
    c = np.zeros(nv); lb = np.zeros(nv); ub = np.full(nv, np.inf); integ = np.zeros(nv)
    rows, lo, hi = [], [], []
    A = lil_matrix((H * (8 * C + 4), nv)); r = 0
    def add(coefs, l, h):
        nonlocal r
        for j, v in coefs: A[r, j] = v
        lo.append(l); hi.append(h); r += 1
    for t in range(H):
        for i, cl in enumerate(CL):
            Pm = S["Pu"][cl]; n, pp, su, sd = idx(t, i), idx(t, C + i), idx(t, 2 * C + i), idx(t, 3 * C + i)
            ub[n] = S["N"][cl]; integ[n] = 1
            c[pp] += COST[cl] * (1 - KAPPA[cl]); c[n] += COST[cl] * KAPPA[cl] * Pm; c[su] += SU_COST[cl]
            add([(pp, 1), (n, -S["pmin"][cl] * Pm)], 0, np.inf)        # p ≥ n·Pmin
            add([(pp, 1), (n, -Pm)], -np.inf, 0)                       # p ≤ n·Pmax
            prev_n = init["n"][cl] if t == 0 else None; prev_p = init["p"][cl] if t == 0 else None
            if t == 0:
                add([(su, 1), (n, -1)], -prev_n, np.inf)               # su ≥ n − n_prev
                add([(sd, 1), (n, 1)], prev_n, np.inf)                 # sd ≥ n_prev − n
                add([(pp, 1), (n, -RAMP[cl] * Pm), (su, -S["pmin"][cl] * Pm)], -np.inf, prev_p)
                add([(pp, -1), (n, -RAMP[cl] * Pm), (sd, -S["pmin"][cl] * Pm)], -np.inf, -prev_p + RAMP[cl] * Pm * 0)
            else:
                n0, p0 = idx(t - 1, i), idx(t - 1, C + i)
                add([(su, 1), (n, -1), (n0, 1)], 0, np.inf)
                add([(sd, 1), (n, 1), (n0, -1)], 0, np.inf)
                add([(pp, 1), (p0, -1), (n, -RAMP[cl] * Pm), (su, -S["pmin"][cl] * Pm)], -np.inf, 0)
                add([(p0, 1), (pp, -1), (n0, -RAMP[cl] * Pm), (sd, -S["pmin"][cl] * Pm)], -np.inf, 0)
            # min up: Σ su (t−UT+1..t) ≤ n_t ; min down: Σ sd (t−DT+1..t) ≤ N − n_t   (history before the window taken from init)
            cu = [(idx(tt, 2 * C + i), 1) for tt in range(max(0, t - UT[cl] + 1), t + 1)] + [(n, -1)]
            add(cu, -np.inf, -sum(init["su_hist"][cl][-(UT[cl] - 1 - t):]) if t < UT[cl] - 1 else 0)
            cd = [(idx(tt, 3 * C + i), 1) for tt in range(max(0, t - DT[cl] + 1), t + 1)] + [(n, 1)]
            add(cd, -np.inf, S["N"][cl] - (sum(init["sd_hist"][cl][-(DT[cl] - 1 - t):]) if t < DT[cl] - 1 else 0))
        cu_, un = idx(t, 4 * C), idx(t, 4 * C + 1); c[un] = VOLL
        add([(idx(t, C + i), 1) for i in range(C)] + [(cu_, -1), (un, 1)], D[t] - must[t], D[t] - must[t])  # balance
        add([(idx(t, C + 1), 1)], S["gmust"], np.inf)                  # take-or-pay gas
    A = A[:r].tocsr()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options={"mip_rel_gap": 1e-4, "time_limit": 60})
    if res.x is None: raise RuntimeError(f"UC gagal: {res.message}")
    x = res.x.reshape(H, nv_t)
    return {cl: dict(n=np.round(x[:, i]), p=x[:, C + i], su=np.clip(x[:, 2 * C + i], 0, None)) for i, cl in enumerate(CL)}, x[:, 4 * C + 1]

def uc_year(S, extra=None, horizon=24, look=12):
    D = S["D"] + (0 if extra is None else extra); T = len(D)
    init = {"n": {}, "p": {}, "su_hist": {}, "sd_hist": {}}
    for cl in CL:                                                     # start: commit enough units, no history
        init["n"][cl] = S["N"][cl] if cl == "coal" else (int(np.ceil(S["gmust"] / S["Pu"]["ccgt"])) if cl == "ccgt" else 0)
        init["p"][cl] = init["n"][cl] * S["Pu"][cl] * S["pmin"][cl]
        init["su_hist"][cl] = [0] * 24; init["sd_hist"][cl] = [0] * 24
    em = 0.0; uns = 0.0; gen = {cl: 0.0 for cl in CL}; starts = {cl: 0.0 for cl in CL}
    for d0 in range(0, T, horizon):
        H = min(horizon + look, T - d0)
        sol, un = solve_window(S, D[d0:d0 + H], S["must"][d0:d0 + H], init, H)
        k = min(horizon, H)
        for cl in CL:
            n, p, su = sol[cl]["n"][:k], sol[cl]["p"][:k], sol[cl]["su"][:k]
            fuel = KAPPA[cl] * n * S["Pu"][cl] + (1 - KAPPA[cl]) * p + SU_FUEL[cl] * S["Pu"][cl] * su
            em += EF[cl] * fuel.sum(); gen[cl] += float(p.sum()); starts[cl] += float(su.sum())
            nn = sol[cl]["n"][:k]; prev = np.r_[init["n"][cl], nn[:-1]]
            init["su_hist"][cl] = (list(init["su_hist"][cl]) + list(np.clip(nn - prev, 0, None)))[-24:]
            init["sd_hist"][cl] = (list(init["sd_hist"][cl]) + list(np.clip(prev - nn, 0, None)))[-24:]
            init["n"][cl], init["p"][cl] = int(nn[-1]), float(p[-1])
        uns += float(un[:k].sum())
    return em, uns, gen, starts
