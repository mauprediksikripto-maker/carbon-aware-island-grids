import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import sys, os, time; sys.path.insert(0,HERE); import acme_lib as A, uc_lib as U, numpy as np, pandas as pd
OUT=os.path.join(ROOT,"results","checks","acme_rows.csv"); done=set()
if os.path.exists(OUT): d=pd.read_csv(OUT); done=set(zip(d.grid,d.seed,d.share,d.policy,d.slackset))
j=A.load_jobs(); j24=A.load_jobs({k:(0 if k in ("Debug","Pretrain") else 24) for k in A.SLACK})
a0=A.agnostic(j); cap=a0.max()
for g in ["Jawa_Bali","Sumatera"]:
    for k in range(3):
        seed=U.NS["GRID_SEED"][g]+k; p=U.with_reserve(U.GRIDS[g]); tr=U.dispatch(p,np.random.default_rng(seed),1.0)
        e=U.ar1(U.HOURS,0.10,seed+7); sigs={"ACI":tr.avg_ci.to_numpy(np.float64)*(1+e),"MEF":tr.mef.to_numpy(np.float64)*(1+e)}
        raw={("agnostic","base"):a0}; viol={}
        for s,x in sigs.items():
            raw[(s,"base")]=A.temporal(j,x); lc,v=A.temporal_cap(j,x,cap); raw[(s+"_cap","base")]=lc; viol[s+"_cap"]=v
            raw[(s,"slack24")]=A.temporal(j24,x)
        meanD=float(tr.demand.mean()); S=U.uc_system(g,p,seed); e0,_,_,_=U.uc_year(S); pe0=U.planner_delta(p,seed,np.zeros(U.HOURS))
        for sh in [0.005,0.02]:
            f=sh*meanD/a0.mean()
            for (pol,ss),L in raw.items():
                if (g,seed,sh,pol,ss) in done: continue
                t=time.time(); e1,u1,_,_=U.uc_year(S,extra=L*f); pe1=U.planner_delta(p,seed,L*f)
                row=dict(grid=g,seed=seed,share=sh,policy=pol,slackset=ss,dE_uc=float(e1-e0),dE_planner=float(pe1-pe0),
                         cap_violations=viol.get(pol,0),peak_ratio=float(L.max()/cap),sec=round(time.time()-t,1))
                pd.DataFrame([row]).to_csv(OUT,mode="a",header=not os.path.exists(OUT),index=False); print(row,flush=True)
print("DONE",flush=True)
