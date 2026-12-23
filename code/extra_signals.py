import os,sys,numpy as np,pandas as pd
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
# Manuscript Appendix C: Tables C.1 and C.3. Run from the repository's code/ folder.
import uc_lib as U
rows=[]; val=[]
for g in ["Jawa_Bali","Sumatera","Sulawesi"]:
    p=U.with_reserve(U.GRIDS[g]); base=U.NS["GRID_SEED"][g]
    def tr_of(k): return U.dispatch(p,np.random.default_rng(base+k),1.0)
    def prof(t): m=t.mef.to_numpy(float); return np.tile(m.reshape(-1,24).mean(0),365)
    for k in range(10):
        t=tr_of(k); e=U.ar1(U.HOURS,0.10,base+k+7)
        jj=U.make_jobs(np.random.default_rng(42)); jj=jj[jj.home==g]
        sig={"ACI":t.avg_ci.to_numpy(float),"MEF":t.mef.to_numpy(float),"MEF24_insample":prof(t),
             "MEF24_outsample":prof(tr_of(100+k)),"netload":(t.demand-t.solar-t.wind).to_numpy(float)}
        ag=U.load_profile(jj,policy="agnostic"); md=float(t.demand.mean())
        L={n:U.load_profile(jj,s*(1+e)) for n,s in sig.items()}
        e0=U.planner_delta(p,base+k,np.zeros(U.HOURS))
        for sh in [0.005,0.02,0.05]:
            f=sh*md/ag.mean(); ea=U.planner_delta(p,base+k,ag*f)-e0
            for n,l in L.items():
                rows.append((g,k,sh,n,100*(1-(U.planner_delta(p,base+k,l*f)-e0)/ea)))
    if g=="Jawa_Bali":
        t=U.dispatch(U.GRIDS[g],np.random.default_rng(base),1.0)
        for name,d in [("9 Oct peak weekday",282),("10 Apr Idul Fitri",100)]:
            x=t.iloc[d*24:d*24+24]
            val.append((name,x.coal.min()/1000,x.coal.max()/1000,x.ccgt.min()/1000,x.ccgt.max()/1000,x.demand.max()/1000))
r=pd.DataFrame(rows,columns="grid k s sig S".split()); r.to_csv(os.path.join(HERE,'..','results','tables','extra_signals.csv'),index=False)
a=r.groupby(['grid','sig','s']).S.agg(['mean','std']).round(2); print(a.to_string())
print(val); print([c for c in t.columns])
