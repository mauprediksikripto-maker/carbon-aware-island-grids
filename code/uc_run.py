import os; HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
import sys, os, time, json; sys.path.insert(0,HERE); import uc_lib as U, numpy as np, pandas as pd
OUT=os.path.join(ROOT,"results","checks","uc_rows.csv"); done=set()
if os.path.exists(OUT):
    d=pd.read_csv(OUT); done=set(zip(d.grid,d.seed,d.share,d.policy))
SH=[0.005,0.02,0.05]
for g in ["Jawa_Bali","Sumatera"]:
    for k in range(3):
        seed=U.NS["GRID_SEED"][g]+k
        if all((g,seed,sh,pol) in done for sh in SH for pol in ["agnostic","ACI","MEF"]): continue
        p,tr,loads=U.policy_loads(g,seed,SH,noise_seed=seed+7)
        S=U.uc_system(g,p,seed)
        e0,u0,_,_=U.uc_year(S)
        pe0=U.planner_delta(p,seed,np.zeros(U.HOURS))
        for sh in SH:
            for pol in ["agnostic","ACI","MEF"]:
                if (g,seed,sh,pol) in done: continue
                L=loads[sh][pol]; t=time.time()
                e1,u1,_,_=U.uc_year(S,extra=L); pe1=U.planner_delta(p,seed,L)
                row=dict(grid=g,seed=seed,share=sh,policy=pol,dE_uc=e1-e0,dE_planner=pe1-pe0,uns_uc=u1-u0,sec=round(time.time()-t,1))
                pd.DataFrame([row]).to_csv(OUT,mode="a",header=not os.path.exists(OUT),index=False)
                print(row,flush=True)
print("DONE",flush=True)
