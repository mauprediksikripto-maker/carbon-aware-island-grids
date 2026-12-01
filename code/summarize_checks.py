"""Summaries of the independent checks (Tables 8 and 9 of the manuscript) from the result rows in results/checks/."""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(os.path.dirname(HERE), "results", "checks")

def savings(d):
    """Consequential saving (%) of each policy relative to carbon-agnostic scheduling, per grid, seed and share."""
    a = d[d.policy == "agnostic"][["grid", "seed", "share", "dE_uc", "dE_planner"]].rename(columns={"dE_uc": "a_uc", "dE_planner": "a_pl"})
    x = d[d.policy != "agnostic"].merge(a, on=["grid", "seed", "share"])
    x["S_uc"] = 100 * (x.a_uc - x.dE_uc) / x.a_uc; x["S_pl"] = 100 * (x.a_pl - x.dE_planner) / x.a_pl
    return x

uc = savings(pd.read_csv(os.path.join(R, "uc_rows.csv")))
t = uc.pivot_table(index=["grid", "share"], columns="policy", values=["S_uc", "S_pl"], aggfunc="mean")
s = pd.DataFrame({"S_uc_ACI": t[("S_uc", "ACI")], "S_uc_MEF": t[("S_uc", "MEF")], "S_pl_ACI": t[("S_pl", "ACI")], "S_pl_MEF": t[("S_pl", "MEF")]})
s["MEF>ACI (UC)"] = s.S_uc_MEF > s.S_uc_ACI; s["MEF>=0 (UC)"] = s.S_uc_MEF >= 0; s["ratio UC/planner MEF"] = s.S_uc_MEF / s.S_pl_MEF
s.round(2).reset_index().to_csv(os.path.join(R, "uc_summary.csv"), index=False)

ac = savings(pd.read_csv(os.path.join(R, "acme_rows.csv"))); ac["key"] = ac.policy + "|" + ac.slackset
ac.to_csv(os.path.join(R, "acme_summary_long.csv"), index=False)
ac.pivot_table(index=["grid", "share"], columns="key", values="S_uc", aggfunc="mean").round(2).to_csv(os.path.join(R, "acme_summary.csv"))
print(s.round(2)); print("written to", R)
