from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from common import export, require
def validate(d,columns,key,nonnegative,allow_null=()):
    require(d,columns)
    if d.empty:raise ValueError("Empty data")
    if d[[c for c in columns if c not in allow_null]].isna().any().any():raise ValueError("Unexpected missing value")
    if key and d[key].duplicated().any():raise ValueError("Duplicate primary key")
    for col in columns:
        if col not in allow_null and pd.api.types.is_numeric_dtype(d[col]) and not np.isfinite(d[col]).all():raise ValueError("Non-finite field: "+col)
    for col in nonnegative:
        if not pd.api.types.is_numeric_dtype(d[col]) or not np.isfinite(d[col]).all() or (d[col]<0).any():raise ValueError("Invalid numeric field: "+col)


def demo():
    r=np.random.default_rng(41);rows=[];months=pd.period_range("2025-01",periods=12,freq="M")
    for c in range(150):
        start=int(r.integers(0,9));end=int(r.integers(start+1,13));mrr=float(r.choice([20,50,100]))
        for i in range(start,min(end,12)):
            if i>start and r.random()<.12:mrr+=10
            rows.append({"customer":str(c),"month":str(months[i]),"mrr":mrr})
    return pd.DataFrame(rows)
def analyze(d):
    validate(d,["customer","month","mrr"],None,["mrr"])
    d=d.copy();d["period"]=pd.PeriodIndex(d.month,freq="M")
    if d.duplicated(["customer","period"]).any():raise ValueError("Duplicate customer-month")
    matrix=d.pivot(index="customer",columns="period",values="mrr").reindex(columns=pd.period_range(d.period.min(),d.period.max(),freq="M")).fillna(0)
    rows=[];seen=pd.Series(False,index=matrix.index);prev=pd.Series(0.,index=matrix.index)
    cohorts=[]
    for month in matrix.columns:
        cur=matrix[month];new=(prev==0)&(cur>0)&~seen;react=(prev==0)&(cur>0)&seen;churn=(prev>0)&(cur==0);active=(prev>0)&(cur>0);delta=cur-prev
        beginning=prev.sum();ending=cur.sum();n=cur[new].sum();re=cur[react].sum();lost=prev[churn].sum();expand=delta[active&(delta>0)].sum();contract=-delta[active&(delta<0)].sum()
        rows.append({"month":str(month),"beginning":beginning,"new":n,"reactivated":re,"expansion":expand,"contraction":contract,"churn":lost,"ending":ending,"nrr":(ending-n-re)/beginning if beginning else None,"residual":ending-(beginning+n+re+expand-contract-lost)})
        seen|=cur>0;prev=cur
    for c in matrix.index:
        active=matrix.loc[c]>0
        if not active.any():continue
        first=active[active].index[0]
        for month in matrix.columns[matrix.columns>=first]:cohorts.append({"cohort":str(first),"age":month.ordinal-first.ordinal,"retained":int(active[month])})
    co=pd.DataFrame(cohorts,columns=["cohort","age","retained"]).groupby(["cohort","age"]).agg(retention=("retained","mean"),cohort_size=("retained","size")).reset_index()
    bridge=pd.DataFrame(rows);last=bridge.iloc[-1]
    cards={"Customers":len(matrix),"Ending MRR":round(float(last.ending),2),"Final month NRR":round(float(last.nrr),3) if pd.notna(last.nrr) else "n/a","Max bridge residual":round(float(bridge.residual.abs().max()),8)}
    return cards,{"bridge":bridge,"cohorts":co,"latest_movements":pd.DataFrame({"movement":["new","reactivated","expansion","contraction","churn"],"amount":[float(last[x]) for x in ["new","reactivated","expansion","contraction","churn"]]})},[("Monthly recurring revenue","bridge","month","ending","line"),("Net revenue retention","bridge","month","nrr","line"),("Latest revenue movements","latest_movements","movement","amount","bar")],d.drop(columns="period")

TITLE='SaaS Revenue Retention Intelligence'
GOAL='Build monthly recurring revenue bridges, cohort retention, NRR and reconciliation.'
NOTES='Synthetic subscriptions; zero-filled missing snapshots model inactive customers. Reactivation is distinct from new and excluded from NRR.'

def run(d,out,source):
    cards,tables,charts,clean=analyze(d)
    return export(TITLE,GOAL,source,cards,tables,charts,[NOTES,"Inspect the exported tables and reconcile totals before drawing conclusions."],out,{"source_rows":clean,**tables})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=GOAL)
    p.add_argument("--input",type=Path,help="CSV matching the sample schema")
    p.add_argument("--out",type=Path,default=Path("output"))
    p.add_argument("--write-demo",type=Path,help="Write reproducible synthetic input CSV")
    a=p.parse_args()
    d=pd.read_csv(a.input) if a.input else demo()
    if a.write_demo:
        a.write_demo.parent.mkdir(parents=True,exist_ok=True);demo().to_csv(a.write_demo,index=False)
    run(d,a.out,"User-supplied CSV (not independently verified)" if a.input else "Deterministic synthetic demonstration; not historical observations")
