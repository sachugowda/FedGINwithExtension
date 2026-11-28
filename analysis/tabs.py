import glob, pandas as pd, numpy as np
import sys; d=sys.argv[1]; S=["Myo","LA","LV","RA","RV","AO","PA"]
def L(a,s,m): return pd.read_csv(glob.glob(f"{d}/*/rs_{a}_s{s}_{m}.csv")[0])
for m in ["CT","MRI"]:
  for met in ["dsc","hd95"]:
    print(f"\n[{m} {met}] per-structure mean±SD over seeds")
    for a in ["FedAvg","FedGIN"]:
      t=pd.DataFrame({s:L(a,s,m).groupby("structure")[met].mean().reindex(S) for s in (1,2,3)})
      f=lambda r:"%.3f±%.3f"%(r.mean(),r.std()) if met=="dsc" else "%.1f±%.1f"%(r.mean(),r.std())
      ov=t.mean(); 
      print(a," | ".join(f(t.loc[x]) for x in S),"| overall","%.4f±%.4f"%(ov.mean(),ov.std()) if met=="dsc" else "%.2f±%.2f"%(ov.mean(),ov.std()))
  print(f"[{m}] empty predictions by structure")
  for a in ["FedAvg","FedGIN"]:
    x=pd.concat([L(a,s,m).assign(seed=s) for s in (1,2,3)]); e=x[x.pred_empty==1]
    print(a,len(e),e.groupby(["seed","structure"]).case.apply(list).to_dict())
