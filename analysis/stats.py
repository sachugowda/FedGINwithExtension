import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
d=sys.argv[1]; S=["Myo","LA","LV","RA","RV","AO","PA"]
def load(arm,s,m):
    f=glob.glob(f"{d}/*/rs_{arm}_s{s}_{m}.csv")+glob.glob(f"{d}/rs_{arm}_s{s}_{m}.csv")
    return pd.read_csv(f[0])
rng=np.random.default_rng(0)
for m in ["CT","MRI"]:
    print("=====",m)
    pc={}
    for arm in ["FedAvg","FedGIN"]:
        rows=[]
        for s in (1,2,3):
            df=load(arm,s,m)
            assert len(df)==(140 if m=="CT" else 182)
            ov=df.groupby("structure").dsc.mean().reindex(S)
            hd=df.groupby("structure").hd95.mean().reindex(S)
            print(arm,s,"DSC %.4f HD95 %.2f empty_pred %d nan_dsc %d"%(ov.mean(),hd.mean(),df.pred_empty.sum(),df.dsc.isna().sum()))
            rows.append(df.assign(seed=s))
        a=pd.concat(rows); pc[arm]=a
        seedm=a.groupby("seed").apply(lambda x:x.groupby("structure").dsc.mean().mean())
        seedh=a.groupby("seed").apply(lambda x:x.groupby("structure").hd95.mean().mean())
        print(arm,"mean±SD DSC %.4f±%.4f  HD95 %.2f±%.2f"%(seedm.mean(),seedm.std(),seedh.mean(),seedh.std()))
        print((a.groupby("structure").dsc.mean().reindex(S)).round(3).to_dict())
        print((a.groupby("structure").hd95.mean().reindex(S)).round(1).to_dict())
    # patient-level paired: average over seeds and structures per case
    p={k:v.groupby("case").dsc.mean() for k,v in pc.items()}
    diff=(p["FedGIN"]-p["FedAvg"]).dropna()
    bs=[rng.choice(diff.values,len(diff)).mean() for _ in range(10000)]
    print("paired diff GIN-Avg mean %.4f CI [%.4f, %.4f] n=%d wilcoxon p=%.2g"%(diff.mean(),*np.percentile(bs,[2.5,97.5]),len(diff),wilcoxon(diff).pvalue))
    print("cases GIN>Avg:",(diff>0).sum(),"/",len(diff))
