import sys,glob,pandas as pd
S=["Myo","LA","LV","RA","RV","AO","PA"]
for n in ["CTAGIN","CTBGIN","MRIGIN"]:
  for m in ["CT","MRI"]:
    f=glob.glob(f"{sys.argv[1]}/*/rs_{n}_{m}.csv")[0]; d=pd.read_csv(f)
    dsc=d.groupby("structure").dsc.mean().reindex(S); hd=d.groupby("structure").hd95.mean().reindex(S)
    print(n,m,"cases",d.case.nunique(),"DSC %.4f HD95 %.1f empty %d"%(dsc.mean(),hd.mean(),d.pred_empty.sum()),dsc.round(3).tolist())
