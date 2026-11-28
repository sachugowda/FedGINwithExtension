import sys, os, csv, shutil, subprocess, numpy as np, nibabel as nib, torch
from scipy.ndimage import binary_erosion, distance_transform_edt
name, fl, ref, pre, root = sys.argv[1:6]
S = ["Myo","LA","LV","RA","RV","AO","PA"]
mf = f"/mnt/scratch1/sachindu/mf_{name}"
os.makedirs(f"{mf}/fold_0", exist_ok=True)
shutil.copy(f"{pre}/nnUNetPlans.json", f"{mf}/plans.json")
shutil.copy(f"{pre}/dataset.json", f"{mf}/dataset.json")
c = torch.load(ref, map_location="cpu", weights_only=False)
c["network_weights"] = torch.load(fl, map_location="cpu", weights_only=False)["network_weights"]
torch.save(c, f"{mf}/fold_0/checkpoint_final.pth")
def hd95(p, g, sp):
    if p.sum() == 0 or g.sum() == 0: return float("nan")
    ps, gs = p & ~binary_erosion(p), g & ~binary_erosion(g)
    if ps.sum() == 0 or gs.sum() == 0: ps, gs = p, g
    d = np.concatenate([distance_transform_edt(~g, sampling=sp)[ps], distance_transform_edt(~p, sampling=sp)[gs]])
    return float(np.percentile(d, 95))
for mod, ds in [("CT", "Dataset001_WHSCT"), ("MRI", "Dataset002_WHSMRI")]:
    img, lab = f"{root}/internal_val/{ds}/images", f"{root}/internal_val/{ds}/labels"
    pd = f"/mnt/scratch1/sachindu/rs_{name}_{mod}"
    subprocess.run(["nnUNetv2_predict_from_modelfolder", "-i", img, "-o", pd, "-m", mf, "-f", "0", "-chk", "checkpoint_final.pth"], check=True)
    rows = []
    for lf in sorted(os.listdir(lab)):
        if not lf.endswith(".nii.gz"): continue
        gi = nib.load(f"{lab}/{lf}"); g = gi.get_fdata().astype(np.uint8); sp = gi.header.get_zooms()[:3]
        p = nib.load(f"{pd}/{lf}").get_fdata().astype(np.uint8)
        for k, s in enumerate(S, 1):
            a, b = p == k, g == k
            den = a.sum() + b.sum()
            d = float("nan") if den == 0 else 2 * np.logical_and(a, b).sum() / den
            rows.append([lf[:-7], s, d, hd95(a, b, sp), int(a.sum() == 0), int(b.sum() == 0)])
    with open(f"/mnt/scratch1/sachindu/rs_{name}_{mod}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "structure", "dsc", "hd95", "pred_empty", "gt_empty"]); w.writerows(rows)
    print(name, mod, "DSC", round(float(np.nanmean([np.nanmean([r[2] for r in rows if r[1] == s]) for s in S])), 4), flush=True)
