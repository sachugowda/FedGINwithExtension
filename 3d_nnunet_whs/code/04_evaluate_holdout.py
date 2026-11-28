"""
Evaluate a trained nnU-Net model on the internal holdout set
(center G for CT, center E for MRI) using real sliding-window
inference + DSC + Hausdorff Distance per class.
"""
import os
import json
import argparse
import subprocess
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, binary_erosion

import os as _os
_candidates = [
    "/mnt/scratch1/sachindu/CARE-WHS-2026",
    "/mnt/scratch1/sachindu/FL-ALLDATA/CARE-WHS-2026",
]
PROJECT_ROOT = next((c for c in _candidates if _os.path.isdir(c)), _candidates[0])

DATASET_NAMES = {
    1: "Dataset001_WHSCT",
    2: "Dataset002_WHSMRI",
}

CLASS_NAMES = {
    1: "Myo",
    2: "LA",
    3: "LV",
    4: "RA",
    5: "RV",
    6: "AO",
    7: "PA",
}


def dice_score(pred, gt, label):
    p = (pred == label)
    g = (gt == label)
    inter = np.logical_and(p, g).sum()
    denom = p.sum() + g.sum()
    if denom == 0:
        return np.nan
    return 2.0 * inter / denom


def get_surface_voxels(mask):
    eroded = binary_erosion(mask)
    surface = mask & ~eroded
    return surface


def hausdorff_distance_95(pred, gt, label, spacing):
    p = (pred == label)
    g = (gt == label)

    if p.sum() == 0 or g.sum() == 0:
        return np.nan

    p_surface = get_surface_voxels(p)
    g_surface = get_surface_voxels(g)

    if p_surface.sum() == 0 or g_surface.sum() == 0:
        p_surface = p
        g_surface = g

    dt_gt = distance_transform_edt(~g, sampling=spacing)
    dt_pred = distance_transform_edt(~p, sampling=spacing)

    dists_pred_to_gt = dt_gt[p_surface]
    dists_gt_to_pred = dt_pred[g_surface]

    all_dists = np.concatenate([dists_pred_to_gt, dists_gt_to_pred])
    return np.percentile(all_dists, 95)


def run_inference(dataset_id, trainer, checkpoint, fold=0):
    dataset_name = DATASET_NAMES[dataset_id]
    holdout_images = os.path.join(PROJECT_ROOT, "internal_val", dataset_name, "images")
    output_dir = os.path.join(
        PROJECT_ROOT, "internal_val", dataset_name,
        f"predictions_{trainer}_{checkpoint.replace('.pth','')}"
    )
    os.makedirs(output_dir, exist_ok=True)

    cmd = [
        "nnUNetv2_predict",
        "-i", holdout_images,
        "-o", output_dir,
        "-d", str(dataset_id),
        "-c", "3d_fullres",
        "-f", str(fold),
        "-tr", trainer,
        "-chk", checkpoint,
    ]
    print(f"\nRunning inference:\n  {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)

    return output_dir


def evaluate(dataset_id, trainer, checkpoint, fold=0, skip_inference=False):
    dataset_name = DATASET_NAMES[dataset_id]
    labels_dir = os.path.join(PROJECT_ROOT, "internal_val", dataset_name, "labels")

    if skip_inference:
        pred_dir = os.path.join(
            PROJECT_ROOT, "internal_val", dataset_name,
            f"predictions_{trainer}_{checkpoint.replace('.pth','')}"
        )
        print(f"Skipping inference, using existing predictions in {pred_dir}")
    else:
        pred_dir = run_inference(dataset_id, trainer, checkpoint, fold)

    label_files = sorted([f for f in os.listdir(labels_dir) if f.endswith(".nii.gz")])

    all_dice = {c: [] for c in CLASS_NAMES}
    all_hd95 = {c: [] for c in CLASS_NAMES}

    for lf in label_files:
        case_id = lf.replace(".nii.gz", "")
        pred_path = os.path.join(pred_dir, lf)
        gt_path = os.path.join(labels_dir, lf)

        if not os.path.exists(pred_path):
            print(f"[WARN] Missing prediction for {case_id} — skipping")
            continue

        pred_img = nib.load(pred_path)
        gt_img = nib.load(gt_path)
        pred = pred_img.get_fdata().astype(np.uint8)
        gt = gt_img.get_fdata().astype(np.uint8)
        spacing = gt_img.header.get_zooms()[:3]

        for label, name in CLASS_NAMES.items():
            d = dice_score(pred, gt, label)
            h = hausdorff_distance_95(pred, gt, label, spacing)
            if not np.isnan(d):
                all_dice[label].append(d)
            if not np.isnan(h):
                all_hd95[label].append(h)

        print(f"  {case_id}: done")

    print(f"\n{'='*70}")
    print(f"RESULTS — {dataset_name} | trainer={trainer} | checkpoint={checkpoint}")
    print(f"{'='*70}")
    print(f"{'Class':<8}{'Mean DSC':<12}{'Mean HD95 (mm)':<18}{'N cases'}")

    summary = {}
    for label, name in CLASS_NAMES.items():
        dices = all_dice[label]
        hds = all_hd95[label]
        mean_dsc = np.mean(dices) if dices else float('nan')
        mean_hd = np.mean(hds) if hds else float('nan')
        print(f"{name:<8}{mean_dsc:<12.4f}{mean_hd:<18.4f}{len(dices)}")
        summary[name] = {"mean_dsc": float(mean_dsc), "mean_hd95": float(mean_hd), "n": len(dices)}

    overall_dsc = np.nanmean([np.mean(all_dice[l]) if all_dice[l] else np.nan for l in CLASS_NAMES])
    overall_hd = np.nanmean([np.mean(all_hd95[l]) if all_hd95[l] else np.nan for l in CLASS_NAMES])
    print(f"{'-'*70}")
    print(f"{'OVERALL':<8}{overall_dsc:<12.4f}{overall_hd:<18.4f}")

    summary["OVERALL"] = {"mean_dsc": float(overall_dsc), "mean_hd95": float(overall_hd)}

    results_path = os.path.join(
        PROJECT_ROOT, "internal_val", dataset_name,
        f"results_{trainer}_{checkpoint.replace('.pth','')}.json"
    )
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=int, required=True, choices=[1, 2])
    parser.add_argument("--trainer", type=str, required=True,
                         choices=["nnUNetTrainer", "nnUNetTrainerProgRand"])
    parser.add_argument("--checkpoint", type=str, default="checkpoint_best.pth")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--skip_inference", action="store_true",
                         help="Reuse existing predictions instead of re-running inference")
    args = parser.parse_args()

    evaluate(args.dataset, args.trainer, args.checkpoint, args.fold, args.skip_inference)


if __name__ == "__main__":
    main()
