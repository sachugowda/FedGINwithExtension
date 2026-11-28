"""
12_evaluate_predictions_folder.py — Compute DSC + HD95 for ANY existing
prediction folder against the holdout ground truth labels. Used to
directly compare raw vs post-processed (connected-component cleaned)
predictions on the same holdout set.

Usage:
  python 12_evaluate_predictions_folder.py \\
      --pred_dir ../internal_val/Dataset002_WHSMRI/predictions_cleaned \\
      --labels_dir ../internal_val/Dataset002_WHSMRI/labels \\
      --tag "MRI cleaned"
"""
import os
import argparse
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, binary_erosion

CLASS_NAMES = {1: "Myo", 2: "LA", 3: "LV", 4: "RA", 5: "RV", 6: "AO", 7: "PA"}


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
    return mask & ~eroded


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--labels_dir", required=True)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    label_files = sorted([f for f in os.listdir(args.labels_dir) if f.endswith(".nii.gz")])

    all_dice = {c: [] for c in CLASS_NAMES}
    all_hd95 = {c: [] for c in CLASS_NAMES}

    for lf in label_files:
        pred_path = os.path.join(args.pred_dir, lf)
        gt_path = os.path.join(args.labels_dir, lf)

        if not os.path.exists(pred_path):
            print(f"[WARN] Missing prediction for {lf} — skipping")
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

    print(f"\n{'='*70}")
    print(f"RESULTS — {args.tag or args.pred_dir}")
    print(f"{'='*70}")
    print(f"{'Class':<8}{'Mean DSC':<12}{'Mean HD95 (mm)':<18}{'N cases'}")

    for label, name in CLASS_NAMES.items():
        dices = all_dice[label]
        hds = all_hd95[label]
        mean_dsc = np.mean(dices) if dices else float('nan')
        mean_hd = np.mean(hds) if hds else float('nan')
        print(f"{name:<8}{mean_dsc:<12.4f}{mean_hd:<18.4f}{len(dices)}")

    overall_dsc = np.nanmean([np.mean(all_dice[l]) if all_dice[l] else np.nan for l in CLASS_NAMES])
    overall_hd = np.nanmean([np.mean(all_hd95[l]) if all_hd95[l] else np.nan for l in CLASS_NAMES])
    print(f"{'-'*70}")
    print(f"{'OVERALL':<8}{overall_dsc:<12.4f}{overall_hd:<18.4f}")


if __name__ == "__main__":
    main()