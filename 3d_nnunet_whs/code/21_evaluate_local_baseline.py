"""
21_evaluate_local_baseline.py — Evaluate a LOCAL-ONLY baseline model
(trained on a single center, no collaboration) on BOTH the CT holdout
(center G) and MRI holdout (center E).

Usage:
  python 21_evaluate_local_baseline.py --dataset_id 5 --model_name CT_A_only
  python 21_evaluate_local_baseline.py --dataset_id 6 --model_name CT_B_only
"""
import os
import argparse
import subprocess
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, binary_erosion

_candidates = [
    "/mnt/scratch1/sachindu/CARE-WHS-2026",
    "/mnt/scratch1/sachindu/FL-ALLDATA/CARE-WHS-2026",
]
PROJECT_ROOT = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])

CT_HOLDOUT_IMAGES = os.path.join(PROJECT_ROOT, "internal_val", "Dataset001_WHSCT", "images")
CT_HOLDOUT_LABELS = os.path.join(PROJECT_ROOT, "internal_val", "Dataset001_WHSCT", "labels")
MRI_HOLDOUT_IMAGES = os.path.join(PROJECT_ROOT, "internal_val", "Dataset002_WHSMRI", "images")
MRI_HOLDOUT_LABELS = os.path.join(PROJECT_ROOT, "internal_val", "Dataset002_WHSMRI", "labels")

CLASS_NAMES = {1: "Myo", 2: "LA", 3: "LV", 4: "RA", 5: "RV", 6: "AO", 7: "PA"}


def run_inference(dataset_id, input_dir, output_dir, trainer="nnUNetTrainer", checkpoint="checkpoint_best.pth", fold=0):
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "nnUNetv2_predict", "-i", input_dir, "-o", output_dir,
        "-d", str(dataset_id), "-c", "3d_fullres", "-f", str(fold),
        "-tr", trainer, "-chk", checkpoint,
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def dice_score(pred, gt, label):
    p = (pred == label)
    g = (gt == label)
    inter = np.logical_and(p, g).sum()
    denom = p.sum() + g.sum()
    return np.nan if denom == 0 else 2.0 * inter / denom


def get_surface_voxels(mask):
    return mask & ~binary_erosion(mask)


def hausdorff_distance_95(pred, gt, label, spacing):
    p = (pred == label)
    g = (gt == label)
    if p.sum() == 0 or g.sum() == 0:
        return np.nan
    p_surface = get_surface_voxels(p)
    g_surface = get_surface_voxels(g)
    if p_surface.sum() == 0 or g_surface.sum() == 0:
        p_surface, g_surface = p, g
    dt_gt = distance_transform_edt(~g, sampling=spacing)
    dt_pred = distance_transform_edt(~p, sampling=spacing)
    dists = np.concatenate([dt_gt[p_surface], dt_pred[g_surface]])
    return np.percentile(dists, 95)


def evaluate_modality(pred_dir, labels_dir, tag):
    label_files = sorted([f for f in os.listdir(labels_dir) if f.endswith(".nii.gz")])
    all_dice = {c: [] for c in CLASS_NAMES}
    all_hd95 = {c: [] for c in CLASS_NAMES}

    for lf in label_files:
        case_base = lf.replace(".nii.gz", "")
        candidates = [
            os.path.join(pred_dir, lf),
            os.path.join(pred_dir, f"{case_base}_0000.nii.gz"),
        ]
        pred_path = next((p for p in candidates if os.path.exists(p)), None)
        gt_path = os.path.join(labels_dir, lf)

        if pred_path is None:
            print(f"[WARN] Missing prediction for {lf}")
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
    print(f"RESULTS - {tag}")
    print(f"{'='*70}")
    print(f"{'Class':<8}{'Mean DSC':<12}{'Mean HD95 (mm)':<18}{'N cases'}")

    summary = {}
    for label, name in CLASS_NAMES.items():
        dices, hds = all_dice[label], all_hd95[label]
        mean_dsc = np.mean(dices) if dices else float('nan')
        mean_hd = np.mean(hds) if hds else float('nan')
        print(f"{name:<8}{mean_dsc:<12.4f}{mean_hd:<18.4f}{len(dices)}")
        summary[name] = {"mean_dsc": float(mean_dsc), "mean_hd95": float(mean_hd)}

    overall_dsc = np.nanmean([np.mean(all_dice[l]) if all_dice[l] else np.nan for l in CLASS_NAMES])
    overall_hd = np.nanmean([np.mean(all_hd95[l]) if all_hd95[l] else np.nan for l in CLASS_NAMES])
    print(f"{'-'*70}")
    print(f"{'OVERALL':<8}{overall_dsc:<12.4f}{overall_hd:<18.4f}")
    summary["OVERALL"] = {"mean_dsc": float(overall_dsc), "mean_hd95": float(overall_hd)}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", type=int, required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--trainer", default="nnUNetTrainer")
    parser.add_argument("--checkpoint", default="checkpoint_best.pth")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()

    work_dir = os.path.join(PROJECT_ROOT, "internal_val", f"local_baseline_{args.model_name}_eval")
    ct_pred_dir = os.path.join(work_dir, "ct_predictions")
    mri_pred_dir = os.path.join(work_dir, "mri_predictions")

    print(f"\n=== Evaluating {args.model_name} (Dataset{args.dataset_id:03d}) on CT holdout ===")
    run_inference(args.dataset_id, CT_HOLDOUT_IMAGES, ct_pred_dir, args.trainer, args.checkpoint, args.fold)
    ct_summary = evaluate_modality(ct_pred_dir, CT_HOLDOUT_LABELS, f"{args.model_name} on CT holdout (center G)")

    print(f"\n=== Evaluating {args.model_name} (Dataset{args.dataset_id:03d}) on MRI holdout ===")
    run_inference(args.dataset_id, MRI_HOLDOUT_IMAGES, mri_pred_dir, args.trainer, args.checkpoint, args.fold)
    mri_summary = evaluate_modality(mri_pred_dir, MRI_HOLDOUT_LABELS, f"{args.model_name} on MRI holdout (center E)")

    print(f"\n{'='*70}")
    print(f"SUMMARY - {args.model_name}")
    print(f"{'='*70}")
    print(f"  CT  overall: DSC={ct_summary['OVERALL']['mean_dsc']:.4f}  HD95={ct_summary['OVERALL']['mean_hd95']:.4f}")
    print(f"  MRI overall: DSC={mri_summary['OVERALL']['mean_dsc']:.4f}  HD95={mri_summary['OVERALL']['mean_hd95']:.4f}")
    print(f"  min(CT,MRI) DSC = {min(ct_summary['OVERALL']['mean_dsc'], mri_summary['OVERALL']['mean_dsc']):.4f}")

    import json
    results_path = os.path.join(work_dir, f"results_{args.model_name}.json")
    with open(results_path, "w") as f:
        json.dump({"model_name": args.model_name, "dataset_id": args.dataset_id,
                    "CT": ct_summary, "MRI": mri_summary}, f, indent=2)
    print(f"\nFull results saved to: {results_path}")


if __name__ == "__main__":
    main()