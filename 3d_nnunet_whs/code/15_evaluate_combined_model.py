"""
15_evaluate_combined_model.py — Evaluate a Dataset003_WHSCombined-trained
model SEPARATELY on the CT holdout (center G) and MRI holdout (center E).

Unlike the separate-modality models, this combined model expects
PRE-NORMALIZED input (NoNormalization scheme) — CT clipped/scaled to
[0,1] via HU windowing, MRI z-scored and scaled to [0,1] — matching
exactly what 14_build_combined_dataset.py did for training data.

We must apply the SAME pre-normalization to the holdout images before
running inference, otherwise the model receives out-of-distribution
input it was never trained on.

Usage:
  python 15_evaluate_combined_model.py --trainer nnUNetTrainer --checkpoint checkpoint_best.pth
  python 15_evaluate_combined_model.py --trainer nnUNetTrainerProgRand --checkpoint checkpoint_best.pth
"""
import os
import json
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

WORK_DIR = os.path.join(PROJECT_ROOT, "internal_val", "Dataset003_WHSCombined_eval")

CLASS_NAMES = {1: "Myo", 2: "LA", 3: "LV", 4: "RA", 5: "RV", 6: "AO", 7: "PA"}


def normalize_ct(data):
    clipped = np.clip(data, -200, 500)
    return ((clipped + 200) / 700.0).astype(np.float32)


def normalize_mri(data):
    mean = data.mean()
    std = data.std() + 1e-8
    z = (data - mean) / std
    z_clipped = np.clip(z, -3, 3)
    return ((z_clipped + 3) / 6.0).astype(np.float32)


def prepare_normalized_holdout(images_dir, normalize_fn, out_dir, label):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted([f for f in os.listdir(images_dir) if f.endswith(".nii.gz")])
    print(f"[{label}] Pre-normalizing {len(files)} holdout images...")

    for f in files:
        img = nib.load(os.path.join(images_dir, f))
        data = img.get_fdata().astype(np.float32)
        normalized = normalize_fn(data)

        out_img = nib.Nifti1Image(normalized, img.affine, img.header)
        out_img.header.set_data_dtype(np.float32)

        case_base = f.replace(".nii.gz", "").replace("_image", "")
        out_name = f"{case_base}_0000.nii.gz"
        nib.save(out_img, os.path.join(out_dir, out_name))

    print(f"[{label}] Done -> {out_dir}")
    return out_dir


def run_inference(input_dir, output_dir, trainer, checkpoint, fold=0):
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "nnUNetv2_predict",
        "-i", input_dir,
        "-o", output_dir,
        "-d", "3",
        "-c", "3d_fullres",
        "-f", str(fold),
        "-tr", trainer,
        "-chk", checkpoint,
    ]
    print(f"\nRunning inference:\n  {' '.join(cmd)}\n")
    subprocess.run(cmd, check=True)
    return output_dir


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
        # Prediction files may be saved with the _0000 channel suffix
        # still attached (e.g. G_Case7001_0000.nii.gz) even though the
        # label file has no suffix (G_Case7001.nii.gz). Try both.
        case_base = lf.replace(".nii.gz", "")
        candidate_paths = [
            os.path.join(pred_dir, lf),                          # exact match
            os.path.join(pred_dir, f"{case_base}_0000.nii.gz"),  # with suffix
        ]
        pred_path = next((p for p in candidate_paths if os.path.exists(p)), None)
        gt_path = os.path.join(labels_dir, lf)

        if pred_path is None:
            print(f"[WARN] Missing prediction for {lf} (tried: {candidate_paths})")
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
        summary[name] = {"mean_dsc": float(mean_dsc), "mean_hd95": float(mean_hd), "n": len(dices)}

    overall_dsc = np.nanmean([np.mean(all_dice[l]) if all_dice[l] else np.nan for l in CLASS_NAMES])
    overall_hd = np.nanmean([np.mean(all_hd95[l]) if all_hd95[l] else np.nan for l in CLASS_NAMES])
    print(f"{'-'*70}")
    print(f"{'OVERALL':<8}{overall_dsc:<12.4f}{overall_hd:<18.4f}")
    summary["OVERALL"] = {"mean_dsc": float(overall_dsc), "mean_hd95": float(overall_hd)}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", required=True,
                         choices=["nnUNetTrainer", "nnUNetTrainerProgRand",
                                  "nnUNetTrainerProgRandSame", "nnUNetTrainerGIN", "VoxTellTrainer", "VoxTellTrainerGIN", "VoxTellTrainerGINclDice", "VoxTellTrainerGINLoRA"])
    parser.add_argument("--checkpoint", default="checkpoint_best.pth")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--skip_normalize", action="store_true")
    parser.add_argument("--skip_inference", action="store_true")
    args = parser.parse_args()

    ct_norm_dir = os.path.join(WORK_DIR, "ct_normalized")
    mri_norm_dir = os.path.join(WORK_DIR, "mri_normalized")
    ct_pred_dir = os.path.join(WORK_DIR, f"ct_predictions_{args.trainer}")
    mri_pred_dir = os.path.join(WORK_DIR, f"mri_predictions_{args.trainer}")

    if not args.skip_normalize:
        prepare_normalized_holdout(CT_HOLDOUT_IMAGES, normalize_ct, ct_norm_dir, "CT")
        prepare_normalized_holdout(MRI_HOLDOUT_IMAGES, normalize_mri, mri_norm_dir, "MRI")
    else:
        print("Skipping normalization, reusing existing normalized images.")

    if not args.skip_inference:
        run_inference(ct_norm_dir, ct_pred_dir, args.trainer, args.checkpoint, args.fold)
        run_inference(mri_norm_dir, mri_pred_dir, args.trainer, args.checkpoint, args.fold)
    else:
        print("Skipping inference, reusing existing predictions.")

    ct_summary = evaluate_modality(ct_pred_dir, CT_HOLDOUT_LABELS, f"Combined model ({args.trainer}) on CT holdout (center G)")
    mri_summary = evaluate_modality(mri_pred_dir, MRI_HOLDOUT_LABELS, f"Combined model ({args.trainer}) on MRI holdout (center E)")

    results_path = os.path.join(WORK_DIR, f"results_{args.trainer}_{args.checkpoint.replace('.pth','')}.json")
    with open(results_path, "w") as f:
        json.dump({"CT": ct_summary, "MRI": mri_summary}, f, indent=2)
    print(f"\nFull results saved to {results_path}")

    print(f"\n{'='*70}")
    print(f"SUMMARY - Combined model ({args.trainer})")
    print(f"{'='*70}")
    print(f"  CT  overall: DSC={ct_summary['OVERALL']['mean_dsc']:.4f}  HD95={ct_summary['OVERALL']['mean_hd95']:.4f}")
    print(f"  MRI overall: DSC={mri_summary['OVERALL']['mean_dsc']:.4f}  HD95={mri_summary['OVERALL']['mean_hd95']:.4f}")
    print(f"  min(CT,MRI) DSC = {min(ct_summary['OVERALL']['mean_dsc'], mri_summary['OVERALL']['mean_dsc']):.4f}")


if __name__ == "__main__":
    main()