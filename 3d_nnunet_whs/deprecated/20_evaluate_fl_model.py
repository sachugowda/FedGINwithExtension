"""
20_evaluate_fl_model.py — Evaluate an FL global model checkpoint (raw
network state_dict, saved by 19_fl_simulation.py) on the TRUE held-out
centers G (CT) and E (MRI).

Usage:
  python 20_evaluate_fl_model.py --checkpoint global_model_BEST.pth --run_name FL_FedAvg_baseline
"""
import os
import sys
import argparse
import json
import numpy as np
import torch
import nibabel as nib
from scipy.ndimage import distance_transform_edt, binary_erosion

_candidates = [
    "/mnt/scratch1/sachindu/CARE-WHS-2026",
    "/mnt/scratch1/sachindu/FL-ALLDATA/CARE-WHS-2026",
]
PROJECT_ROOT = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])

os.environ["nnUNet_raw"] = os.path.join(PROJECT_ROOT, "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = os.path.join(PROJECT_ROOT, "nnUNet_preprocessed")
os.environ["nnUNet_results"] = os.path.join(PROJECT_ROOT, "nnUNet_results")
os.environ["nnUNet_compile"] = "false"

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from batchgenerators.utilities.file_and_folder_operations import load_json, join

REFERENCE_DATASET = "Dataset002_WHSMRI"

CT_HOLDOUT_IMAGES = os.path.join(PROJECT_ROOT, "internal_val", "Dataset001_WHSCT", "images")
CT_HOLDOUT_LABELS = os.path.join(PROJECT_ROOT, "internal_val", "Dataset001_WHSCT", "labels")
MRI_HOLDOUT_IMAGES = os.path.join(PROJECT_ROOT, "internal_val", "Dataset002_WHSMRI", "images")
MRI_HOLDOUT_LABELS = os.path.join(PROJECT_ROOT, "internal_val", "Dataset002_WHSMRI", "labels")

LABEL_MAPPING_PATH = os.path.join(PROJECT_ROOT, "code", "label_mapping.json")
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


def build_predictor(checkpoint_path, device):
    """
    Most robust approach: load a REAL, proven-working nnU-Net checkpoint
    (from the reference dataset's own training), and swap ONLY the
    network_weights with our FL-trained weights. This guarantees every
    other key/structure exactly matches what nnUNetPredictor expects,
    since we're not trying to reconstruct the format ourselves.
    """
    reference_checkpoint_path = "/mnt/scratch1/sachindu/backup_ds002_fold0/checkpoint_best.pth"

    real_ckpt = torch.load(reference_checkpoint_path, map_location="cpu", weights_only=False)

    fl_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    fl_state_dict = fl_ckpt["network_weights"]

    # Swap ONLY the weights — everything else (plans, dataset_json,
    # trainer_name, init_args) stays exactly as the real checkpoint had it
    real_ckpt["network_weights"] = fl_state_dict

    fake_folder = os.path.join("/tmp", f"fl_fake_model_folder_{os.getpid()}")
    fold_folder = os.path.join(fake_folder, "fold_0")
    os.makedirs(fold_folder, exist_ok=True)

    preprocessed_folder = join(os.environ["nnUNet_preprocessed"], REFERENCE_DATASET)
    dataset_json = load_json(join(preprocessed_folder, "dataset.json"))
    plans = load_json(join(preprocessed_folder, "nnUNetPlans.json"))

    with open(os.path.join(fake_folder, "dataset.json"), "w") as f:
        json.dump(dataset_json, f)
    with open(os.path.join(fake_folder, "plans.json"), "w") as f:
        json.dump(plans, f)

    torch.save(real_ckpt, os.path.join(fold_folder, "checkpoint_final.pth"))

    predictor = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
        device=device, verbose=False, verbose_preprocessing=False, allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        fake_folder, use_folds=(0,), checkpoint_name="checkpoint_final.pth"
    )

    return predictor, fl_ckpt.get("round"), fl_ckpt.get("min_val_dice")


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


def load_inverse_mapping():
    with open(LABEL_MAPPING_PATH) as f:
        mapping = json.load(f)
    return {int(k): v for k, v in mapping["inverse"].items()}


def run_inference_and_evaluate(predictor, images_dir, labels_dir, normalize_fn, tag, out_csv=None):
    files = sorted([f for f in os.listdir(images_dir) if f.endswith(".nii.gz")])
    all_dice = {c: [] for c in CLASS_NAMES}
    all_hd95 = {c: [] for c in CLASS_NAMES}
    rows = []

    for fname in files:
        img_path = os.path.join(images_dir, fname)
        case_base = fname.replace("_0000.nii.gz", "").replace(".nii.gz", "")
        label_path = os.path.join(labels_dir, f"{case_base}.nii.gz")
        if not os.path.exists(label_path):
            continue

        img_nii = nib.load(img_path)
        data = img_nii.get_fdata().astype(np.float32)
        normalized = normalize_fn(data)

        img_for_predict = normalized[None]
        props = {"spacing": img_nii.header.get_zooms()[:3]}

        pred = predictor.predict_single_npy_array(img_for_predict, props, None, None, False)

        gt_nii = nib.load(label_path)
        gt = gt_nii.get_fdata().astype(np.uint8)
        spacing = gt_nii.header.get_zooms()[:3]

        for label, name in CLASS_NAMES.items():
            d = dice_score(pred, gt, label)
            h = hausdorff_distance_95(pred, gt, label, spacing)
            rows.append([case_base, name, d, h, int((pred == label).sum() == 0), int((gt == label).sum() == 0)])
            if not np.isnan(d):
                all_dice[label].append(d)
            if not np.isnan(h):
                all_hd95[label].append(h)

        print(f"  [{tag}] {case_base}: done")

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
    if out_csv:
        import csv
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case", "structure", "dsc", "hd95", "pred_empty", "gt_empty"])
            w.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--checkpoint", default="global_model_BEST.pth")
    parser.add_argument("--raw_input", action="store_true",
                        help="Feed raw images; nnU-Net applies the plan normalization (matches FL client training).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(os.environ["nnUNet_results"], "FL_experiments", args.run_name, args.checkpoint)

    print(f"Loading FL checkpoint: {ckpt_path}")
    predictor, round_num, min_val_dice = build_predictor(ckpt_path, device)
    print(f"Round: {round_num}  |  min_val_dice at save time: {min_val_dice}")

    ct_summary = run_inference_and_evaluate(
        predictor, CT_HOLDOUT_IMAGES, CT_HOLDOUT_LABELS, (lambda x: x) if args.raw_input else normalize_ct, "CT holdout (center G)",
        out_csv=os.path.join(os.environ["nnUNet_results"], "FL_experiments", args.run_name, f"per_patient_CT_{'raw' if args.raw_input else 'default'}.csv")
    )
    mri_summary = run_inference_and_evaluate(
        predictor, MRI_HOLDOUT_IMAGES, MRI_HOLDOUT_LABELS, (lambda x: x) if args.raw_input else normalize_mri, "MRI holdout (center E)",
        out_csv=os.path.join(os.environ["nnUNet_results"], "FL_experiments", args.run_name, f"per_patient_MRI_{'raw' if args.raw_input else 'default'}.csv")
    )

    out_dir = os.path.join(os.environ["nnUNet_results"], "FL_experiments", args.run_name)
    results_path = os.path.join(out_dir, f"holdout_results_{args.checkpoint.replace('.pth','')}{'_rawinput' if args.raw_input else ''}.json")
    with open(results_path, "w") as f:
        json.dump({"round": round_num, "CT": ct_summary, "MRI": mri_summary}, f, indent=2)

    print(f"\n{'='*70}")
    print(f"SUMMARY - FL {args.run_name} (round {round_num})")
    print(f"{'='*70}")
    print(f"  CT  overall: DSC={ct_summary['OVERALL']['mean_dsc']:.4f}  HD95={ct_summary['OVERALL']['mean_hd95']:.4f}")
    print(f"  MRI overall: DSC={mri_summary['OVERALL']['mean_dsc']:.4f}  HD95={mri_summary['OVERALL']['mean_hd95']:.4f}")
    print(f"  min(CT,MRI) DSC = {min(ct_summary['OVERALL']['mean_dsc'], mri_summary['OVERALL']['mean_dsc']):.4f}")
    print(f"\nFull results saved to {results_path}")


if __name__ == "__main__":
    main()