"""
14_build_combined_dataset.py — Phase 3: Build a combined CT+MRI nnU-Net
dataset with modality-aware pre-normalization, so a single model can be
trained on both modalities together.

Since nnU-Net auto-detects ONE normalization scheme per dataset, we must
pre-normalize CT and MRI to a common [0,1] range BEFORE nnU-Net's own
preprocessing, then tell nnU-Net to skip re-normalizing (use 'noNorm').

  CT:  clip [-200, 500] HU (cardiac window) -> [0,1]
  MRI: z-score per volume, clip [-3,3] -> [0,1]

Uses the SAME train/holdout split as before:
  Train: CT centers A+B (40), MRI center CD (20) -> 60 combined cases
  Holdout: CT center G (20), MRI center E (26) -> untouched, for final eval

Usage:
  python 14_build_combined_dataset.py
"""
import os
import glob
import json
import shutil
import numpy as np
import nibabel as nib

_candidates = [
    "/mnt/scratch1/sachindu/CARE-WHS-2026",
    "/mnt/scratch1/sachindu/FL-ALLDATA/CARE-WHS-2026",
]
PROJECT_ROOT = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])

CT_IMAGES_TR = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset001_WHSCT", "imagesTr")
CT_LABELS_TR = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset001_WHSCT", "labelsTr")
MRI_IMAGES_TR = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset002_WHSMRI", "imagesTr")
MRI_LABELS_TR = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset002_WHSMRI", "labelsTr")

OUT_DATASET_ID = 3
OUT_DATASET_NAME = f"Dataset{OUT_DATASET_ID:03d}_WHSCombined"
OUT_ROOT = os.path.join(PROJECT_ROOT, "nnUNet_raw", OUT_DATASET_NAME)
OUT_IMAGES_TR = os.path.join(OUT_ROOT, "imagesTr")
OUT_LABELS_TR = os.path.join(OUT_ROOT, "labelsTr")


def normalize_ct(data):
    clipped = np.clip(data, -200, 500)
    normalized = (clipped + 200) / 700.0
    return normalized.astype(np.float32)


def normalize_mri(data):
    mean = data.mean()
    std = data.std() + 1e-8
    z = (data - mean) / std
    z_clipped = np.clip(z, -3, 3)
    normalized = (z_clipped + 3) / 6.0
    return normalized.astype(np.float32)


def process_modality(images_dir, labels_dir, normalize_fn, modality_tag):
    os.makedirs(OUT_IMAGES_TR, exist_ok=True)
    os.makedirs(OUT_LABELS_TR, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(images_dir, "*_0000.nii.gz")))
    print(f"\n[{modality_tag}] Processing {len(image_files)} cases...")

    n_done = 0
    for img_path in image_files:
        fname = os.path.basename(img_path)
        case_base = fname.replace("_0000.nii.gz", "")
        label_path = os.path.join(labels_dir, f"{case_base}.nii.gz")

        if not os.path.exists(label_path):
            print(f"  [WARN] Missing label for {case_base} - skipping")
            continue

        img_nii = nib.load(img_path)
        data = img_nii.get_fdata().astype(np.float32)
        normalized = normalize_fn(data)

        out_case_id = f"{modality_tag}_{case_base}"

        out_img = nib.Nifti1Image(normalized, img_nii.affine, img_nii.header)
        out_img.header.set_data_dtype(np.float32)
        nib.save(out_img, os.path.join(OUT_IMAGES_TR, f"{out_case_id}_0000.nii.gz"))

        shutil.copy(label_path, os.path.join(OUT_LABELS_TR, f"{out_case_id}.nii.gz"))

        n_done += 1

    print(f"[{modality_tag}] Done: {n_done} cases processed")
    return n_done


def main():
    print(f"{'='*70}")
    print(f"Building combined dataset: {OUT_DATASET_NAME}")
    print(f"{'='*70}")

    n_ct = process_modality(CT_IMAGES_TR, CT_LABELS_TR, normalize_ct, "CT")
    n_mri = process_modality(MRI_IMAGES_TR, MRI_LABELS_TR, normalize_mri, "MRI")

    total = n_ct + n_mri

    dataset_json = {
        "channel_names": {"0": "noNorm"},
        "labels": {
            "background": 0, "Myo": 1, "LA": 2, "LV": 3,
            "RA": 4, "RV": 5, "AO": 6, "PA": 7,
        },
        "numTraining": total,
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(OUT_ROOT, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"\n{'='*70}")
    print(f"DONE. Combined dataset: {total} total cases (CT: {n_ct}, MRI: {n_mri})")
    print(f"Location: {OUT_ROOT}")
    print(f"dataset.json written with channel_names: 'noNorm' (pre-normalized)")
    print(f"\nNext steps:")
    print(f"  nnUNetv2_plan_and_preprocess -d {OUT_DATASET_ID} -c 3d_fullres --verify_dataset_integrity")
    print(f"  nnUNetv2_train {OUT_DATASET_ID} 3d_fullres 0 -tr nnUNetTrainerProgRand --npz")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
