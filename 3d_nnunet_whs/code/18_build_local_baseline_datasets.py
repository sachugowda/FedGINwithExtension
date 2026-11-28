"""
18_build_local_baseline_datasets.py — Build single-center local-only
baseline datasets: CT-A-only, CT-B-only, MRI-CD (already exists as-is).

Usage:
  python 18_build_local_baseline_datasets.py
"""
import os
import glob
import json
import shutil

_candidates = [
    "/mnt/scratch1/sachindu/CARE-WHS-2026",
    "/mnt/scratch1/sachindu/FL-ALLDATA/CARE-WHS-2026",
]
PROJECT_ROOT = next((c for c in _candidates if os.path.isdir(c)), _candidates[0])

SRC_CT_IMAGES = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset001_WHSCT", "imagesTr")
SRC_CT_LABELS = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset001_WHSCT", "labelsTr")
SRC_CT_DATASET_JSON = os.path.join(PROJECT_ROOT, "nnUNet_raw", "Dataset001_WHSCT", "dataset.json")


def build_single_center(center_prefix, out_dataset_id, out_dataset_name):
    out_root = os.path.join(PROJECT_ROOT, "nnUNet_raw", f"Dataset{out_dataset_id:03d}_{out_dataset_name}")
    out_images = os.path.join(out_root, "imagesTr")
    out_labels = os.path.join(out_root, "labelsTr")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_labels, exist_ok=True)

    image_files = sorted(glob.glob(os.path.join(SRC_CT_IMAGES, f"{center_prefix}_*_0000.nii.gz")))
    print(f"\n[{center_prefix}] Found {len(image_files)} cases")

    n_done = 0
    for img_path in image_files:
        fname = os.path.basename(img_path)
        case_base = fname.replace("_0000.nii.gz", "")
        label_path = os.path.join(SRC_CT_LABELS, f"{case_base}.nii.gz")

        if not os.path.exists(label_path):
            print(f"  [WARN] Missing label for {case_base} - skipping")
            continue

        shutil.copy(img_path, os.path.join(out_images, fname))
        shutil.copy(label_path, os.path.join(out_labels, f"{case_base}.nii.gz"))
        n_done += 1

    with open(SRC_CT_DATASET_JSON) as f:
        dataset_json = json.load(f)
    dataset_json["numTraining"] = n_done
    with open(os.path.join(out_root, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"[{center_prefix}] Done: {n_done} cases -> {out_root}")
    return n_done


def main():
    print("=" * 70)
    print("Building local-only single-center baseline datasets")
    print("=" * 70)

    n_a = build_single_center("A", 5, "WHSCT_CenterA")
    n_b = build_single_center("B", 6, "WHSCT_CenterB")

    print(f"\n{'='*70}")
    print(f"DONE.")
    print(f"  Dataset005_WHSCT_CenterA: {n_a} cases")
    print(f"  Dataset006_WHSCT_CenterB: {n_b} cases")
    print(f"  Dataset002_WHSMRI (existing, center CD): use as-is, no changes needed")
    print(f"\nNext steps:")
    print(f"  nnUNetv2_plan_and_preprocess -d 5 -c 3d_fullres --verify_dataset_integrity")
    print(f"  nnUNetv2_plan_and_preprocess -d 6 -c 3d_fullres --verify_dataset_integrity")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()