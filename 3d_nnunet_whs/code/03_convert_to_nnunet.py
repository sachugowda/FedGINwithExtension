"""
Convert CARE-WHS 2026 data into nnU-Net v2 raw dataset format.

Creates:
  Dataset001_WHSCT  -> CT modality
  Dataset002_WHSMRI -> MRI modality

Two modes:
  --mode holdout : train on some centers, hold out ONE center entirely for
                   honest internal validation (mimics unseen test centers).
                   CT:  train = A + B         | holdout = G
                   MRI: train = CD            | holdout = E
  --mode full    : use ALL available cases for training (for final submission
                   model, after you've validated your pipeline with holdout mode).

Usage:
  python 03_convert_to_nnunet.py --mode holdout
  python 03_convert_to_nnunet.py --mode full
"""
import os
import shutil
import glob
import argparse
import json
import nibabel as nib
import numpy as np

# ---------------------------------------------------------------------------
# Paths — adjust if your project root differs
# ---------------------------------------------------------------------------
PROJECT_ROOT = "/mnt/scratch1/sachindu/CARE-WHS-2026"
TRAIN_ROOT   = os.path.join(PROJECT_ROOT, "data", "Wholeheart_Train_Dataset")
NNUNET_RAW   = os.path.join(PROJECT_ROOT, "nnUNet_raw")

CT_FOLDERS  = {"A": "A_ct_train", "B": "B_ct_train", "G": "G_ct_train"}
MRI_FOLDERS = {"CD": "CD_mr_train", "E": "E_mr_train"}

# ---------------------------------------------------------------------------
# Label remapping — challenge label values -> nnU-Net contiguous class indices
# Keep this mapping saved — you MUST reverse it before submitting predictions.
# ---------------------------------------------------------------------------
LABEL_MAP = {
    0:   0,   # background
    205: 1,   # Myo
    420: 2,   # LA
    500: 3,   # LV
    550: 4,   # RA
    600: 5,   # RV
    820: 6,   # AO
    850: 7,   # PA
}
LABEL_MAP_INVERSE = {v: k for k, v in LABEL_MAP.items()}

LABEL_NAMES = {
    "background": 0,
    "Myo": 1,
    "LA": 2,
    "LV": 3,
    "RA": 4,
    "RV": 5,
    "AO": 6,
    "PA": 7,
}


def remap_label_file(src_path, dst_path):
    """Load a label nii.gz, remap values, save to dst_path."""
    img = nib.load(src_path)
    data = img.get_fdata().astype(np.int16)
    remapped = np.zeros_like(data)
    for orig_val, new_val in LABEL_MAP.items():
        remapped[data == orig_val] = new_val
    out_img = nib.Nifti1Image(remapped.astype(np.uint8), img.affine, img.header)
    out_img.set_data_dtype(np.uint8)
    nib.save(out_img, dst_path)


def collect_cases(folder_path):
    """Return sorted list of case IDs (e.g. 'Case1001') found in a folder."""
    images = sorted(glob.glob(os.path.join(folder_path, "*_image.nii.gz")))
    case_ids = [os.path.basename(f).replace("_image.nii.gz", "") for f in images]
    return case_ids


def build_dataset(dataset_id, dataset_name, modality_folders, train_centers, holdout_center, mode):
    """
    dataset_id: e.g. 1
    dataset_name: e.g. 'WHSCT'
    modality_folders: dict of center_label -> folder_name
    train_centers: list of center labels to use for nnU-Net training
    holdout_center: center label to hold out (only used in 'holdout' mode), or None
    """
    ds_folder_name = f"Dataset{dataset_id:03d}_{dataset_name}"
    ds_root = os.path.join(NNUNET_RAW, ds_folder_name)
    images_tr = os.path.join(ds_root, "imagesTr")
    labels_tr = os.path.join(ds_root, "labelsTr")

    os.makedirs(images_tr, exist_ok=True)
    os.makedirs(labels_tr, exist_ok=True)

    # Separate holdout folder (kept OUTSIDE nnU-Net raw, used for manual eval)
    holdout_root = os.path.join(PROJECT_ROOT, "internal_val", ds_folder_name)
    if mode == "holdout" and holdout_center is not None:
        os.makedirs(os.path.join(holdout_root, "images"), exist_ok=True)
        os.makedirs(os.path.join(holdout_root, "labels"), exist_ok=True)

    n_train = 0
    n_holdout = 0

    for center_label, folder_name in modality_folders.items():
        folder_path = os.path.join(TRAIN_ROOT, folder_name)
        case_ids = collect_cases(folder_path)

        use_for_training = (mode == "full") or (center_label in train_centers)
        use_for_holdout   = (mode == "holdout") and (center_label == holdout_center)

        if not use_for_training and not use_for_holdout:
            continue

        for case_id in case_ids:
            img_src   = os.path.join(folder_path, f"{case_id}_image.nii.gz")
            label_src = os.path.join(folder_path, f"{case_id}_label.nii.gz")

            if not os.path.exists(img_src) or not os.path.exists(label_src):
                print(f"[WARN] Missing pair for {case_id} in {folder_name} — skipping")
                continue

            if use_for_training:
                # nnU-Net naming convention: caseID_0000.nii.gz for channel 0
                img_dst   = os.path.join(images_tr, f"{center_label}_{case_id}_0000.nii.gz")
                label_dst = os.path.join(labels_tr, f"{center_label}_{case_id}.nii.gz")
                shutil.copy(img_src, img_dst)
                remap_label_file(label_src, label_dst)
                n_train += 1

            elif use_for_holdout:
                img_dst   = os.path.join(holdout_root, "images", f"{center_label}_{case_id}_0000.nii.gz")
                label_dst = os.path.join(holdout_root, "labels", f"{center_label}_{case_id}.nii.gz")
                shutil.copy(img_src, img_dst)
                remap_label_file(label_src, label_dst)
                n_holdout += 1

    # Write dataset.json
    dataset_json = {
        "channel_names": {"0": "CT" if "CT" in dataset_name else "MRI"},
        "labels": {
            "background": 0,
            "Myo": 1,
            "LA": 2,
            "LV": 3,
            "RA": 4,
            "RV": 5,
            "AO": 6,
            "PA": 7,
        },
        "numTraining": n_train,
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(ds_root, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"\n=== {ds_folder_name} ({mode} mode) ===")
    print(f"  Training cases : {n_train}")
    if mode == "holdout":
        print(f"  Holdout cases  : {n_holdout}  (saved to {holdout_root})")
    print(f"  dataset.json written to {ds_root}/dataset.json")

    return n_train, n_holdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["holdout", "full"], required=True)
    args = parser.parse_args()

    os.makedirs(NNUNET_RAW, exist_ok=True)

    print(f"\n########## Building datasets in '{args.mode}' mode ##########")

    # --- CT dataset ---
    build_dataset(
        dataset_id=1,
        dataset_name="WHSCT",
        modality_folders=CT_FOLDERS,
        train_centers=["A", "B"],       # used only in holdout mode
        holdout_center="G",             # used only in holdout mode
        mode=args.mode,
    )

    # --- MRI dataset ---
    build_dataset(
        dataset_id=2,
        dataset_name="WHSMRI",
        modality_folders=MRI_FOLDERS,
        train_centers=["CD"],           # used only in holdout mode
        holdout_center="E",             # used only in holdout mode
        mode=args.mode,
    )

    # Save label mapping for later reverse-mapping at inference time
    mapping_path = os.path.join(PROJECT_ROOT, "code", "label_mapping.json")
    os.makedirs(os.path.dirname(mapping_path), exist_ok=True)
    with open(mapping_path, "w") as f:
        json.dump({
            "forward": LABEL_MAP,
            "inverse": LABEL_MAP_INVERSE,
            "names": LABEL_NAMES,
        }, f, indent=2)
    print(f"\nLabel mapping saved to {mapping_path}")
    print("IMPORTANT: use the 'inverse' mapping to convert nnU-Net output back")
    print("to challenge label values (205, 420, 500, ...) before submission.")


if __name__ == "__main__":
    main()
