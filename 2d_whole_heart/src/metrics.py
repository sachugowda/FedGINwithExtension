# =============================================================================
# src/metrics.py - Evaluation Metrics (2D Training, 3D Validation)
# =============================================================================
import numpy as np
from collections import defaultdict

import torch


def dice_score_2d(pred, target, num_classes=8, smooth=1e-5):
    """
    Compute Dice score for each class (2D - for training).

    Args:
        pred:   (B, C, H, W) - logits or probabilities
        target: (B, H, W)    - class indices
    Returns:
        dict: class_id -> Dice score
    """
    pred_classes = pred.argmax(dim=1)  # (B, H, W)
    dice_scores = {}

    for c in range(num_classes):
        pred_c = (pred_classes == c).float()
        target_c = (target == c).float()

        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()

        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_scores[c] = dice.item()

    return dice_scores


def dice_coefficient_3d(pred_volume, true_volume, num_classes=8, smooth=1e-5):
    """
    Compute 3D Dice score for a single volume.

    Args:
        pred_volume: (D, H, W) - predicted volume (class indices)
        true_volume: (D, H, W) - ground truth volume (class indices)
    Returns:
        dict: class_id -> Dice score
    """
    dice_scores = {}

    for c in range(num_classes):
        pred_c = (pred_volume == c).astype(np.float32)
        true_c = (true_volume == c).astype(np.float32)

        intersection = np.sum(pred_c * true_c)
        union = np.sum(pred_c) + np.sum(true_c)

        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_scores[c] = float(dice)

    return dice_scores


def evaluate_model_2d(model, dataloader, device, num_classes=8, label_names=None):
    """
    Evaluate model on 2D slices (for training metrics).
    Returns:
        dict with mean_dice, per_class_dice, and per-sample results.
    """
    model.eval()

    all_dice_scores = defaultdict(list)
    sample_results = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            case_ids = batch["case_id"]
            patient_ids = batch["patient_id"]
            slice_indices = batch["slice_idx"]

            outputs = model(images)

            for i in range(images.shape[0]):
                pred_i = outputs[i : i + 1]
                label_i = labels[i : i + 1]

                dice_dict = dice_score_2d(pred_i, label_i, num_classes)

                for c, score in dice_dict.items():
                    all_dice_scores[c].append(score)

                mean_dice = np.mean([dice_dict[c] for c in range(1, num_classes)])
                sample_results.append(
                    {
                        "case_id": case_ids[i],
                        "patient_id": patient_ids[i]
                        .item()
                        if torch.is_tensor(patient_ids[i])
                        else patient_ids[i],
                        "slice_idx": slice_indices[i]
                        .item()
                        if torch.is_tensor(slice_indices[i])
                        else slice_indices[i],
                        "mean_dice": mean_dice,
                        **{f"dice_class_{c}": dice_dict[c] for c in range(num_classes)},
                    }
                )

    per_class_dice = {}
    for c in range(num_classes):
        scores = all_dice_scores.get(c, [])
        per_class_dice[c] = float(np.mean(scores)) if scores else 0.0

    mean_dice = np.mean([per_class_dice[c] for c in range(1, num_classes)])

    return {
        "mean_dice": mean_dice,
        "per_class_dice": per_class_dice,
        "sample_results": sample_results,
    }


def evaluate_model_3d(model, dataloader, device, num_classes=8, label_names=None):
    """
    Evaluate model on 3D volumes (aggregate slices per patient).

    Steps:
      1. Group slices by patient_id.
      2. Stack slices into 3D volumes.
      3. Compute 3D Dice per patient.
      4. Average across patients.
    """
    model.eval()

    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            patient_ids = batch["patient_id"]
            slice_indices = batch["slice_idx"]

            outputs = model(images)

            pred_classes = outputs.argmax(dim=1).cpu().numpy()
            labels_np = labels.cpu().numpy()

            for i in range(images.shape[0]):
                patient_id = patient_ids[i]
                if torch.is_tensor(patient_id):
                    patient_id = patient_id.item()
                else:
                    patient_id = str(patient_id)

                slice_idx = slice_indices[i]
                if torch.is_tensor(slice_idx):
                    slice_idx = slice_idx.item()
                else:
                    slice_idx = int(slice_idx)

                patient_volumes[patient_id]["slices"][slice_idx] = pred_classes[i]
                patient_volumes[patient_id]["gt_slices"][slice_idx] = labels_np[i]

    patient_dice_scores = {}
    all_per_class_dice = defaultdict(list)

    for patient_id, data in patient_volumes.items():
        sorted_slices = sorted(data["slices"].keys())
        if not sorted_slices:
            continue

        pred_volume = np.stack([data["slices"][s] for s in sorted_slices], axis=0)
        gt_volume = np.stack([data["gt_slices"][s] for s in sorted_slices], axis=0)

        dice_dict = dice_coefficient_3d(pred_volume, gt_volume, num_classes)

        for c, score in dice_dict.items():
            all_per_class_dice[c].append(score)

        mean_dice = np.mean([dice_dict[c] for c in range(1, num_classes)])
        patient_dice_scores[patient_id] = {
            "mean_dice": mean_dice,
            **{f"dice_class_{c}": dice_dict[c] for c in range(num_classes)},
        }

    per_class_dice = {}
    for c in range(num_classes):
        scores = all_per_class_dice.get(c, [])
        per_class_dice[c] = float(np.mean(scores)) if scores else 0.0

    mean_dice = np.mean([per_class_dice[c] for c in range(1, num_classes)])

    return {
        "mean_dice": mean_dice,
        "per_class_dice": per_class_dice,
        "patient_results": patient_dice_scores,
    }


def print_evaluation_results(results, label_names=None, split_name="Validation"):
    """Print evaluation results in a formatted way."""
    print(f"\n{'=' * 50}")
    print(f"{split_name.upper()} RESULTS")
    print(f"{'=' * 50}")
    print(f"Mean Dice (excluding background): {results['mean_dice']:.4f}")
    print(f"\nPer-class Dice:")

    for c in range(len(results["per_class_dice"])):
        if label_names and c in label_names:
            class_name = label_names[c]
        else:
            class_name = f"Class {c}"
        print(f"  {class_name}: {results['per_class_dice'][c]:.4f}")


if __name__ == "__main__":
    pred = torch.randn(2, 8, 160, 160)
    target = torch.randint(0, 8, (2, 160, 160))

    dice_scores = dice_score_2d(pred, target)
    print("2D Dice scores per class:", dice_scores)

