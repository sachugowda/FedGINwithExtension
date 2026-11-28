# =============================================================================
# src/losses.py - Loss Functions for 2D WHS
# =============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss for multi-class segmentation (2D)."""

    def __init__(self, smooth=1e-5, include_background=False):
        super().__init__()
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) - logits for 2D slices
            target: (B, H, W) - class indices
        """
        num_classes = pred.shape[1]

        # Convert to probabilities
        pred = F.softmax(pred, dim=1)

        # One-hot encode target
        target_onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()

        # Skip background if specified
        start_idx = 0 if self.include_background else 1

        dice_scores = []
        for c in range(start_idx, num_classes):
            pred_c = pred[:, c]  # (B, H, W)
            target_c = target_onehot[:, c]  # (B, H, W)

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)

        return 1.0 - torch.stack(dice_scores).mean()


class CombinedLoss(nn.Module):
    """Combined Dice + Cross-Entropy Loss for 2D."""

    def __init__(self, dice_weight=0.5, ce_weight=0.5, class_weights=None, include_background=False):
        super().__init__()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.dice_loss = DiceLoss(include_background=include_background)

        if class_weights is not None:
            self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) - logits for 2D slices
            target: (B, H, W) - class indices
        """
        dice = self.dice_loss(pred, target)
        ce = self.ce_loss(pred, target)
        return self.dice_weight * dice + self.ce_weight * ce


def compute_class_weights(dataset, num_classes=8, device="cuda"):
    """Compute class weights based on frequency in training data."""
    print("Computing class weights...")

    class_counts = torch.zeros(num_classes)

    for i in range(len(dataset)):
        sample = dataset[i]
        label = sample["label"]
        for c in range(num_classes):
            class_counts[c] += (label == c).sum().item()

    total = class_counts.sum()
    class_weights = total / (num_classes * class_counts + 1e-5)
    class_weights = class_weights / class_weights.sum() * num_classes

    print(f"Class weights: {class_weights.tolist()}")
    return class_weights.to(device)


if __name__ == "__main__":
    # Simple smoke test
    pred = torch.randn(2, 8, 160, 160)
    target = torch.randint(0, 8, (2, 160, 160))

    dice_loss = DiceLoss()
    combined_loss = CombinedLoss()

    print(f"Dice Loss: {dice_loss(pred, target):.4f}")
    print(f"Combined Loss: {combined_loss(pred, target):.4f}")

