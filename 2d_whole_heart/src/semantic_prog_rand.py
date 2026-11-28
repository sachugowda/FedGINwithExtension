# =============================================================================
# src/semantic_prog_rand.py - 2D Semantic Progressive Random Convolutions (stub)
# =============================================================================
import torch
import torch.nn as nn

from .prog_rand import CuRC


class SemanticProgressiveRandConv2D(nn.Module):
    """
    Semantic-aware CuRC in 2D (stub).

    Matches the API expected by the 2D trainer but, for simplicity,
    currently applies a single CuRC block to the full image rather
    than per-organ blocks.
    """

    def __init__(self, num_organs: int, device="cuda"):
        super().__init__()
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.prog_rand = CuRC(device=self.device)

    def set_epoch(self, epoch: int, max_epochs: int):
        self.prog_rand.set_epoch(epoch, max_epochs)

    def forward(self, images, labels):
        """
        Args:
            images: (B, 1, H, W)
            labels: (B, H, W) multi-class labels
        Returns:
            augmented images with the same shape as input
        """
        return self.prog_rand(images)


__all__ = ["SemanticProgressiveRandConv2D"]

