# =============================================================================
# src/src_gin.py - 2D Semantic GIN (stub to satisfy imports)
# =============================================================================
import torch
import torch.nn as nn

from .gin import MultiOrganSemanticGIN2D


# Backwards-compatibility aliases to satisfy older imports such as:
# from .src_gin import SemanticGIN3D, MultiOrganSemanticGIN3D

class SemanticGIN2D(nn.Module):
    """
    Thin wrapper around MultiOrganSemanticGIN2D to mirror older 3D naming.
    """

    def __init__(self, num_organs: int, device="cuda"):
        super().__init__()
        self.inner = MultiOrganSemanticGIN2D(num_organs=num_organs, device=device)

    def forward(self, images, labels):
        return self.inner(images, labels)


# Expose names expected by 3D-style imports, even though this is 2D.
SemanticGIN3D = SemanticGIN2D
MultiOrganSemanticGIN3D = MultiOrganSemanticGIN2D

__all__ = ["SemanticGIN2D", "SemanticGIN3D", "MultiOrganSemanticGIN3D"]

