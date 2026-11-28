"""
Binary LV/organ dataset wrapper for WHS 2D slices.

This reuses WHSDataset2D but converts the multi-class mask (0..7) to
binary Target Organ vs Background:
    foreground (1) = class_id == TARGET_CLASS_ID
    background (0) = everything else

All other metadata (case_id, patient_id, modality, center, slice_idx) is
preserved so that 3D evaluation and logging work exactly as in multiclass.
"""

import numpy as np

from .dataset import WHSDataset2D, get_dataloader, AdaptiveDrainSampler2D, clear_dataset_cache
from .config_binary_lv import ConfigBinaryLV


class WHSDataset2DBinaryLV(WHSDataset2D):
    """
    2D Dataset for Binary Whole Heart Organ Segmentation.

    Inherits from WHSDataset2D and overrides __getitem__ to convert the
    multi-class mask into a binary mask: Target Organ vs Background.
    """

    def __init__(
        self,
        data_dir,
        split="train",
        centers=None,
        modalities=None,
        augment=False,
        use_cache=True,
        cache_dir=None,
        target_class: int | None = None,
    ):
        """
        Args:
            data_dir: Path to preprocessed_data_v2_2d
            split: "train", "val", or "test"
            centers: Optional list of centers to include (same as WHSDataset2D)
            modalities: Optional list like ["CT"], ["MRI"], or None for both
            augment: Passed through to base class (we will typically set this
                     to False in binary experiments, relying only on GIN /
                     ProgRand augmentations in the trainer).
            use_cache: Whether to use cached dataset metadata
            cache_dir: Optional cache directory
            target_class: Optional multiclass label id to treat as foreground.
                          If None, uses ConfigBinaryLV.TARGET_CLASS_ID.
        """
        if target_class is None:
            target_class = ConfigBinaryLV.TARGET_CLASS_ID
        self.target_class = int(target_class)

        super().__init__(
            data_dir=data_dir,
            split=split,
            centers=centers,
            modalities=modalities,
            augment=augment,
            use_cache=use_cache,
            cache_dir=cache_dir,
        )

    def __getitem__(self, idx):
        base_sample = super().__getitem__(idx)

        # base_sample["label"] is the original multi-class mask (H, W) with values 0..7
        label = (
            base_sample["label"].numpy()
            if hasattr(base_sample["label"], "numpy")
            else base_sample["label"]
        )

        # Convert to binary: 1 for target_class, 0 for everything else
        bin_label = (label == self.target_class).astype(np.int64)

        import torch  # local import

        base_sample["label"] = torch.from_numpy(bin_label.copy())
        return base_sample


__all__ = [
    "WHSDataset2DBinaryLV",
    "get_dataloader",
    "AdaptiveDrainSampler2D",
    "clear_dataset_cache",
]

