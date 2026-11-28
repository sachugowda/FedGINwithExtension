"""
Binary configuration for 2D WHS experiments (single organ vs Background).

This mirrors src/config.py but switches to:
- NUM_CLASSES = 2
- LABEL_NAMES = {0: Background, 1: <Target Organ>}
- Separate PROJECT_NAME and CHECKPOINT_DIR so runs are isolated.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch


class ConfigBinaryLV:
    """Configuration for 2D WHS Binary experiments (single organ vs background)."""

    # Paths
    # Reuse the same 2D slice directory as multiclass WHS
    DATA_DIR = Path("preprocessed_data_v2_2d")
    CHECKPOINT_DIR = Path("checkpoints/whs_2d_binary_lv")

    # Experiment
    PROJECT_NAME = "CARE2025_WHS_2D_BINARY"
    SEED = 42

    # Target organ (in original multiclass label space)
    # Example: 3 = Left_Ventricle, 4 = Right_Atrium, etc. (see src/config.py LABEL_NAMES)
    TARGET_CLASS_ID = 7
    TARGET_LABEL_NAME = "PA"

    # Model (2D U-Net)
    IN_CHANNELS = 1
    NUM_CLASSES = 2  # Background + Target Organ
    BASE_FILTERS = 32

    # Training
    EPOCHS = 100
    BATCH_SIZE = 32
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4

    # Scheduler
    SCHEDULER_PATIENCE = 3
    SCHEDULER_FACTOR = 0.5
    MIN_LR = 1e-5

    # Early Stopping
    EARLY_STOP_PATIENCE = 30

    # Probability of applying GIN / ProgRand-style augmentations in trainer
    GIN_PROB = 1.0

    # Data (2D slices)
    INPUT_SIZE = (160, 160)
    NUM_WORKERS = 4

    # Label names for logging (binary organ vs background)
    LABEL_NAMES = {
        0: "Background",
        1: TARGET_LABEL_NAME,
    }


def set_seed(seed: int = 42):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"✅ Seed set to {seed}")


# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_config():
    """Print binary configuration."""
    print("=" * 60)
    print("CONFIGURATION (2D WHS BINARY)")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU:  {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Data Dir: {ConfigBinaryLV.DATA_DIR}")
    print(f"Checkpoint Dir:  {ConfigBinaryLV.CHECKPOINT_DIR}")
    print(f"Epochs: {ConfigBinaryLV.EPOCHS}")
    print(f"Batch Size: {ConfigBinaryLV.BATCH_SIZE}")
    print(f"Learning Rate: {ConfigBinaryLV.LEARNING_RATE}")
    print(f"Num Classes: {ConfigBinaryLV.NUM_CLASSES}")
    print(f"Input Size: {ConfigBinaryLV.INPUT_SIZE} (2D slices)")
    print(f"Target Class ID: {ConfigBinaryLV.TARGET_CLASS_ID}")
    print(f"Target Label: {ConfigBinaryLV.TARGET_LABEL_NAME}")
    print("=" * 60)


if __name__ == "__main__":
    set_seed(ConfigBinaryLV.SEED)
    print_config()

