# =============================================================================
# src/config.py - Configuration for 2D WHS experiments
# =============================================================================
import os
import random
from pathlib import Path

import numpy as np
import torch


class Config:
    """Configuration for 2D WHS experiments."""

    # Paths
    # 2D slices produced from the 3D WHS volumes
    DATA_DIR = Path("preprocessed_data_v2_2d")
    CHECKPOINT_DIR = Path("checkpoints/whs_2d")

    # Experiment
    PROJECT_NAME = "CARE2025_WHS_2D"
    SEED = 42

    # Model (2D U-Net)
    IN_CHANNELS = 1
    NUM_CLASSES = 8  # Background + 7 structures
    BASE_FILTERS = 32

    # Training
    EPOCHS = 100
    BATCH_SIZE = 8  # larger batch for 2D slices
    LEARNING_RATE = 5e-4  # matches 3D project LR
    WEIGHT_DECAY = 1e-4

    # Scheduler
    SCHEDULER_PATIENCE = 3
    SCHEDULER_FACTOR = 0.5
    MIN_LR = 1e-5

    # Early Stopping
    EARLY_STOP_PATIENCE = 30

    # GIN / augmentation probability in trainer
    GIN_PROB = 1.0

    # Data (2D slices)
    INPUT_SIZE = (160, 160)
    NUM_WORKERS = 4

    # Label names for logging
    LABEL_NAMES = {
        0: "Background",
        1: "Myocardium",
        2: "Left_Atrium",
        3: "Left_Ventricle",
        4: "Right_Atrium",
        5: "Right_Ventricle",
        6: "Aorta",
        7: "Pulmonary_Artery",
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
    """Print configuration."""
    print("=" * 60)
    print("CONFIGURATION (2D WHS)")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU:  {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Data Dir: {Config.DATA_DIR}")
    print(f"Checkpoint Dir:  {Config.CHECKPOINT_DIR}")
    print(f"Epochs: {Config.EPOCHS}")
    print(f"Batch Size: {Config.BATCH_SIZE}")
    print(f"Learning Rate: {Config.LEARNING_RATE}")
    print(f"Num Classes: {Config.NUM_CLASSES}")
    print(f"Input Size: {Config.INPUT_SIZE} (2D slices)")
    print("=" * 60)


if __name__ == "__main__":
    set_seed(Config.SEED)
    print_config()

