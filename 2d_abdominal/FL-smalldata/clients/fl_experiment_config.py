# fl_experiment_config.py

# Experiment Configuration
ORGAN = "spleen"  # Options: "pancreas", "liver", "kidneys", "gallbladder", "spleen"
DATA_RATIO = "1:5"  # Options: "1:1", "1:2", "1:5", "ALL"

# Model Selection
MODEL_TYPE = "base"  # Options: "base" (original UNet), "dsbn" (DSBN UNet)

# Augmentation Approach Selection
USE_GIN = False  # Legacy GIN augmentation toggle
USE_FREESDG = False # Enable FreeSDG augmentation
USE_RAFFESDG = False  # Enable RaffeSDG FreeAug augmentation
USE_PRORANDCONV = True  # Enable Progressive Random Convolutions augmentation
USE_GIN_SMOOTHING = False  # Enable GIN + Smoothing (SSC) augmentation
USE_DSBN = True if MODEL_TYPE == "dsbn" else False  # Automatically set based on model type

# Seed Configuration
SEED = 215 # Options: 42, 123, 215

# Base paths
#BASE_DATA_PATH = "/mnt/scratch1/sachindu/FL-smalldata/data"
TRAIN_FOLDER = "/mnt/scratch1/sachindu/Data/Small/spleen/exp4_MRI_CT_1to5/train"
VAL_CT_FOLDER = "/mnt/scratch1/sachindu/Data/Small/spleen/exp4_MRI_CT_1to5/val_ct"
VAL_MRI_FOLDER = "/mnt/scratch1/sachindu/Data/Small/spleen/exp4_MRI_CT_1to5/val_mri"

# Weights & Biases Configuration
WANDB_PROJECT = f"federated-learning-{ORGAN}"

# Set experiment folder and W&B names based on configuration
def get_experiment_name():
    """Generate experiment name based on configuration"""
    parts = [ORGAN, DATA_RATIO, MODEL_TYPE]

    aug_tags = []
    if USE_GIN:
        aug_tags.append("gin")
    if USE_FREESDG:
        aug_tags.append("freesdg")
    if USE_RAFFESDG:
        aug_tags.append("raffesdg")
    if USE_PRORANDCONV:
        aug_tags.append("prorandconv")
    if USE_GIN_SMOOTHING:
        aug_tags.append("ginsmoothing")
    if USE_DSBN and MODEL_TYPE == "dsbn":
        aug_tags.append("dsbn")
    if not aug_tags:
        aug_tags.append("noaug")
    parts.extend(aug_tags)
    parts.append(str(SEED))
    return "-".join(parts)

# Set experiment folder and W&B names
EXPERIMENT_NAME = get_experiment_name()
CHECKPOINT_SUBDIR = EXPERIMENT_NAME
WANDB_SERVER_NAME = f"fl-server-{EXPERIMENT_NAME}"

# Port configuration based on experiment type
if USE_GIN:
    SERVER_PORT = 8082  # Port for GIN experiment
elif USE_DSBN:
    SERVER_PORT = 8084  # Port for DSBN experiment
elif USE_PRORANDCONV:
    SERVER_PORT = 8085  # Port for ProgRandConv experiment
elif USE_GIN_SMOOTHING:
    SERVER_PORT = 8086  # Port for GIN+Smoothing experiment
else:
    SERVER_PORT = 8083  # Port for base experiment

# Checkpoint and metrics paths
CHECKPOINT_DIR = f"checkpoints/{ORGAN}/{DATA_RATIO}/{SEED}/{CHECKPOINT_SUBDIR}/"
CT_METRICS_FILE = f"{CHECKPOINT_DIR}ct_client_metrics_history.json"
MRI_METRICS_FILE = f"{CHECKPOINT_DIR}mri_client_metrics_history.json"
SERVER_METRICS_FILE = f"{CHECKPOINT_DIR}server_metrics_history.json"

# Model Configuration
MODEL_CONFIG = {
    "architecture": "UNet_DSBN" if MODEL_TYPE == "dsbn" else "UNet",
    "dataset": ORGAN,
    "input_channels": 1,
    "n_classes": 1,
    "batch_size": 16,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "num_domains": 2,  # CT and MRI domains
    "model_type": MODEL_TYPE
}

# Training Configuration
TRAIN_CONFIG = {
    "num_rounds": 100,
    "min_clients": 2,
    "local_epochs": 1
}

_CONFIG_PRINTED = False


def _print_config_once():
    global _CONFIG_PRINTED
    if _CONFIG_PRINTED:
        return
    _CONFIG_PRINTED = True

    aug_tags = []
    if USE_GIN:
        aug_tags.append("GIN")
    if USE_FREESDG:
        aug_tags.append("FreeSDG")
    if USE_RAFFESDG:
        aug_tags.append("RaffeSDG")
    if USE_PRORANDCONV:
        aug_tags.append("ProgRandConv")
    if USE_GIN_SMOOTHING:
        aug_tags.append("GIN+Smoothing")
    if USE_DSBN and MODEL_TYPE == "dsbn":
        aug_tags.append("DSBN")
    if not aug_tags:
        aug_tags.append("None")

    print("=== Experiment Configuration ===")
    print(f"Organ: {ORGAN}")
    print(f"Data Ratio: {DATA_RATIO}")
    print(f"Model Type: {MODEL_TYPE}")
    print(f"Augmentation Approach: {', '.join(aug_tags)}")
    print(f"DSBN: {'Enabled' if USE_DSBN else 'Disabled'}")
    print(f"Seed: {SEED}")
    print(f"Port: {SERVER_PORT}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print("===============================")


_print_config_once()