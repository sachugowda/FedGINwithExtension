# =============================================================================
# experiments_2d/run_exp1_6_all_with_semantic_prog_rand.py
# Experiment 1.6: All Data WITH Semantic Progressive Random Convolutions (2D)
# =============================================================================
"""
Experiment 1.6: All Data WITH Semantic Progressive Random Convolutions (2D)
- Train: A_CT (20) + B_CT (20) + CD_MRI (20) = 60 cases (2D slices)
- Val: E_MRI (13 cases) - 3D Dice evaluation
- Test: E_MRI (13 cases) - 3D Dice evaluation
- Semantic Progressive Random Convolutions: Yes (one block per organ + background)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import wandb

from src.config import Config, set_seed, DEVICE, print_config
from src.dataset import WHSDataset2D, get_dataloader
from src.model import UNet2D
from src.trainer import WHSTrainer2D


def main():
    # Experiment settings
    experiment_name = "Exp1.6_All_Data_With_Semantic_ProgRand_2D"
    
    # Set seed
    set_seed(Config.SEED)
    
    # Print config
    print_config()
    
    # Initialize W&B
    wandb.init(
        project=Config.PROJECT_NAME,
        name=experiment_name,
        config={
            "experiment": "1.6",
            "description": "All Data WITH Semantic Progressive Random Convolutions (2D)",
            "train_data": "A_CT + B_CT + CD_MRI (60 cases → 2D slices)",
            "val_data": "E_MRI_val (13 cases → 3D Dice)",
            "test_data": "E_MRI_test (13 cases → 3D Dice)",
            "semantic_prog_rand": True,
            "gin_prob": Config.GIN_PROB,
            "num_organs": Config.NUM_CLASSES - 1,
            "epochs": Config.EPOCHS,
            "batch_size": Config.BATCH_SIZE,
            "learning_rate": Config.LEARNING_RATE,
            "model": "2D U-Net",
            "num_classes": Config.NUM_CLASSES,
            "base_filters": Config.BASE_FILTERS,
        }
    )
    
    # Create datasets - ALL data
    print("\n📂 Loading datasets...")
    
    train_dataset = WHSDataset2D(
        Config.DATA_DIR,
        split="train",
        centers=None,
        modalities=None,
        augment=True
    )
    
    val_dataset = WHSDataset2D(
        Config.DATA_DIR,
        split="val",
        centers=None,
        modalities=None,
        augment=False
    )
    
    test_dataset = WHSDataset2D(
        Config.DATA_DIR,
        split="test",
        centers=None,
        modalities=None,
        augment=False
    )
    
    # Create dataloaders
    # Use balanced sampling for training (ensures ≥1 organ and ≥1 non-organ per batch)
    # This helps with minority non-organ class (12.93% of slices)
    train_loader = get_dataloader(
        train_dataset, 
        Config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=Config.NUM_WORKERS,
        use_balanced_sampler=True  # Balanced sampling for effective learning
    )
    val_loader = get_dataloader(
        val_dataset, 
        Config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=Config.NUM_WORKERS,
        use_balanced_sampler=False
    )
    test_loader = get_dataloader(
        test_dataset, 
        Config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=Config.NUM_WORKERS,
        use_balanced_sampler=False
    )
    
    # Create model
    print("\n🏗️ Creating model...")
    model = UNet2D(
        input_channels=Config.IN_CHANNELS,
        num_classes=Config.NUM_CLASSES,
        base_filters=Config.BASE_FILTERS
    )
    total_params, trainable_params = model.count_parameters()
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    # Create trainer with Semantic Progressive Random Convolutions enabled
    trainer = WHSTrainer2D(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=Config,
        experiment_name=experiment_name,
        use_gin=False,
        use_semantic_gin=False,
        use_prog_rand=False,
        use_semantic_prog_rand=True,  # Enable Semantic Progressive Random Convolutions
        device=DEVICE
    )
    
    # Train
    results = trainer.train()
    
    # Close W&B
    wandb.finish()
    
    print(f"\n{'='*60}")
    print(f"EXPERIMENT 1.6 COMPLETE (2D with Semantic Progressive Random Convolutions)")
    print(f"{'='*60}")
    print(f"Test Mean Dice (3D): {results['mean_dice']:.4f}")
    
    return results


if __name__ == "__main__":
    main()
