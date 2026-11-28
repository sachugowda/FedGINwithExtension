# =============================================================================
# experiments_2d/run_fl_exp5_all_clients_with_semantic_prog_rand.py
# Federated Learning Experiment 5: All Clients WITH Semantic-Aware Progressive Random Convolutions (2D)
# =============================================================================
"""
Federated Learning Experiment 5: All Clients WITH Semantic-Aware Progressive Random Convolutions (2D)
- Client 1: A_CT (20 cases → 2D slices)
- Client 2: B_CT (20 cases → 2D slices)
- Client 3: CD_MRI (20 cases → 2D slices)
- Val/Test: E_MRI (13 cases → 3D Dice evaluation)
- Augmentation: Semantic-Aware Progressive Random Convolutions on all clients
- Aggregation: FedAvg
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import wandb
import torch

from src.config import Config, set_seed, DEVICE, print_config
from src.dataset import WHSDataset2D, get_dataloader
from src.model import UNet2D
from src.fl_utils import FederatedClient2D, fedavg_aggregate
from src.metrics import evaluate_model_3d, print_evaluation_results


def main():
    # Experiment settings
    experiment_name = "FL_Exp5_All_Clients_With_Semantic_ProgRand_2D"
    
    # FL settings
    num_rounds = 100
    local_epochs = 1
    local_lr = Config.LEARNING_RATE
    
    # Set seed
    set_seed(Config.SEED)
    
    # Print config
    print_config()
    
    # Initialize W&B
    wandb.init(
        project=Config.PROJECT_NAME,
        name=experiment_name,
        config={
            "experiment": "FL_5",
            "description": "Federated Learning - All Clients WITH Semantic-Aware Progressive Random Convolutions (2D)",
            "num_rounds": num_rounds,
            "local_epochs": local_epochs,
            "local_lr": local_lr,
            "client_1": "A_CT (20 cases → 2D slices)",
            "client_2": "B_CT (20 cases → 2D slices)",
            "client_3": "CD_MRI (20 cases → 2D slices)",
            "val_data": "E_MRI_val (13 cases → 3D Dice)",
            "test_data": "E_MRI_test (13 cases → 3D Dice)",
            "augmentation": "Semantic-Aware Progressive Random Convolutions",
            "model": "2D U-Net",
            "num_classes": Config.NUM_CLASSES,
            "base_filters": Config.BASE_FILTERS,
        }
    )
    
    # Create datasets for each client
    print("\n📂 Loading client datasets...")
    
    # Client 1: A_CT
    client1_train = WHSDataset2D(
        Config.DATA_DIR,
        split="train",
        centers=["A"],
        modalities=["CT"],
        augment=True
    )
    
    # Client 2: B_CT
    client2_train = WHSDataset2D(
        Config.DATA_DIR,
        split="train",
        centers=["B"],
        modalities=["CT"],
        augment=True
    )
    
    # Client 3: CD_MRI
    client3_train = WHSDataset2D(
        Config.DATA_DIR,
        split="train",
        centers=["CD"],
        modalities=["MRI"],
        augment=True
    )
    
    # Validation and test (E_MRI)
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
    client1_loader = get_dataloader(
        client1_train, Config.BATCH_SIZE, shuffle=True, 
        num_workers=Config.NUM_WORKERS, use_balanced_sampler=True
    )
    client2_loader = get_dataloader(
        client2_train, Config.BATCH_SIZE, shuffle=True, 
        num_workers=Config.NUM_WORKERS, use_balanced_sampler=True
    )
    client3_loader = get_dataloader(
        client3_train, Config.BATCH_SIZE, shuffle=True, 
        num_workers=Config.NUM_WORKERS, use_balanced_sampler=True
    )
    
    val_loader = get_dataloader(
        val_dataset, Config.BATCH_SIZE, shuffle=False, 
        num_workers=Config.NUM_WORKERS, use_balanced_sampler=False
    )
    test_loader = get_dataloader(
        test_dataset, Config.BATCH_SIZE, shuffle=False, 
        num_workers=Config.NUM_WORKERS, use_balanced_sampler=False
    )
    
    # Create clients with Semantic-Aware Progressive Random Convolutions
    client1 = FederatedClient2D(
        client_id="A_CT",
        train_loader=client1_loader,
        config=Config,
        use_gin=False,
        use_semantic_gin=False,
        use_prog_rand=False,
        use_semantic_prog_rand=True,  # Enable Semantic-Aware Progressive Random Convolutions
        device=DEVICE
    )
    
    client2 = FederatedClient2D(
        client_id="B_CT",
        train_loader=client2_loader,
        config=Config,
        use_gin=False,
        use_semantic_gin=False,
        use_prog_rand=False,
        use_semantic_prog_rand=True,  # Enable Semantic-Aware Progressive Random Convolutions
        device=DEVICE
    )
    
    client3 = FederatedClient2D(
        client_id="CD_MRI",
        train_loader=client3_loader,
        config=Config,
        use_gin=False,
        use_semantic_gin=False,
        use_prog_rand=False,
        use_semantic_prog_rand=True,  # Enable Semantic-Aware Progressive Random Convolutions
        device=DEVICE
    )
    
    # Initialize global model
    print("\n🏗️ Initializing global model...")
    global_model = UNet2D(
        input_channels=Config.IN_CHANNELS,
        num_classes=Config.NUM_CLASSES,
        base_filters=Config.BASE_FILTERS
    )
    global_model.to(DEVICE)
    global_state = {k: v.cpu() for k, v in global_model.state_dict().items()}
    
    # Training loop
    best_val_dice = 0.0
    best_round = 0
    
    checkpoint_dir = Path(Config.CHECKPOINT_DIR) / experiment_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Starting Federated Learning Training ({num_rounds} rounds)")
    print(f"{'='*60}\n")
    
    for round_num in range(num_rounds):
        print(f"\n{'─'*60}")
        print(f"Round {round_num + 1}/{num_rounds}")
        print(f"{'─'*60}")
        
        # Local training on each client
        client_states = []
        
        for client in [client1, client2, client3]:
            print(f"  Training {client.client_id}...")
            updated_state, num_samples = client.train_local(
                global_state_dict=global_state,
                lr=local_lr,
                local_epochs=local_epochs,
                current_round=round_num,
                total_rounds=num_rounds
            )
            client_states.append((updated_state, num_samples))
            print(f"    Samples: {num_samples}")
        
        # FedAvg aggregation
        global_state = fedavg_aggregate(client_states)
        global_model.load_state_dict(global_state)
        
        # Validation (3D Dice)
        global_model.eval()
        val_results = evaluate_model_3d(
            global_model,
            val_loader,
            DEVICE,
            num_classes=Config.NUM_CLASSES,
            label_names=Config.LABEL_NAMES
        )
        val_dice = float(val_results["mean_dice"])
        
        # Check for best model
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_round = round_num + 1
            
            # Save best checkpoint
            checkpoint = {
                "round": round_num + 1,
                "model_state_dict": global_state,
                "val_dice": val_dice,
                "best_val_dice": best_val_dice,
                "best_round": best_round,
            }
            torch.save(checkpoint, checkpoint_dir / "best.pth")
            print(f"  ✅ Best model saved (Round {best_round}, Dice: {best_val_dice:.4f})")
        
        # Log to W&B
        log_dict = {
            "round": round_num + 1,
            "val/mean_dice": val_dice,
            "val/best_dice": best_val_dice,
        }
        for c in range(1, Config.NUM_CLASSES):
            class_name = Config.LABEL_NAMES[c]
            log_dict[f"val/dice_{class_name}"] = float(val_results["per_class_dice"][c])
        
        wandb.log(log_dict)
        
        print(f"  Val Dice (3D): {val_dice:.4f} | Best: {best_val_dice:.4f} (Round {best_round})")
    
    # Final evaluation on test set
    print(f"\n{'='*60}")
    print("Final Evaluation on Test Set (3D Dice)")
    print(f"{'='*60}")
    
    # Load best model
    best_checkpoint = torch.load(checkpoint_dir / "best.pth", map_location=DEVICE)
    global_model.load_state_dict(best_checkpoint["model_state_dict"])
    print(f"✅ Loaded best model from Round {best_checkpoint['best_round']}")
    
    global_model.eval()
    test_results = evaluate_model_3d(
        global_model,
        test_loader,
        DEVICE,
        num_classes=Config.NUM_CLASSES,
        label_names=Config.LABEL_NAMES
    )
    
    # Log test results
    test_log = {
        "test/mean_dice": float(test_results["mean_dice"]),
        "best_round": best_round,
        "total_rounds": num_rounds,
    }
    for c in range(1, Config.NUM_CLASSES):
        class_name = Config.LABEL_NAMES[c]
        test_log[f"test/dice_{class_name}"] = float(test_results["per_class_dice"][c])
    
    wandb.log(test_log)
    wandb.summary["best_val_dice"] = float(best_val_dice)
    wandb.summary["best_round"] = int(best_round)
    wandb.summary["test_dice"] = float(test_results["mean_dice"])
    
    wandb.finish()
    
    print(f"\n{'='*60}")
    print("FEDERATED LEARNING COMPLETE (SEMANTIC-AWARE PROGRESSIVE RANDOM CONVOLUTIONS)")
    print(f"{'='*60}")
    print(f"  Best Round: {best_round}")
    print(f"  Best Val Dice: {best_val_dice:.4f}")
    print(f"  Test Dice: {float(test_results['mean_dice']):.4f}")
    print(f"{'='*60}")
    
    return test_results


if __name__ == "__main__":
    main()
