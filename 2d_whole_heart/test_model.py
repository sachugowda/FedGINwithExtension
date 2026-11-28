# =============================================================================
# test_model.py - Test trained model on test set and report per-class metrics
# =============================================================================
"""
Test script for CARE2025_WHS_2D project.

Usage:
    python test_model.py --experiment Exp1.5_All_Data_With_ProgRand_2D
    python test_model.py --checkpoint checkpoints/whs_2d/Exp1.5_All_Data_With_ProgRand_2D/best.pth
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.config import Config, DEVICE, print_config
from src.dataset import WHSDataset2D, get_dataloader
from src.trainer import load_model_for_inference
from src.metrics import evaluate_model_3d, print_evaluation_results


def find_best_checkpoint(experiment_name):
    """Find the best checkpoint for an experiment"""
    checkpoint_dir = Path(Config.CHECKPOINT_DIR) / experiment_name
    
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    
    # Try best_epoch*.pth first (preferred)
    best_files = sorted(checkpoint_dir.glob("best_epoch*.pth"), reverse=True)
    if best_files:
        return best_files[0]
    
    # Fallback to best.pth
    best_pth = checkpoint_dir / "best.pth"
    if best_pth.exists():
        return best_pth
    
    raise FileNotFoundError(f"No best checkpoint found in {checkpoint_dir}")


def test_model(checkpoint_path=None, experiment_name=None, batch_size=None):
    """
    Test a trained model on the test set.
    
    Args:
        checkpoint_path: Direct path to checkpoint file
        experiment_name: Experiment name (will find best checkpoint)
        batch_size: Batch size for testing (default: Config.BATCH_SIZE)
    """
    print("=" * 60)
    print("MODEL TESTING - CARE2025_WHS_2D")
    print("=" * 60)
    
    # Determine checkpoint path
    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # If it's a directory, find best checkpoint inside it
        if checkpoint_path.is_dir():
            print(f"📁 Directory provided, searching for best checkpoint...")
            # Try best_epoch*.pth first (preferred)
            best_files = sorted(checkpoint_path.glob("best_epoch*.pth"), reverse=True)
            if best_files:
                checkpoint_path = best_files[0]
            elif (checkpoint_path / "best.pth").exists():
                checkpoint_path = checkpoint_path / "best.pth"
            else:
                raise FileNotFoundError(f"No best checkpoint found in {checkpoint_path}")
            print(f"   Found: {checkpoint_path.name}")
        elif not checkpoint_path.is_file():
            raise ValueError(f"Path is neither a file nor a directory: {checkpoint_path}")
    elif experiment_name:
        checkpoint_path = find_best_checkpoint(experiment_name)
    else:
        raise ValueError("Must provide either --checkpoint or --experiment")
    
    print(f"\n📁 Checkpoint: {checkpoint_path}")
    
    # Load model
    print("\n🔄 Loading model...")
    model, checkpoint = load_model_for_inference(checkpoint_path, device=DEVICE)
    
    # Get config from checkpoint or use default
    checkpoint_config = checkpoint.get("config", {})
    num_classes = int(checkpoint_config.get("num_classes", Config.NUM_CLASSES))
    
    print(f"   Num Classes: {num_classes}")
    
    # Load test dataset
    print("\n📂 Loading test dataset...")
    test_dataset = WHSDataset2D(
        Config.DATA_DIR,
        split="test",
        centers=None,
        modalities=None,
        augment=False
    )
    print(f"   Test samples: {len(test_dataset)}")
    
    # Create test dataloader
    test_batch_size = batch_size if batch_size else Config.BATCH_SIZE
    test_loader = get_dataloader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        use_balanced_sampler=False
    )
    
    # Evaluate model
    print("\n🔍 Evaluating model on test set (3D Dice)...")
    print("   This may take a few minutes...")
    
    results = evaluate_model_3d(
        model=model,
        dataloader=test_loader,
        device=DEVICE,
        num_classes=num_classes,
        label_names=Config.LABEL_NAMES
    )
    
    # Print results
    print("\n" + "=" * 60)
    print("TEST RESULTS (3D Dice)")
    print("=" * 60)
    print_evaluation_results(results, label_names=Config.LABEL_NAMES, split_name="Test")
    
    # Print detailed per-class results
    print("\n" + "-" * 60)
    print("Detailed Per-Class Results:")
    print("-" * 60)
    for c in range(num_classes):
        if c in Config.LABEL_NAMES:
            class_name = Config.LABEL_NAMES[c]
            dice = results["per_class_dice"][c]
            print(f"  {class_name:20s}: {dice:.4f}")
        else:
            dice = results["per_class_dice"][c]
            print(f"  Class {c:2d}: {dice:.4f}")
    
    print("\n" + "-" * 60)
    print(f"Mean Dice (excluding background): {results['mean_dice']:.4f}")
    print("=" * 60)
    
    # Print per-patient results summary
    if "patient_results" in results:
        patient_results = results["patient_results"]
        print(f"\n📊 Per-Patient Summary:")
        print(f"   Total patients: {len(patient_results)}")
        
        # Compute statistics
        patient_dice_scores = [p["mean_dice"] for p in patient_results.values()]
        if patient_dice_scores:
            print(f"   Mean Dice: {sum(patient_dice_scores) / len(patient_dice_scores):.4f}")
            print(f"   Min Dice:  {min(patient_dice_scores):.4f}")
            print(f"   Max Dice:  {max(patient_dice_scores):.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Test trained model on test set",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test using experiment name (finds best checkpoint automatically)
  python test_model.py --experiment Exp1.5_All_Data_With_ProgRand_2D
  
  # Test using direct checkpoint path
  python test_model.py --checkpoint checkpoints/whs_2d/Exp1.5_All_Data_With_ProgRand_2D/best.pth
  
  # Test with custom batch size
  python test_model.py --experiment Exp1.5_All_Data_With_ProgRand_2D --batch_size 16
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--experiment",
        type=str,
        help="Experiment name (e.g., Exp1.5_All_Data_With_ProgRand_2D)"
    )
    group.add_argument(
        "--checkpoint",
        type=str,
        help="Direct path to checkpoint file"
    )
    
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help=f"Batch size for testing (default: {Config.BATCH_SIZE})"
    )
    
    args = parser.parse_args()
    
    # Print config
    print_config()
    
    # Run test
    try:
        results = test_model(
            checkpoint_path=args.checkpoint,
            experiment_name=args.experiment,
            batch_size=args.batch_size
        )
        
        print("\n✅ Testing complete!")
        return results
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
