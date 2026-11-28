# =============================================================================
# src/trainer.py - 2D Trainer Class with W&B Integration
# =============================================================================
import random
from pathlib import Path
from tqdm import tqdm

import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

import wandb

from .config import DEVICE
from .losses import CombinedLoss
from .metrics import dice_score_2d, evaluate_model_3d, print_evaluation_results
from .gin import GIN2D, MultiOrganSemanticGIN2D
from .prog_rand import CuRC
from .semantic_prog_rand import SemanticProgressiveRandConv2D


class WHSTrainer2D:
    """
    Trainer for 2D Whole Heart Segmentation with W&B logging.

    Training: 2D slices (2D Dice)
    Validation/Test: 3D volumes (aggregate slices → 3D Dice per patient)
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        test_loader,
        config,
        experiment_name,
        use_gin=False,
        use_semantic_gin=False,
        use_prog_rand=False,
        use_semantic_prog_rand=False,
        use_prc=False,  # kept for API compatibility, not used
        use_prc_original_paper=False,  # kept for API compatibility, not used
        device=None,
    ):
        # device handling
        if device is None:
            device = DEVICE
        self.device = torch.device(device) if not isinstance(device, torch.device) else device

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.experiment_name = experiment_name
        self.use_gin = use_gin
        self.use_semantic_gin = use_semantic_gin
        self.use_prog_rand = use_prog_rand
        self.use_semantic_prog_rand = use_semantic_prog_rand

        # Loss function
        self.criterion = CombinedLoss(
            dice_weight=0.5,
            ce_weight=0.5,
            include_background=False,
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY,
        )

        # Scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            patience=self.config.SCHEDULER_PATIENCE,
            factor=self.config.SCHEDULER_FACTOR,
            min_lr=self.config.MIN_LR,
        )

        # AMP (mixed precision)
        self.amp_enabled = self.device.type == "cuda"
        self.scaler = GradScaler(enabled=self.amp_enabled)

        # Tracking
        self.best_val_dice = 0.0
        self.best_epoch = 0
        self.epochs_without_improvement = 0

        # Checkpoint path
        self.checkpoint_dir = Path(self.config.CHECKPOINT_DIR) / self.experiment_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Ensure only one augmentation is enabled
        aug_count = sum(
            [
                self.use_gin,
                self.use_semantic_gin,
                self.use_prog_rand,
                self.use_semantic_prog_rand,
            ]
        )
        if aug_count > 1:
            raise ValueError("Cannot enable multiple augmentation methods simultaneously.")

        # Global GIN
        if self.use_gin:
            self.gin = GIN2D(device=self.device)
            print(f"✅ Global GIN augmentation enabled (prob={self.config.GIN_PROB})")
        else:
            self.gin = None

        # Semantic GIN
        if self.use_semantic_gin:
            num_organs = self.config.NUM_CLASSES - 1
            self.semantic_gin = MultiOrganSemanticGIN2D(num_organs=num_organs, device=self.device)
            print(f"✅ Semantic GIN augmentation enabled (prob={self.config.GIN_PROB})")
            print(f"   Using {num_organs} organ blocks + 1 background block")
        else:
            self.semantic_gin = None

        # CuRC: Curriculum Random Convolutions (2D)
        if self.use_prog_rand:
            self.prog_rand = CuRC(
                in_channels=self.config.IN_CHANNELS,
                out_channels=self.config.IN_CHANNELS,
                kernel_size=3,
                l_max=10,
                device=self.device,
                max_strength=1.0,
            )
            print(f"✅ CuRC (Curriculum Random Convolutions) enabled (prob={self.config.GIN_PROB})")
        else:
            self.prog_rand = None

        # Semantic-Aware Progressive Random Convolutions
        if self.use_semantic_prog_rand:
            num_organs = self.config.NUM_CLASSES - 1
            self.semantic_prog_rand = SemanticProgressiveRandConv2D(num_organs=num_organs, device=self.device)
            print(f"✅ Semantic-Aware Progressive Random Convolutions enabled (prob={self.config.GIN_PROB})")
            print(f"   Using {num_organs} organ blocks + 1 background block")
        else:
            self.semantic_prog_rand = None

    def train_epoch(self, epoch: int):
        """Train for one epoch (2D slices)."""
        self.model.train()

        # Update progressive strength
        if self.prog_rand is not None:
            self.prog_rand.set_epoch(epoch, self.config.EPOCHS)
        if self.semantic_prog_rand is not None:
            self.semantic_prog_rand.set_epoch(epoch, self.config.EPOCHS)

        epoch_loss = 0.0
        epoch_dice = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} [Train]")

        for batch in pbar:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            # Apply augmentation
            if random.random() < self.config.GIN_PROB:
                if self.semantic_prog_rand is not None:
                    with torch.no_grad():
                        images = self.semantic_prog_rand(images, labels)
                elif self.prog_rand is not None:
                    with torch.no_grad():
                        images = self.prog_rand(images)
                elif self.semantic_gin is not None:
                    with torch.no_grad():
                        images = self.semantic_gin(images, labels)
                elif self.gin is not None:
                    with torch.no_grad():
                        images = self.gin(images)

            self.optimizer.zero_grad(set_to_none=True)

            # Forward + loss
            with autocast(enabled=self.amp_enabled):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # Backward + step
            if self.amp_enabled:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # Compute 2D Dice
            with torch.no_grad():
                dice_dict = dice_score_2d(outputs, labels, num_classes=self.config.NUM_CLASSES)
                mean_dice = sum(dice_dict[c] for c in range(1, self.config.NUM_CLASSES)) / (
                    self.config.NUM_CLASSES - 1
                )

            epoch_loss += float(loss.item())
            epoch_dice += float(mean_dice)
            num_batches += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "dice": f"{mean_dice:.4f}"})

        return epoch_loss / max(1, num_batches), epoch_dice / max(1, num_batches)

    def validate(self, loader, split_name="val"):
        """Validate on a dataset (3D Dice evaluation)."""
        self.model.eval()

        results = evaluate_model_3d(
            self.model,
            loader,
            self.device,
            num_classes=self.config.NUM_CLASSES,
            label_names=self.config.LABEL_NAMES,
        )

        print_evaluation_results(results, self.config.LABEL_NAMES, split_name)
        return results

    def _save_checkpoint(self, epoch: int, val_dice: float, is_best: bool, is_final: bool = False):
        """
        Save model checkpoint in a consistent way.
        """
        checkpoint = {
            "epoch": int(epoch),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_dice": float(val_dice),
            "best_val_dice": float(self.best_val_dice),
            "best_epoch": int(self.best_epoch),
            "config": {
                "experiment_name": self.experiment_name,
                "learning_rate": float(self.config.LEARNING_RATE),
                "batch_size": int(self.config.BATCH_SIZE),
                "num_classes": int(self.config.NUM_CLASSES),
            },
        }

        # latest
        torch.save(checkpoint, self.checkpoint_dir / "latest.pth")

        # best
        if is_best:
            for old_file in self.checkpoint_dir.glob("best_epoch*.pth"):
                try:
                    old_file.unlink()
                except FileNotFoundError:
                    pass
            best_name = f"best_epoch{epoch + 1}_dice{val_dice:.4f}.pth"
            best_path = self.checkpoint_dir / best_name
            torch.save(checkpoint, best_path)
            torch.save(checkpoint, self.checkpoint_dir / "best.pth")

        # final
        if is_final:
            final_name = f"final_epoch{epoch + 1}_dice{val_dice:.4f}.pth"
            final_path = self.checkpoint_dir / final_name
            torch.save(checkpoint, final_path)

    def train(self):
        """Full training loop with early stopping + final testing."""
        print("\n" + "=" * 60)
        print(f"Starting Training: {self.experiment_name}")
        print("=" * 60)
        print(f"Device: {self.device}")
        print(f"Epochs: {self.config.EPOCHS}")
        print(f"Batch Size: {self.config.BATCH_SIZE}")
        print(f"Learning Rate: {self.config.LEARNING_RATE}")
        print(f"Checkpoint Dir: {self.checkpoint_dir}")
        print("=" * 60 + "\n")

        for epoch in range(self.config.EPOCHS):
            train_loss, train_dice = self.train_epoch(epoch)

            # Validation (CT+MRI combined val_loader)
            val_results = self.validate(self.val_loader, split_name="val")
            val_dice = val_results["mean_dice"]

            # Scheduler step
            self.scheduler.step(val_dice)

            # Track best
            is_best = val_dice > self.best_val_dice
            if is_best:
                self.best_val_dice = float(val_dice)
                self.best_epoch = epoch + 1
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            # Save checkpoint
            self._save_checkpoint(epoch, float(val_dice), is_best=is_best, is_final=False)

            # Epoch summary
            current_lr = self.optimizer.param_groups[0]["lr"]
            print("\n" + "─" * 60)
            print(f"Epoch {epoch + 1}/{self.config.EPOCHS}")
            print(f"  Train Loss: {train_loss:.4f}  |  Train Mean Dice (2D): {train_dice:.4f}")
            print(f"  Val   Mean Dice (3D): {val_dice:.4f}  |  Best: {self.best_val_dice:.4f} (Ep {self.best_epoch})")
            print(f"  LR: {current_lr:.2e}")
            print(f"  No-improve epochs: {self.epochs_without_improvement}/{self.config.EARLY_STOP_PATIENCE}")
            print("─" * 60)

            # Early stopping
            if self.epochs_without_improvement >= self.config.EARLY_STOP_PATIENCE:
                print("🛑 Early stopping: no improvement.")
                break

        # Final checkpoint
        self._save_checkpoint(epoch, float(val_dice), is_best=False, is_final=True)

        # Final testing
        print("\n" + "=" * 60)
        print("FINAL TESTING (loading best model)")
        print("=" * 60)

        best_ckpt_path = self.checkpoint_dir / "best.pth"
        if best_ckpt_path.exists():
            best_obj = torch.load(best_ckpt_path, map_location=self.device)
            if isinstance(best_obj, dict) and "model_state_dict" in best_obj:
                self.model.load_state_dict(best_obj["model_state_dict"])
            else:
                self.model.load_state_dict(best_obj)
        else:
            state_path = self.checkpoint_dir / "best_model.pth"
            best_state = torch.load(state_path, map_location=self.device)
            self.model.load_state_dict(best_state)

        test_results = self.validate(self.test_loader, split_name="Test")
        return test_results


def load_model_for_inference(checkpoint_path, device=DEVICE):
    """
    Utility used by test_model.py to load a model from checkpoint.
    Returns (model, checkpoint_dict).
    """
    from .config import Config
    from .model import UNet2D

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = UNet2D(
        input_channels=Config.IN_CHANNELS,
        num_classes=Config.NUM_CLASSES,
        base_filters=Config.BASE_FILTERS,
    ).to(device)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint

