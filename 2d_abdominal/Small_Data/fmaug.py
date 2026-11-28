import os
import math
import random
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler

# ---------- Optional: Mixed precision ----------
from torch.amp import autocast, GradScaler

# ---------- Optional: Weights & Biases ----------
import wandb

# ======================== W&B init (edit as needed) ======================== #
wandb.init(
    project="fmaug_pancreas_dynamic_small",
    name="1:1-FMAug-run1",
    config={"epochs": 100, "batch_size": 8, "learning_rate": 5e-4, "weight_decay": 1e-4},
)

# ======================== Reproducibility ======================== #
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

g = torch.Generator()
g.manual_seed(42)

# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".npy")]

        self.mri_slices, self.ct_slices = [], []
        self.mri_organ_slices, self.mri_non_organ_slices = [], []
        self.ct_organ_slices, self.ct_non_organ_slices = [], []

        for idx, file_path in enumerate(self.file_paths):
            data = np.load(file_path, allow_pickle=True).item()
            mask = data["mask"]
            filename = os.path.basename(file_path)
            if filename.startswith("MRI"):
                modality = "MRI"
            elif filename.startswith("CT"):
                modality = "CT"
            else:
                raise ValueError(f"Unknown modality in file: {filename}")

            if modality == "MRI":
                self.mri_slices.append(idx)
                (self.mri_organ_slices if np.any(mask) else self.mri_non_organ_slices).append(idx)
            else:
                self.ct_slices.append(idx)
                (self.ct_organ_slices if np.any(mask) else self.ct_non_organ_slices).append(idx)

        def percent(n, total): return 100.0 * n / total if total > 0 else 0.0
        print(f"Dataset loaded from: {folder_path}\nTotal slices: {len(self.file_paths)}")
        print(f"\n--- Modality Statistics ---")
        print(f"Total CT slices: {len(self.ct_slices)} ({percent(len(self.ct_slices), len(self.file_paths)):.2f}%)")
        print(f"  CT Organ: {len(self.ct_organ_slices)} ({percent(len(self.ct_organ_slices), len(self.ct_slices)):.2f}%)")
        print(f"  CT Non-Organ: {len(self.ct_non_organ_slices)} ({percent(len(self.ct_non_organ_slices), len(self.ct_slices)):.2f}%)")
        print(f"Total MRI slices: {len(self.mri_slices)} ({percent(len(self.mri_slices), len(self.file_paths)):.2f}%)")
        print(f"  MRI Organ: {len(self.mri_organ_slices)} ({percent(len(self.mri_organ_slices), len(self.mri_slices)):.2f}%)")
        print(f"  MRI Non-Organ: {len(self.mri_non_organ_slices)} ({percent(len(self.mri_non_organ_slices), len(self.mri_slices)):.2f}%)")
        print("---------------------------\n")

        # Optional: fast lookup from path -> index
        self.path_to_idx = {p: i for i, p in enumerate(self.file_paths)}

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        img = data["image"].astype(np.float32)
        msk = data["mask"].astype(np.float32)

        # Ensure CHW with single channel
        if img.ndim == 2:
            img = img[None, ...]
        if msk.ndim == 2:
            msk = msk[None, ...]

        img_tensor = torch.from_numpy(img)
        mask_tensor = torch.from_numpy(msk)
        return img_tensor, mask_tensor, self.file_paths[idx]

# ======================== Adaptive Balanced Sampler ======================== #
class AdaptiveDrainSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

        self.buckets = {
            "MRI_Organ": dataset.mri_organ_slices[:],
            "MRI_NonOrgan": dataset.mri_non_organ_slices[:],
            "CT_Organ": dataset.ct_organ_slices[:],
            "CT_NonOrgan": dataset.ct_non_organ_slices[:],
        }
        self.original_pools = {k: v[:] for k, v in self.buckets.items()}
        self.total_samples = sum(len(v) for v in self.buckets.values())
        self.length = self.total_samples // self.batch_size
        self._shuffle_all()

    def _shuffle_all(self):
        for k in self.buckets:
            random.shuffle(self.buckets[k])

    def _draw(self, category, n):
        samples = []
        while n > 0:
            if not self.buckets[category]:
                self.buckets[category] = self.original_pools[category][:]
                random.shuffle(self.buckets[category])
            take = min(n, len(self.buckets[category]))
            samples.extend(self.buckets[category][:take])
            self.buckets[category] = self.buckets[category][take:]
            n -= take
        return samples

    def _label_counts(self, indices):
        label_counter = Counter()
        ds = self.dataset
        for idx in indices:
            if idx in ds.ct_organ_slices:
                label_counter["CT_Organ"] += 1
            elif idx in ds.ct_non_organ_slices:
                label_counter["CT_NonOrgan"] += 1
            elif idx in ds.mri_organ_slices:
                label_counter["MRI_Organ"] += 1
            elif idx in ds.mri_non_organ_slices:
                label_counter["MRI_NonOrgan"] += 1
        return label_counter

    def __iter__(self):
        self._shuffle_all()
        keys = list(self.buckets.keys())
        weights = np.array([len(self.original_pools[k]) for k in keys], dtype=np.float32)
        weights /= max(weights.sum(), 1.0)

        for _ in range(self.length):
            counts = np.random.multinomial(self.batch_size, weights)
            batch = []
            for k, c in zip(keys, counts):
                batch.extend(self._draw(k, c))

            # Enforce: at least one MRI_NonOrgan and at least one Organ (MRI or CT)
            label_map = self._label_counts(batch)
            if label_map["MRI_NonOrgan"] < 1:
                # replace from largest present category
                biggest = max(label_map, key=lambda q: label_map[q]) if len(batch) > 0 else "CT_NonOrgan"
                replaced = False
                for i, idx in enumerate(list(batch)):
                    if idx in getattr(self.dataset, f"{biggest.lower()}_slices", []):
                        batch.pop(i)
                        replaced = True
                        break
                if not replaced and batch:
                    batch.pop()
                batch += self._draw("MRI_NonOrgan", 1)

            if (label_map["CT_Organ"] + label_map["MRI_Organ"]) < 1:
                batch.pop()
                # pick the organ pool with more elements originally
                if len(self.original_pools["MRI_Organ"]) >= len(self.original_pools["CT_Organ"]):
                    batch += self._draw("MRI_Organ", 1)
                else:
                    batch += self._draw("CT_Organ", 1)

            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.length

# ======================== Collate ======================== #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ======================== Paths and Loaders ======================== #
train_folder   = "/mnt/scratch1/sachindu/Small_Data/spleen/exp2_MRI_CT_1to1/train"
val_ct_folder  = "/mnt/scratch1/sachindu/Small_Data/spleen/exp2_MRI_CT_1to1/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp2_MRI_CT_1to1/val_mri"

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation CT samples: {len(val_ct_dataset)}, Validation MRI samples: {len(val_mri_dataset)}")

batch_size = wandb.config["batch_size"]
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(
    train_dataset,
    batch_sampler=train_sampler,
    collate_fn=custom_collate,
    num_workers=4,
    pin_memory=True,
    worker_init_fn=_seed_worker,
    generator=g,
)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# ======================== U-Net (clean skip connections) ======================== #
class UNet(nn.Module):
    def __init__(self, input_channels=1, n_classes=1):
        super().__init__()
        self.enc1_conv, self.enc1_pool = self._enc_block(input_channels, 32)
        self.enc2_conv, self.enc2_pool = self._enc_block(32, 64)
        self.enc3_conv, self.enc3_pool = self._enc_block(64, 128)

        self.bottleneck = self._double_conv(128, 256)

        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self._double_conv(128 + 128, 128)

        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self._double_conv(64 + 64, 64)

        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = self._double_conv(32 + 32, 32)

        self.out_layer = nn.Conv2d(32, n_classes, kernel_size=1)
        self.apply(self._init_weights)

    def _double_conv(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
        )

    def _enc_block(self, in_ch, out_ch):
        conv = self._double_conv(in_ch, out_ch)
        pool = nn.MaxPool2d(2, 2)
        return conv, pool

    def forward(self, x):
        e1 = self.enc1_conv(x)
        p1 = self.enc1_pool(e1)

        e2 = self.enc2_conv(p1)
        p2 = self.enc2_pool(e2)

        e3 = self.enc3_conv(p2)
        p3 = self.enc3_pool(e3)

        b = self.bottleneck(p3)

        d3 = self.upconv3(b)
        d3 = F.interpolate(d3, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.upconv2(d3)
        d2 = F.interpolate(d2, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)
        d1 = F.interpolate(d1, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.out_layer(d1)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

# ======================== Frequency-Mixed Augmentation (FMAug) ======================== #
class FourierButterworthHFCFilter(nn.Module):
    """
    Fourier-domain Butterworth high-pass filter. Precomputes a radial high-pass map;
    resizes on-the-fly if input spatial size differs.
    """
    def __init__(self, image_hw=(256, 256), d0_ratio=0.05, order=2, eps=1e-6):
        super().__init__()
        self.H, self.W = image_hw
        self.d0_ratio = float(d0_ratio)
        self.order = int(order)
        self.eps = eps

        u = torch.arange(self.H).float()
        v = torch.arange(self.W).float()
        uu = u - (self.H // 2)
        vv = v - (self.W // 2)
        D2 = uu[:, None] ** 2 + vv[None, :] ** 2
        D = torch.sqrt(D2 + eps)

        D0 = max(self.d0_ratio * min(self.H, self.W), 1.0)
        Hhp = 1.0 / (1.0 + (D0 / (D + eps)) ** (2 * self.order))  # high-pass emphasis
        self.register_buffer("Hhp", Hhp)  # (H, W)

    def forward(self, x):
        """
        x: (B, C, H, W) float
        returns: (B, C, H, W) float in [0,1]
        """
        B, C, H, W = x.shape
        if (H != self.H) or (W != self.W):
            Hhp = F.interpolate(self.Hhp[None, None, :, :], size=(H, W),
                                mode="bilinear", align_corners=False)[0, 0]
        else:
            Hhp = self.Hhp

        X = torch.fft.fft2(x)
        X = torch.fft.fftshift(X, dim=(-2, -1))
        Y = X * Hhp  # broadcast over H,W
        Y = torch.fft.ifftshift(Y, dim=(-2, -1))
        y = torch.fft.ifft2(Y).real

        # per-sample/channel min-max normalize
        y_min = y.amin(dim=(-1, -2), keepdim=True)
        y_max = y.amax(dim=(-1, -2), keepdim=True)
        y = (y - y_min) / (y_max - y_min + 1e-6)
        return y

def _rand_box(H, W, lambda_beta=1.0):
    lam = torch.distributions.Beta(lambda_beta, lambda_beta).sample().item()
    cut_rat = math.sqrt(1.0 - lam)
    cut_h = max(1, int(H * cut_rat))
    cut_w = max(1, int(W * cut_rat))
    cy = random.randint(0, H - 1)
    cx = random.randint(0, W - 1)
    y1 = max(cy - cut_h // 2, 0); y2 = min(y1 + cut_h, H)
    x1 = max(cx - cut_w // 2, 0); x2 = min(x1 + cut_w, W)
    return y1, y2, x1, x2

class FMAug(nn.Module):
    """
    FreeSDG-style frequency augmentation: sample two HFC views (different cutoffs),
    then locally mix with a CutMix-style rectangle mask.
    """
    def __init__(self, image_hw=(256, 256), d0_ratio_list=(0.01, 0.02, 0.03, 0.05, 0.08, 0.10),
                 order=2, n_views=2, lambda_beta=1.0):
        super().__init__()
        self.H, self.W = image_hw
        self.n_views = n_views
        self.lambda_beta = lambda_beta
        self.filters = nn.ModuleList([
            FourierButterworthHFCFilter(image_hw=image_hw, d0_ratio=d0, order=order)
            for d0 in d0_ratio_list
        ])

    @torch.no_grad()
    def forward(self, x):
        B, C, H, W = x.shape
        assert (H, W) == (self.H, self.W), (
            f"FMAug expects {(self.H,self.W)}, got {(H,W)}. "
            f"Re-init FMAug with your crop size or resize the inputs."
        )
        idxs = random.sample(range(len(self.filters)), k=self.n_views)
        v1 = self.filters[idxs[0]](x)
        v2 = self.filters[idxs[1]](x) if self.n_views > 1 else v1

        y1, y2, x1, x2 = _rand_box(H, W, self.lambda_beta)
        mask = torch.zeros((1, 1, H, W), device=x.device, dtype=x.dtype)
        mask[:, :, y1:y2, x1:x2] = 1.0

        x_aug = mask * v1 + (1.0 - mask) * v2
        return x_aug.clamp(0.0, 1.0)

# ======================== Loss & Metrics ======================== #
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.register_buffer("pw", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, y_pred, y_true):
        bce_per_element = F.binary_cross_entropy_with_logits(
            y_pred, y_true, reduction="none", pos_weight=self.pw.to(y_pred.device)
        )
        pt = torch.exp(-bce_per_element)
        focal_loss = (self.focal_weight * (1 - pt) ** self.gamma * bce_per_element).mean()

        y_pred_sigmoid = torch.sigmoid(y_pred)
        intersection = (y_pred_sigmoid * y_true).sum(dim=(1, 2, 3))
        union = y_pred_sigmoid.sum(dim=(1, 2, 3)) + y_true.sum(dim=(1, 2, 3))
        dice_loss = 1 - (2.0 * intersection + 1e-5) / (union + 1e-5)
        dice_loss = dice_loss.mean()

        return self.alpha * focal_loss + (1 - self.alpha) * dice_loss

def dice_coefficient_2d(pred, true, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * true).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + true.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()

def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2.0 * intersection + smooth) / (union + smooth)

def compute_3d_dice(model, val_loader, device, dataset_name="Validation"):
    model.eval()
    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})

    with torch.no_grad():
        for x, y, file_names in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            outputs = model(x)
            for j in range(x.size(0)):
                file_name = os.path.basename(file_names[j])
                parts = file_name.split("_")
                patient_id = parts[1] if len(parts) > 2 else parts[0]
                try:
                    slice_number = int(parts[-1].replace(".npy", ""))
                except ValueError:
                    slice_number = j

                predicted_slice = torch.sigmoid(outputs[j]).cpu().squeeze(0).numpy()
                ground_truth_slice = y[j].cpu().squeeze(0).numpy()

                patient_volumes[patient_id]["slices"][slice_number] = predicted_slice
                patient_volumes[patient_id]["gt_slices"][slice_number] = ground_truth_slice

    patient_dice_scores = {}
    for patient_id, data in patient_volumes.items():
        if not data["slices"]:
            continue
        sorted_slices = sorted(data["slices"].keys())
        pred_volume = np.stack([data["slices"][s] for s in sorted_slices], axis=0)
        gt_volume = np.stack([data["gt_slices"][s] for s in sorted_slices], axis=0)
        patient_dice_scores[patient_id] = dice_coefficient_3d(pred_volume, gt_volume)

    if len(patient_dice_scores) == 0:
        print(f"[WARN] No patient volumes assembled for {dataset_name}.")
        return 0.0

    avg_dice_score = np.mean(list(patient_dice_scores.values()))
    print(f"\n--- {dataset_name} 3D Dice --- Avg: {avg_dice_score:.4f}")
    return avg_dice_score

# ======================== Training Loop ======================== #
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(model.parameters(), lr=wandb.config["learning_rate"], weight_decay=wandb.config["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, min_lr=1e-5, verbose=True)
    loss_fn = CombinedLoss(alpha=0.5).to(device)

    use_cuda = torch.cuda.is_available()
    scaler = GradScaler(enabled=use_cuda)
    autocast_dev = "cuda" if use_cuda else "cpu"

    best_val_dice = 0.0
    checkpoint_dir = "checkpoints_fm/spleen/fmaug/1to1"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ---- Build FMAug based on one sample size ---- #
    sample_imgs, _, _ = next(iter(train_loader))
    _, _, H, W = sample_imgs.shape
    fmaug = FMAug(image_hw=(H, W),
                  d0_ratio_list=(0.01, 0.02, 0.03, 0.05, 0.08, 0.10),
                  order=2, n_views=2, lambda_beta=1.0).to(device)

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        for inputs, masks, _ in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            masks  = (masks > 0).float().to(device, non_blocking=True)

            with torch.no_grad():
                inputs_aug = fmaug(inputs)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=autocast_dev, enabled=use_cuda):
                outputs = model(inputs_aug)
                loss = loss_fn(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_train_loss += loss.item()
            with torch.no_grad():
                epoch_train_dice += dice_coefficient_2d(outputs, masks)

        epoch_train_loss /= len(train_loader)
        epoch_train_dice /= len(train_loader)

        val_ct_dice  = compute_3d_dice(model, val_ct_loader,  device, dataset_name="Validation CT")
        val_mri_dice = compute_3d_dice(model, val_mri_loader, device, dataset_name="Validation MRI")
        avg_val_dice = 0.5 * (val_ct_dice + val_mri_dice)

        scheduler.step(1.0 - avg_val_dice)

        wandb.log({
            "Train Loss": epoch_train_loss,
            "Train Dice": epoch_train_dice,
            "Validation CT Dice": val_ct_dice,
            "Validation MRI Dice": val_mri_dice,
            "Avg Val Dice": avg_val_dice,
            "Learning Rate": optimizer.param_groups[0]['lr'],
        }, step=epoch)

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            model_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), model_path)
            # (W&B Artifacts are recommended; simple file log for brevity)
            wandb.save(model_path)
            print(f"✅ Best Model Saved (Avg Val Dice: {best_val_dice:.4f})")

        print(f"\nEpoch {epoch+1}/{num_epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Dice: {epoch_train_dice:.4f} | "
              f"Val CT Dice: {val_ct_dice:.4f} | Val MRI Dice: {val_mri_dice:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

    final_model_path = os.path.join(checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    wandb.save(final_model_path)
    print("✅ Final Model Saved")
    wandb.log({"Final Train Loss": epoch_train_loss, "Final Avg Val Dice": avg_val_dice})
    wandb.finish()

# ======================== Run ======================== #
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(input_channels=1, n_classes=1).to(device)
    print("✅ Model device:", next(model.parameters()).device)

    train_model(
        model,
        train_loader=train_loader,
        val_ct_loader=val_ct_loader,
        val_mri_loader=val_mri_loader,
        device=device,
        num_epochs=wandb.config["epochs"],
    )
