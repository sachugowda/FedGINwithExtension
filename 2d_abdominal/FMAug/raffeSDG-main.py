import os
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler
import wandb  # ✅ W&B Change

# ✅ Initialize W&B
wandb.init(project="spleen_alldata", name="ALL-raffeSDG-123",
           config={"epochs": 100, "batch_size": 8, "learning_rate": 5e-4, "weight_decay": 1e-4})

# ======================== Reproducibility ======================== #
np.random.seed(123)
torch.manual_seed(123)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f)
                           for f in os.listdir(folder_path) if f.endswith('.npy')]
        self.mri_slices, self.ct_slices = [], []
        self.mri_organ_slices, self.mri_non_organ_slices = [], []
        self.ct_organ_slices, self.ct_non_organ_slices = [], []

        for idx, file_path in enumerate(self.file_paths):
            data = np.load(file_path, allow_pickle=True).item()
            mask = data['mask']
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

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        img_tensor = torch.tensor(data['image'].astype(np.float32)).unsqueeze(0)
        mask_tensor = torch.tensor(data['mask'].astype(np.float32)).unsqueeze(0)
        return img_tensor, mask_tensor, self.file_paths[idx]

# ======================== Adaptive Balanced Sampler ======================== #
class AdaptiveDrainSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

        self.buckets = {
            'MRI_Organ': dataset.mri_organ_slices[:],
            'MRI_NonOrgan': dataset.mri_non_organ_slices[:],
            'CT_Organ': dataset.ct_organ_slices[:],
            'CT_NonOrgan': dataset.ct_non_organ_slices[:]
        }
        self.original_pools = {k: v[:] for k, v in self.buckets.items()}
        self.total_samples = sum(len(v) for v in self.buckets.values())
        self.length = self.total_samples // self.batch_size
        self._shuffle_all()

        self.mandatory_per_batch = {'MRI_NonOrgan': 1, 'Organ': 1}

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

    def __iter__(self):
        self._shuffle_all()

        keys = list(self.buckets.keys())
        weights = np.array([len(self.original_pools[k]) for k in keys], dtype=np.float32)
        weights /= weights.sum()

        for _ in range(self.length):
            counts = np.random.multinomial(self.batch_size, weights)
            batch = []

            # Sample initial batch based on proportions
            for k, c in zip(keys, counts):
                batch.extend(self._draw(k, c))

            # Ensure constraints (at least 1 MRI_NonOrgan + 1 Organ slice)
            label_map = self._label_counts(batch)

            if label_map['MRI_NonOrgan'] < 1:
                batch.pop()
                batch += self._draw('MRI_NonOrgan', 1)
            if label_map['CT_Organ'] + label_map['MRI_Organ'] < 1:
                batch.pop()
                if len(self.original_pools['MRI_Organ']) > len(self.original_pools['CT_Organ']):
                    batch += self._draw('MRI_Organ', 1)
                else:
                    batch += self._draw('CT_Organ', 1)

            random.shuffle(batch)
            yield batch

    def _label_counts(self, indices):
        label_counter = Counter()
        for idx in indices:
            if idx in self.dataset.ct_organ_slices:
                label_counter['CT_Organ'] += 1
            elif idx in self.dataset.ct_non_organ_slices:
                label_counter['CT_NonOrgan'] += 1
            elif idx in self.dataset.mri_organ_slices:
                label_counter['MRI_Organ'] += 1
            elif idx in self.dataset.mri_non_organ_slices:
                label_counter['MRI_NonOrgan'] += 1
        return label_counter

    def __len__(self):
        return self.length

# ======================== Custom Collate Function ======================== #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ======================== Paths and Loaders ======================== #
train_folder = "/mnt/scratch1/sachindu/Data/All/spleen/train"
val_ct_folder = "/mnt/scratch1/sachindu/Data/All/spleen/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Data/All/spleen/val_mri"

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation CT samples: {len(val_ct_dataset)}, Validation MRI samples: {len(val_mri_dataset)}")

batch_size = 8
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(train_dataset, batch_sampler=train_sampler,
                          collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# ======================== RaffeSDG FreeAug Implementation ======================== #

# RaffeSDG FreeAug (faithful to the paper)
# Random Frequency Filtering (Butterworth HPF, channel-wise, per-sample) + Homologous Sample Blending (continuous mask)
# Reference: "RaffeSDG: Random Frequency Filtering enabled Single-source Domain Generalization for Medical Image Segmentation"


class RaffeSDGFreeAug:
    """
    RaffeSDG FreeAug
    Step 1: Random Frequency Filtering (Butterworth high-pass) in shifted spectrum
            - Per-sample, per-channel random (D0, n), with D0 ≤ d0_max_ratio * r, n ∈ [1, n_max]
    Step 2: Homologous Sample Blending with continuous radial mask (per-image random center)

    Args:
        d0_max_ratio (float): Upper bound for D0 ratio (≤ 0.04 recommended in paper).
        n_max (int): Maximum Butterworth order (≤ 3 recommended).
        num_filters (int): Number of filtered variants to generate per call (≥ 2 to enable blending).
        clamp (bool): If True, clamp outputs to [0, 1]. Disable if you work with standardized tensors.
        eps (float): Small epsilon to avoid division by zero in radial distance.
    """
    def __init__(
        self,
        d0_max_ratio: float = 0.04,
        n_max: int = 3,
        num_filters: int = 2,
        clamp: bool = True,
        eps: float = 1e-6,
    ):
        assert d0_max_ratio > 0.0, "d0_max_ratio must be positive."
        assert n_max >= 1, "n_max must be ≥ 1."
        assert num_filters >= 1, "num_filters must be ≥ 1."
        self.d0_max_ratio = float(d0_max_ratio)
        self.n_max = int(n_max)
        self.num_filters = int(num_filters)
        self.clamp = bool(clamp)
        self.eps = float(eps)

    @staticmethod
    def _radial_grid(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Radial distance grid centered at (H/2, W/2), aligned to fftshift domain. Shape: [1,1,H,W]."""
        u = torch.arange(W, device=device, dtype=dtype)
        v = torch.arange(H, device=device, dtype=dtype)
        U, V = torch.meshgrid(u, v, indexing="xy")
        D = torch.sqrt((U - W / 2) ** 2 + (V - H / 2) ** 2)  # [H, W]
        return D.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

    @staticmethod
    def _image_diag_max(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Maximum spatial distance for mask normalization."""
        return torch.sqrt(torch.tensor(H * H + W * W, device=device, dtype=dtype))

    def _build_hp_filters(
        self, B: int, C: int, H: int, W: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """
        Build per-sample, per-channel Butterworth HP filters in the shifted frequency domain.
        Returns:
            filters: [B, C, H, W], real-valued in [0,1].
        """
        # Radial grid (broadcastable)
        D = self._radial_grid(H, W, device, dtype)  # [1,1,H,W]
        D = torch.clamp(D, min=self.eps)

        # Spectrum radius r and per-(b,c) D0, n
        r = min(H, W) / 2.0
        # Sample D0 in (small positive, d0_max_ratio * r]
        D0 = torch.empty((B, C, 1, 1), device=device, dtype=dtype)
        n_orders = torch.empty((B, C, 1, 1), device=device, dtype=dtype)

        # Fill D0 and n per (b,c)
        for b in range(B):
            for c in range(C):
                d0_ratio = random.uniform(1e-4, self.d0_max_ratio)  # avoid 0
                n_order = random.randint(1, self.n_max)
                D0[b, c, 0, 0] = d0_ratio * r
                n_orders[b, c, 0, 0] = float(2 * n_order)  # store 2n for direct use

        # Butterworth high-pass: eta = 1 / (1 + (D0/D)^(2n))
        # Compute (D0/D)^(2n) with broadcasting
        ratio = (D0 / D)  # [B,C,H,W]
        eta = 1.0 / (1.0 + torch.pow(ratio, n_orders))  # [B,C,H,W]
        return eta

    def _apply_frequency_filter_once(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply one round of per-sample, per-channel random HP Butterworth filtering in the shifted spectrum.
        Args:
            x: [B, C, H, W], real
        Returns:
            x_filtered: [B, C, H, W], real
        """
        assert x.dim() == 4, "Input must be [B, C, H, W]."
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype

        # FFT -> shift to center DC
        X = torch.fft.fft2(x, dim=(-2, -1))
        X_shift = torch.fft.fftshift(X, dim=(-2, -1))

        # Build per-sample, per-channel filters
        filters = self._build_hp_filters(B, C, H, W, device, dtype)  # [B,C,H,W], real

        # Multiply in shifted domain, unshift, iFFT
        Xf_shift = X_shift * filters
        Xf = torch.fft.ifftshift(Xf_shift, dim=(-2, -1))
        x_filt = torch.fft.ifft2(Xf, dim=(-2, -1)).real

        if self.clamp:
            x_filt = torch.clamp(x_filt, 0.0, 1.0)
        return x_filt

    def _continuous_mask_batch(self, B: int, C: int, H: int, W: int, device, dtype) -> torch.Tensor:
        """
        Per-image continuous radial mask M(a,b) = sqrt((a-ch)^2 + (b-cw)^2) / Dmax.
        Returns:
            M: [B, C, H, W], broadcast across channels of each image.
        """
        a = torch.arange(H, device=device, dtype=dtype)[:, None]  # [H,1]
        b = torch.arange(W, device=device, dtype=dtype)[None, :]  # [1,W]
        Dmax = self._image_diag_max(H, W, device, dtype)

        Ms = []
        for _ in range(B):
            ch = random.randint(0, H - 1)
            cw = random.randint(0, W - 1)
            dist = torch.sqrt((a - ch) ** 2 + (b - cw) ** 2) / Dmax  # [H,W] in ~[0,1]
            Ms.append(dist)
        M = torch.stack(Ms, dim=0)              # [B,H,W]
        M = M.unsqueeze(1).expand(-1, C, -1, -1)  # [B,C,H,W]
        return M

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RaffeSDG FreeAug.
        Args:
            x: [B, C, H, W], real tensor in [0,1] (or standardized if clamp=False)
        Returns:
            x_aug: [B, C, H, W]
        """
        assert x.dim() == 4, "Input must be [B, C, H, W]."
        B, C, H, W = x.shape
        device, dtype = x.device, x.dtype

        # Step 1: produce K filtered variants
        variants = [self._apply_frequency_filter_once(x) for _ in range(self.num_filters)]

        # Step 2: homologous blending if K >= 2
        if len(variants) >= 2:
            x_m, x_n = variants[0], variants[1]
            M = self._continuous_mask_batch(B, C, H, W, device, dtype)  # [B,C,H,W]
            x_aug = M * x_m + (1.0 - M) * x_n
        else:
            x_aug = variants[0]

        if self.clamp:
            x_aug = torch.clamp(x_aug, 0.0, 1.0)
        return x_aug

# Initialize FreeAug
freeaug = RaffeSDGFreeAug(d0_max_ratio=0.04, n_max=3, num_filters=2, clamp=True)

# ======================== Model Definition ======================== #
class UNet(nn.Module):
    def __init__(self, input_channels=1, n_classes=1):
        super(UNet, self).__init__()

        # Encoder
        self.enc1 = self.contract_block(input_channels, 32)
        self.enc2 = self.contract_block(32, 64)
        self.enc3 = self.contract_block(64, 128)

        # Bottleneck
        self.bottleneck = self.double_conv(128, 256)

        # Decoder
        self.upconv3 = self.up_block(256, 128)
        self.upconv2 = self.up_block(128, 64)
        self.upconv1 = self.up_block(64, 32)

        # Output Layer
        self.out_layer = nn.Conv2d(32, n_classes, kernel_size=1)

        # Initialize weights
        self.apply(self._init_weights)

    def double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3)
        )

    def contract_block(self, in_channels, out_channels):
        return nn.Sequential(
            self.double_conv(in_channels, out_channels),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            self.double_conv(out_channels * 2, out_channels)
        )

    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)

        bottleneck = self.bottleneck(enc3)

        dec3 = self.upconv3[0](bottleneck)
        dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode="bilinear", align_corners=False)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.upconv3[1](dec3)

        dec2 = self.upconv2[0](dec3)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode="bilinear", align_corners=False)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.upconv2[1](dec2)

        dec1 = self.upconv1[0](dec2)
        dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode="bilinear", align_corners=False)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.upconv1[1](dec1)

        output = self.out_layer(dec1)
        output = F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)
        return output

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

# ====================== Combined Focal + Dice Loss ====================== #
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))

    def forward(self, y_pred, y_true):
        bce_per_element = nn.functional.binary_cross_entropy_with_logits(
            y_pred, y_true, reduction='none', pos_weight=self.pos_weight.to(y_pred.device)
        )
        pt = torch.exp(-bce_per_element)
        focal_loss = (self.focal_weight * (1 - pt) ** self.gamma * bce_per_element).mean()

        y_pred_sigmoid = torch.sigmoid(y_pred)
        intersection = (y_pred_sigmoid * y_true).sum(dim=(1,2,3))
        union = y_pred_sigmoid.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3))
        dice_loss = 1 - (2. * intersection + 1e-5) / (union + 1e-5)
        dice_loss = dice_loss.mean()

        return self.alpha * focal_loss + (1 - self.alpha) * dice_loss

# ====================== Dice Metrics ====================== #
def dice_coefficient_2d(pred, true, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * true).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + true.sum(dim=(1,2,3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean().item()

def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2. * intersection + smooth) / (union + smooth)

def compute_3d_dice(model, val_loader, device, dataset_name="Validation"):
    model.eval()
    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})

    with torch.no_grad():
        for x, y, file_names in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            outputs = model(x)

            for j in range(x.size(0)):
                file_name = os.path.basename(file_names[j])
                patient_id = file_name.split('_')[1]
                slice_number = int(file_name.split('_')[-1].replace('.npy', ''))

                predicted_slice = torch.sigmoid(outputs[j]).cpu().squeeze(0).numpy()
                ground_truth_slice = y[j].cpu().squeeze(0).numpy()

                patient_volumes[patient_id]["slices"][slice_number] = predicted_slice
                patient_volumes[patient_id]["gt_slices"][slice_number] = ground_truth_slice

    patient_dice_scores = {}
    for patient_id, data in patient_volumes.items():
        sorted_slices = sorted(data["slices"].keys())
        pred_volume = np.stack([data["slices"][s] for s in sorted_slices], axis=0)
        gt_volume = np.stack([data["gt_slices"][s] for s in sorted_slices], axis=0)
        patient_dice_scores[patient_id] = dice_coefficient_3d(pred_volume, gt_volume)

    avg_dice_score = np.mean(list(patient_dice_scores.values()))
    print(f"\nAverage {dataset_name} 3D Dice Score: {avg_dice_score:.4f}")
    return avg_dice_score

# ====================== Training Loop ====================== #
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, min_lr=1e-5)
    loss_fn = CombinedLoss(alpha=0.5).to(device)
    scaler = torch.amp.GradScaler()

    best_val_dice = 0.0
    checkpoint_dir = "checkpoints_ds_raffesdg/spleen/ALL/123"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        for inputs, masks, _ in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # Apply RaffeSDG FreeAug
            with torch.no_grad():
                inputs_aug = freeaug(inputs)

            optimizer.zero_grad()
            with autocast(device_type="cuda"):
                outputs = model(inputs_aug)
                loss = loss_fn(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_train_loss += loss.item()
            with torch.no_grad():
                dice_score_2d = dice_coefficient_2d(outputs, masks)
                epoch_train_dice += dice_score_2d

        epoch_train_loss /= len(train_loader)
        epoch_train_dice /= len(train_loader)

        val_ct_dice = compute_3d_dice(model, val_ct_loader, device, dataset_name="Validation CT")
        val_mri_dice = compute_3d_dice(model, val_mri_loader, device, dataset_name="Validation MRI")
        avg_val_dice = (val_ct_dice + val_mri_dice) / 2
        avg_val_loss = (1 - val_ct_dice + 1 - val_mri_dice) / 2

        scheduler.step(avg_val_loss)

        # ✅ Log metrics to W&B
        wandb.log({
            "Train Loss": epoch_train_loss,
            "Train Dice": epoch_train_dice,
            "Validation CT Dice": val_ct_dice,
            "Validation MRI Dice": val_mri_dice,
            "Learning Rate": optimizer.param_groups[0]['lr']
        }, step=epoch)

        # ✅ Save best model to W&B
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            model_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), model_path)
            wandb.save(model_path)
            print(f"✅ Best Model Saved (Avg Val Dice: {best_val_dice:.4f})")

        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Dice: {epoch_train_dice:.4f}")
        print(f"Val CT Dice: {val_ct_dice:.4f} | Val MRI Dice: {val_mri_dice:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")

    final_model_path = os.path.join(checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    wandb.save(final_model_path)
    print("✅ Final Model Saved")

    wandb.log({"Final Train Loss": epoch_train_loss, "Final Val Dice": avg_val_dice})
    wandb.finish()

# ✅ Run Training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(input_channels=1, n_classes=1).to(device)
print("✅ Model is on:", next(model.parameters()).device)
train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100)