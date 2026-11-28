import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import Counter, defaultdict
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler
import torchvision.ops as ops
import wandb
from tqdm import tqdm

# ======================== CONFIG & SETUP ======================== #
CONFIG = {
    # Training
    "epochs": 100,
    "batch_size": 8,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "num_workers": 4,

    # Loss
    "focal_alpha": 0.5,
    "focal_gamma": 2.0,
    "focal_weight": 0.25,
    "pos_weight": 3.0,

    # Pro-RandConv Augmentation (from paper: arXiv:2304.00424)
    "pro_randconv_l_max": 6,  # Paper recommends 10 (tradeoff with computation)
    "pro_randconv_offset_scale": 0.2,  # 0.2 for small images, 0.5 for large (medical slices are small)

    # Paths
    "train_folder": "/mnt/scratch1/sachindu/Data/Small/spleen/exp3_MRI_CT_1to2/train",
    "val_ct_folder": "/mnt/scratch1/sachindu/Data/Small/spleen/exp3_MRI_CT_1to2/val_ct",
    "val_mri_folder": "/mnt/scratch1/sachindu/Data/Small/spleen/exp3_MRI_CT_1to2/val_mri",
    "checkpoint_dir": "checkpoints_prorc/spleen/1:2/215",

    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ✅ Speed up Matrix Multiplications on newer GPUs (Ampere+)
torch.set_float32_matmul_precision('high')

wandb.init(
    project="spleen",
    name="1:2-ProRC-215",
    config=CONFIG,
)

# ======================== Reproducibility ======================== #
np.random.seed(215)
torch.manual_seed(215)
# Benchmark=True is faster if input sizes are constant (which they usually are in UNet)
torch.backends.cudnn.benchmark = True 
torch.backends.cudnn.deterministic = False # False is generally faster for training

# ======================== Dataset Loader (Optimized) ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        
        # ✅ Optimization: Metadata Caching
        cache_path = os.path.join(folder_path, "dataset_metadata_cache.pt")
        
        if os.path.exists(cache_path):
            print(f"⚡ Loading cached dataset info from {cache_path}...")
            metadata = torch.load(cache_path)
            self.file_paths = metadata['file_paths']
            self.mri_slices = metadata['mri_slices']
            self.ct_slices = metadata['ct_slices']
            self.mri_organ_slices = metadata['mri_organ_slices']
            self.mri_non_organ_slices = metadata['mri_non_organ_slices']
            self.ct_organ_slices = metadata['ct_organ_slices']
            self.ct_non_organ_slices = metadata['ct_non_organ_slices']
        else:
            print(f"Scanning dataset at: {folder_path}...")
            self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
            self.mri_slices, self.ct_slices = [], []
            self.mri_organ_slices, self.mri_non_organ_slices = [], []
            self.ct_organ_slices, self.ct_non_organ_slices = [], []

            # Using tqdm here because this can be slow on first run
            for idx, file_path in enumerate(tqdm(self.file_paths, desc="Indexing Dataset")):
                data = np.load(file_path, allow_pickle=True).item()
                mask = data['mask']
                filename = os.path.basename(file_path)
                
                if filename.startswith("MRI"):
                    self.mri_slices.append(idx)
                    (self.mri_organ_slices if np.any(mask) else self.mri_non_organ_slices).append(idx)
                elif filename.startswith("CT"):
                    self.ct_slices.append(idx)
                    (self.ct_organ_slices if np.any(mask) else self.ct_non_organ_slices).append(idx)
            
            # Save cache
            torch.save({
                'file_paths': self.file_paths,
                'mri_slices': self.mri_slices, 'ct_slices': self.ct_slices,
                'mri_organ_slices': self.mri_organ_slices, 'mri_non_organ_slices': self.mri_non_organ_slices,
                'ct_organ_slices': self.ct_organ_slices, 'ct_non_organ_slices': self.ct_non_organ_slices
            }, cache_path)
            print("✅ Cache saved.")

        self._print_stats()

    def _print_stats(self):
        def percent(n, total): return 100.0 * n / total if total > 0 else 0.0
        print(f"\n--- Modality Statistics ---")
        print(f"Total CT: {len(self.ct_slices)} | Total MRI: {len(self.mri_slices)}")
        print(f"CT Organ: {len(self.ct_organ_slices)} | MRI Organ: {len(self.mri_organ_slices)}")
        print("---------------------------\n")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        # Ensure float32 immediately
        img_tensor = torch.from_numpy(data['image']).float().unsqueeze(0)
        mask_tensor = torch.from_numpy(data['mask']).float().unsqueeze(0)
        return img_tensor, mask_tensor, self.file_paths[idx]

# ======================== Adaptive Sampler (Unchanged Logic) ======================== #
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
            for k, c in zip(keys, counts):
                batch.extend(self._draw(k, c))

            label_map = self._label_counts(batch)
            if label_map['MRI_NonOrgan'] < 1:
                batch.pop()
                batch += self._draw('MRI_NonOrgan', 1)
            
            # Re-check counts
            label_map = self._label_counts(batch)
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
            if idx in self.dataset.ct_organ_slices: label_counter['CT_Organ'] += 1
            elif idx in self.dataset.ct_non_organ_slices: label_counter['CT_NonOrgan'] += 1
            elif idx in self.dataset.mri_organ_slices: label_counter['MRI_Organ'] += 1
            elif idx in self.dataset.mri_non_organ_slices: label_counter['MRI_NonOrgan'] += 1
        return label_counter

    def __len__(self):
        return self.length

def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ======================== Initialization ======================== #
train_folder = CONFIG["train_folder"]
val_ct_folder = CONFIG["val_ct_folder"]
val_mri_folder = CONFIG["val_mri_folder"]

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

batch_size = CONFIG["batch_size"]
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)

# ✅ Optimization: persistent_workers=True keeps workers alive between epochs
train_loader = DataLoader(
    train_dataset, 
    batch_sampler=train_sampler, 
    collate_fn=custom_collate, 
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
    persistent_workers=True, 
    prefetch_factor=2
)
val_ct_loader = DataLoader(
    val_ct_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
)
val_mri_loader = DataLoader(
    val_mri_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=True,
)

# ======================== Model (UNet) ======================== #
class UNet(nn.Module):
    def __init__(self, input_channels=1, n_classes=1):
        super(UNet, self).__init__()
        self.enc1 = self.contract_block(input_channels, 32)
        self.enc2 = self.contract_block(32, 64)
        self.enc3 = self.contract_block(64, 128)
        self.bottleneck = self.double_conv(128, 256)
        self.upconv3 = self.up_block(256, 128)
        self.upconv2 = self.up_block(128, 64)
        self.upconv1 = self.up_block(64, 32)
        self.out_layer = nn.Conv2d(32, n_classes, kernel_size=1)
        self.apply(self._init_weights)

    def double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3)
        )

    def contract_block(self, in_channels, out_channels):
        return nn.Sequential(self.double_conv(in_channels, out_channels), nn.MaxPool2d(2))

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
        return F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None: nn.init.zeros_(m.bias)

# ======================== Progressive Random Convolutions (Pro-RandConv) ======================== #
# Based on: Progressive Random Convolutions for Single Domain Generalization (arXiv:2304.00424)
# Key improvements:
# 1. Weights re-sampled per mini-batch (not persistent parameters)
# 2. Gaussian smoothing sigma sampled per batch
# 3. Correct hyperparameters (σ_γ=σ_β=0.5, b_g=1.0)
# 4. Configurable offset scale based on image size

class RandConvBlock(nn.Module):
    """
    Random Convolution Block with deformable offsets and affine transformation.
    All parameters are sampled per forward pass (per mini-batch) as per paper.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, offset_scale_max=0.2, device='cuda'):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.offset_scale_max = offset_scale_max  # b^Δ in paper (0.2 for small images, 0.5 for large)
        self.device = device
        
        # Hyperparameters from paper Section 6.2
        self.sigma_w = 1.0 / np.sqrt(kernel_size ** 2 * in_channels)  # Weight initialization
        self.b_g = 1.0  # Gaussian smoothing upper bound
        self.epsilon = 1e-2  # Small value for uniform sampling
        self.sigma_gamma = 0.5  # σ^γ for contrast diversification
        self.sigma_beta = 0.5   # σ^β for contrast diversification

    def _sample_gaussian_smoothed_weight(self, device):
        """Sample weight with Gaussian smoothing (per batch as per paper)."""
        # Sample base weight
        weight = torch.normal(
            mean=0.0,
            std=self.sigma_w,
            size=(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size),
            device=device,
        )
        
        # Sample Gaussian smoothing scale per batch (σ^g ~ U(ε, b^g))
        sigma_g = torch.empty((), device=device).uniform_(self.epsilon, self.b_g)
        
        # Create Gaussian filter
        center = self.kernel_size // 2
        gaussian_filter = torch.zeros(
            (self.kernel_size, self.kernel_size),
            device=device,
            dtype=torch.float32
        )
        for i in range(self.kernel_size):
            for j in range(self.kernel_size):
                gaussian_filter[i, j] = torch.exp(
                    -((i - center) ** 2 + (j - center) ** 2) / (2 * sigma_g ** 2)
                )
        
        # Apply Gaussian smoothing to weight
        weight = weight * gaussian_filter.unsqueeze(0).unsqueeze(0)
        return weight

    def forward(self, x, mask=None):
        """
        Forward pass with all parameters sampled per batch.
        
        Args:
            x: (B, C, H, W) input image tensor
            mask: (B, 1, H, W) optional mask tensor - if provided, will be 
                  transformed with same geometric offsets as image
        
        Returns:
            If mask is None: augmented image only
            If mask is provided: (augmented_image, transformed_mask)
        """
        device = x.device
        b, c, h, w = x.shape

        # 1. Sample weight with Gaussian smoothing (per batch)
        weight = self._sample_gaussian_smoothed_weight(device)

        # 2. Sample deformable offsets (per batch) - SAME for image and mask
        # Offset scale: U(ε, b^Δ) as per paper Section 6.2
        offset_std = torch.empty((), device=device).uniform_(self.epsilon, self.offset_scale_max)
        offsets = torch.randn(
            b,
            2 * self.kernel_size * self.kernel_size,
            h,
            w,
            device=device,
        ) * offset_std

        # 3. Deformable convolution (texture diversification) - applies geometric transform
        deform_out = ops.deform_conv2d(
            x,
            offsets,
            weight,
            padding=self.padding,
            dilation=self.dilation,
            stride=self.stride,
        )

        # 4. Standardization
        standardized = (deform_out - deform_out.mean(dim=(2, 3), keepdim=True)) / (
            deform_out.std(dim=(2, 3), keepdim=True) + 1e-8
        )

        # 5. Affine transformation (contrast diversification) - ONLY for image
        # γ ~ N(0, 0.5²), β ~ N(0, 0.5²) as per paper
        gamma = torch.normal(mean=0.0, std=self.sigma_gamma, size=(), device=device)
        beta = torch.normal(mean=0.0, std=self.sigma_beta, size=(), device=device)
        affined = standardized * gamma + beta

        # 6. Non-linearity
        x_aug = torch.tanh(affined)
        
        # If mask provided, apply same geometric transformation (but NO contrast/affine)
        if mask is not None:
            # For mask: use identity kernel to preserve mask values while applying same offsets
            # Create identity kernel: center = 1.0, others = 0
            mask_weight = torch.zeros(
                (1, 1, self.kernel_size, self.kernel_size),
                device=device,
                dtype=weight.dtype
            )
            center = self.kernel_size // 2
            mask_weight[0, 0, center, center] = 1.0
            
            # Apply same deformable offsets to mask (geometric transformation only)
            mask_deformed = ops.deform_conv2d(
                mask,
                offsets,  # Same offsets as image - ensures geometric alignment
                mask_weight,
                padding=self.padding,
                dilation=self.dilation,
                stride=self.stride,
            )
            # Clamp mask to [0, 1] after deformation
            mask_deformed = torch.clamp(mask_deformed, 0.0, 1.0)
            return x_aug, mask_deformed
        
        return x_aug


class ProgRandConvBlock(nn.Module):
    """
    Progressive Random Convolution Block.
    Recursively stacks random convolution layers (1 to L_max) with same structure.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, l_max=10, 
                 offset_scale_max=0.2, device='cuda'):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels  
            kernel_size: Convolution kernel size (default 3)
            l_max: Maximum number of progressive layers (paper recommends 10)
            offset_scale_max: Maximum offset scale (0.2 for small images, 0.5 for large)
            device: Device to run on
        """
        super().__init__()
        self.l_max = l_max
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.offset_scale_max = offset_scale_max
        self.device = device
        
        # Create block (will be used with same structure, but weights re-sampled each forward)
        self.block = RandConvBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            offset_scale_max=offset_scale_max,
            device=device,
        )

    def forward(self, x, mask=None):
        """
        Progressive forward: stack 1 to L_max layers with same structure.
        Each layer re-samples all parameters (weights, offsets, gamma, beta).
        
        Args:
            x: (B, C, H, W) input image tensor
            mask: (B, 1, H, W) optional mask tensor
        
        Returns:
            If mask is None: augmented image only
            If mask is provided: (augmented_image, transformed_mask)
        """
        # Sample number of layers uniformly from [1, L_max]
        n_layers = np.random.randint(1, self.l_max + 1)
        
        # Progressive stacking: same structure, but parameters re-sampled each layer
        current_mask = mask
        for _ in range(n_layers):
            if current_mask is not None:
                x, current_mask = self.block(x, current_mask)
            else:
                x = self.block(x, None)
        
        if current_mask is not None:
            return x, current_mask
        return x


# ======================== Loss & Metrics ======================== #
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))

    def forward(self, y_pred, y_true):
        bce = F.binary_cross_entropy_with_logits(
            y_pred, y_true, reduction='none', pos_weight=self.pos_weight
        )
        pt = torch.exp(-bce)
        focal_loss = (self.focal_weight * (1 - pt) ** self.gamma * bce).mean()

        y_pred_sig = torch.sigmoid(y_pred)
        inter = (y_pred_sig * y_true).sum(dim=(1,2,3))
        union = y_pred_sig.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3))
        dice_loss = 1 - (2. * inter + 1e-5) / (union + 1e-5)
        
        return self.alpha * focal_loss + (1 - self.alpha) * dice_loss.mean()

def dice_coefficient_2d(pred, true, smooth=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred * true).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + true.sum(dim=(1,2,3))
    return ((2. * inter + smooth) / (union + smooth)).mean().item()

def dice_coefficient_3d(pred, true, smooth=1e-6):
    # Numpy calculation for validation aggregation
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    inter = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2. * inter + smooth) / (union + smooth)

def compute_3d_dice(model, val_loader, device, dataset_name="Val"):
    model.eval()
    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})
    
    with torch.no_grad():
        # tqdm for validation progress
        for x, y, paths in tqdm(val_loader, desc=f"{dataset_name} Eval", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.cpu().numpy()  # Move GT to CPU immediately to save GPU mem
            outputs = torch.sigmoid(model(x)).cpu().numpy()

            for j in range(x.size(0)):
                fname = os.path.basename(paths[j])
                try:
                    pid = fname.split('_')[1]
                    s_idx = int(fname.split('_')[-1].replace('.npy', ''))
                    patient_volumes[pid]["slices"][s_idx] = outputs[j, 0]
                    patient_volumes[pid]["gt_slices"][s_idx] = y[j, 0]
                except:
                    pass

    scores = []
    for pid, data in patient_volumes.items():
        slices = sorted(data["slices"].keys())
        if not slices:
            continue
        pv = np.stack([data["slices"][s] for s in slices])
        gv = np.stack([data["gt_slices"][s] for s in slices])
        scores.append(dice_coefficient_3d(pv, gv))

    avg = np.mean(scores) if scores else 0.0
    print(f"--- {dataset_name} 3D Dice: {avg:.4f} ---")
    return avg

# ======================== Training Loop ======================== #
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        patience=3,
        factor=0.5,
    )
    loss_fn = CombinedLoss(
        alpha=CONFIG["focal_alpha"],
        gamma=CONFIG["focal_gamma"],
        focal_weight=CONFIG["focal_weight"],
        pos_weight=CONFIG["pos_weight"],
    ).to(device)
    scaler = GradScaler()

    # Pro-RandConv augmentation (per paper methodology)
    aug_model = ProgRandConvBlock(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        l_max=CONFIG["pro_randconv_l_max"],
        offset_scale_max=CONFIG["pro_randconv_offset_scale"],
        device=device
    ).to(device)
    
    best_val_dice = 0.0
    checkpoint_dir = CONFIG["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_dice = 0.0, 0.0
        
        # Pbar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for inputs, masks, _ in pbar:
            inputs = inputs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # Pro-RandConv Augmentation (with mask alignment)
            # Apply same geometric transformation to both image and mask
            with torch.no_grad():
                inputs, masks = aug_model(inputs, masks)

            optimizer.zero_grad(set_to_none=True) # set_to_none is slightly faster
            
            with autocast(device_type="cuda"):
                outputs = model(inputs)
                loss = loss_fn(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_val = loss.item()
            dice_val = dice_coefficient_2d(outputs.detach(), masks)
            train_loss += loss_val
            train_dice += dice_val
            
            pbar.set_postfix(loss=loss_val, dice=dice_val)

        train_loss /= len(train_loader)
        train_dice /= len(train_loader)

        # Validation
        val_ct = compute_3d_dice(model, val_ct_loader, device, "CT")
        val_mri = compute_3d_dice(model, val_mri_loader, device, "MRI")
        avg_val = (val_ct + val_mri) / 2
        
        scheduler.step(1 - avg_val)
        # Print summary for this epoch
        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f} | "
            f"Val CT Dice: {val_ct:.4f} | Val MRI Dice: {val_mri:.4f} | "
            f"Val Avg Dice: {avg_val:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        # Log to W&B
        wandb.log({
            "Train Loss": train_loss,
            "Train Dice": train_dice,
            "Val CT": val_ct,
            "Val MRI": val_mri,
            "Val Avg": avg_val,
            "LR": optimizer.param_groups[0]['lr'],
        })

        if avg_val > best_val_dice:
            best_val_dice = avg_val
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"🏆 Best Model: {best_val_dice:.4f}")

    torch.save(model.state_dict(), os.path.join(checkpoint_dir, "final_model.pth"))
    wandb.finish()

# ✅ Execution
if __name__ == '__main__':
    device = torch.device(CONFIG["device"])
    model = UNet().to(device)
    train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=CONFIG["epochs"])