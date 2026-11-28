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
import wandb

# Initialize W&B
wandb.init(project="spleen_alldata", name="ALL-FreeSDG-123",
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

# ======================== FreeSDG Implementation ======================== #

# class FreeSDG:
#     """
#     FreeSDG: Frequency-mixed Single-source Domain Generalization
#
#     Step 1: Frequency View Extraction using Gaussian filtering
#     Step 2: Frequency-mixed Domain Augmentation (FMAug) with binary mask blending
#     """
#
#     def __init__(self, device='cuda', num_views=3, patch_size_range=(32, 128)):
#         # Device for operations, number of frequency views, patch size range for mixing
#         self.device = torch.device(device)
#         self.num_views = num_views  # Number of frequency views to generate
#         self.patch_size_range = patch_size_range  # Range for random patch sizes
#
#     def _gaussian_filter(self, radius, sigma, channels, device):
#         """
#         Create Gaussian filter g(r_n, σ_n) with radius r_n and spatial constant σ_n
#
#         Args:
#             radius (int): Radius for the gaussian kernel (randomly chosen per view)
#             sigma (float): Standard deviation for the kernel (randomly chosen per view)
#             channels (int): Number of channels for depthwise convolution
#             device (torch.device): Device to create the kernel on
#
#         Returns:
#             torch.Tensor: Gaussian filter of shape [C, 1, H, W]
#         """
#         # Create 2D coordinate grid
#         x = torch.arange(-radius, radius + 1, device=device).float()
#         y = torch.arange(-radius, radius + 1, device=device).float()
#         X, Y = torch.meshgrid(x, y, indexing='ij')  # [H,W] meshgrid
#
#         # Compute Gaussian kernel for each position
#         gaussian = torch.exp(-(X**2 + Y**2) / (2 * sigma**2))  # [H,W]
#         gaussian = gaussian / gaussian.sum()  # Normalize filter to sum to 1
#
#         # Shape for depthwise conv: [C, 1, H, W]
#         gaussian = gaussian.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
#         gaussian = gaussian.expand(channels, 1, -1, -1)
#         return gaussian
#
#     def _extract_frequency_views(self, x):
#         """
#         Step 1: Extract diverse frequency views x̃_n using Gaussian filters F_n(·)
#         x̃_n = F_n(x) = x - x * g(r_n, σ_n)
#
#         Args:
#             x (torch.Tensor): Input image batch [B,C,H,W]
#
#         Returns:
#             List[torch.Tensor]: Frequency-filtered feature views
#         """
#         B, C, H, W = x.shape
#         device = x.device
#         frequency_views = []
#
#         for n in range(self.num_views):
#             # ---- Sample filter parameters randomly for diversity ----
#             radius = random.randint(3, 15)        # Filter size parameter
#             sigma = random.uniform(1.0, 5.0)      # Gaussian std deviation
#
#             # ---- Create Gaussian filter for view extraction ----
#             gaussian_kernel = self._gaussian_filter(radius, sigma, C, device)
#
#             # ---- Apply depthwise smoothing convolution to each channel ----
#             padding = radius
#             x_conv = F.conv2d(x, gaussian_kernel, padding=padding, groups=C)
#
#             # ---- Subtract low-frequency component to isolate a frequency band ----
#             x_tilde_n = x - x_conv
#             frequency_views.append(x_tilde_n)
#
#         return frequency_views
#
#     def _generate_binary_mask(self, H, W, patch_size):
#         """
#         Generate binary mask M ∈ {0,1}^{H×W} for local-frequency-mix.
#         Random patch region is set to 1, elsewhere 0.
#
#         Args:
#             H (int): Height of mask
#             W (int): Width of mask
#             patch_size (int): Square patch size
#
#         Returns:
#             torch.Tensor: [H,W] binary mask
#         """
#         device = self.device
#
#         # Select top-left corner for the patch region randomly
#         max_h = H - patch_size
#         max_w = W - patch_size
#         start_h = random.randint(0, max(0, max_h))
#         start_w = random.randint(0, max(0, max_w))
#
#         # Generate mask and fill patch with 1s
#         M = torch.zeros(H, W, device=device)
#         M[start_h:start_h + patch_size, start_w:start_w + patch_size] = 1.0
#         return M
#
#     def _frequency_mixed_augmentation(self, frequency_views):
#         """
#         Step 2: Frequency-mixed Domain Augmentation (FMAug)
#         Mixes two frequency views using a random binary patch mask.
#
#         Args:
#             frequency_views (List[torch.Tensor]): List of frequency-filtered variants
#
#         Returns:
#             torch.Tensor: Frequency-mixed augmented output [B,C,H,W]
#         """
#         if len(frequency_views) < 2:
#             # Return itself if there is not enough diversity
#             return frequency_views[0] if frequency_views else None
#
#         # ---- Pick two different views at random for mixing ----
#         i, j = random.sample(range(len(frequency_views)), 2)
#         x_tilde_i = frequency_views[i]
#         x_tilde_j = frequency_views[j]
#         B, C, H, W = x_tilde_i.shape
#
#         # ---- Randomize a patch size within constraints ----
#         patch_size = random.randint(self.patch_size_range[0], 
#                                    min(self.patch_size_range[1], H // 2, W // 2))
#
#         # ---- Binary mask for local patches to mix views ----
#         M = self._generate_binary_mask(H, W, patch_size)      # [H,W]
#         M = M.unsqueeze(0).unsqueeze(0)                      # [1,1,H,W] for broadcast
#
#         # ---- Mix: Masked region from one view, rest from another ----
#         x_bar_k = M * x_tilde_i + (1 - M) * x_tilde_j         # [B,C,H,W], broadcast M
#         return x_bar_k
#
#     def __call__(self, x):
#         """
#         Apply FreeSDG to input batch:
#         Extract multiple frequency views and blend using random patch-mixing.
#
#         Args:
#             x (torch.Tensor): [B, C, H, W] input batch
#
#         Returns:
#             torch.Tensor: [B, C, H, W] frequency-mixed batch
#         """
#         # Step 1: Extract frequency-filtered variants
#         frequency_views = self._extract_frequency_views(x)
#
#         # Step 2: Mix two frequency views using binary mask blending
#         x_aug = self._frequency_mixed_augmentation(frequency_views)
#         return x_aug

# Initialize FreeSDG

class FreeSDG:
    """
    FreeSDG augmentation only:
    - Step 1: frequency views via Gaussian smoothing removal
    - Step 2: local frequency mixing with binary masks
    """

    def __init__(self, device='cuda', num_views=3, patch_size_range=(32, 128), max_patches_per_img=3):
        self.device = torch.device(device)
        self.num_views = num_views
        self.patch_size_range = patch_size_range
        self.max_patches_per_img = max_patches_per_img

    def _gaussian_filter(self, radius, sigma, channels, device):
        k = int(2 * radius + 1)
        coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
        X, Y = torch.meshgrid(coords, coords, indexing='ij')
        kernel2d = torch.exp(-(X**2 + Y**2) / (2.0 * (sigma**2)))
        kernel2d = kernel2d / kernel2d.sum()
        kernel = kernel2d.view(1, 1, k, k).expand(channels, 1, k, k).contiguous()  # [C,1,k,k]
        return kernel

    def _extract_frequency_views(self, x):
        B, C, H, W = x.shape
        device = x.device
        views = []
        for _ in range(self.num_views):
            # Paper-like ranges: r∈[5,50], σ∈[2,22]
            radius = int(torch.randint(5, 51, (1,), device=device).item())
            sigma = float(torch.empty(1, device=device).uniform_(2.0, 22.0).item())
            kernel = self._gaussian_filter(radius, sigma, C, device)
            padding = radius
            x_blur = F.conv2d(x, kernel, padding=padding, groups=C)
            x_tilde = x - x_blur
            views.append(x_tilde)
        return views

    def _binary_masks_per_sample(self, B, H, W, patch_size, device):
        # 1..max_patches_per_img patches per image, per-sample mask
        M = torch.zeros(B, 1, H, W, device=device)
        num_patches = torch.randint(1, self.max_patches_per_img + 1, (B,), device=device)
        for b in range(B):
            for _ in range(int(num_patches[b].item())):
                ph_max = max(1, H - patch_size + 1)
                pw_max = max(1, W - patch_size + 1)
                ph = int(torch.randint(0, ph_max, (1,), device=device).item())
                pw = int(torch.randint(0, pw_max, (1,), device=device).item())
                M[b, 0, ph:ph + patch_size, pw:pw + patch_size] = 1.0
        return M

    def _frequency_mixed_augmentation(self, views):
        # Pick two different views and mix with per-sample binary masks
        if len(views) < 2:
            return views[0] if views else None
        device = views[0].device
        B, C, H, W = views[0].shape

        # choose two distinct indices
        idxs = torch.randperm(len(views), device=device)[:2]
        i, j = int(idxs[0].item()), int(idxs[1].item())
        xi, xj = views[i], views[j]

        # choose patch size safely
        ps_lo, ps_hi = self.patch_size_range
        ps_hi_safe = max(ps_lo, min(ps_hi, H // 2 if H >= 2 else 1, W // 2 if W >= 2 else 1))
        patch_size = int(torch.randint(ps_lo, ps_hi_safe + 1, (1,), device=device).item())

        M = self._binary_masks_per_sample(B, H, W, patch_size, device)  # [B,1,H,W]
        return M * xi + (1.0 - M) * xj  # [B,C,H,W] via broadcast

    def __call__(self, x):
        # x: [B,C,H,W] in [any range]; labels stay unchanged outside this augmenter
        views = self._extract_frequency_views(x)
        x_aug = self._frequency_mixed_augmentation(views)
        return x_aug


#freesdg = FreeSDG(device='cuda', num_views=3, patch_size_range=(32, 128))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
freesdg = FreeSDG(
    device=device,          # must match your training device
    num_views=3,            # how many frequency views to create per batch
    patch_size_range=(32,128),
    max_patches_per_img=3
)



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
    checkpoint_dir = "checkpoints_ds_freesdg/spleen/ALL/123"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        for inputs, masks, _ in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # Apply FreeSDG FMAug
            with torch.no_grad():
                inputs_aug = freesdg(inputs)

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

        # Log metrics to W&B
        wandb.log({
            "Train Loss": epoch_train_loss,
            "Train Dice": epoch_train_dice,
            "Validation CT Dice": val_ct_dice,
            "Validation MRI Dice": val_mri_dice,
            "Learning Rate": optimizer.param_groups[0]['lr']
        }, step=epoch)

        # Save best model to W&B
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

# Run Training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(input_channels=1, n_classes=1).to(device)
print("✅ Model is on:", next(model.parameters()).device)
train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100)