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

# ⬇️ New: FM Aug (lite) import
from fmaug_lite import FMAugLite

# ✅ Initialize W&B
wandb.init(project="fmaug_gb_dynamic_small", name="1:1-Gin+Fmaug", config={
    "epochs": 100,
    "batch_size": 8,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "fm_mixup_type": "patch,grid,smooth",
    "fm_sync_across_batch": True,
})


# ======================== Reproducibility ======================== #
np.random.seed(123)
torch.manual_seed(123)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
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

        self.mandatory_per_batch = {'MRI_NonOrgan': 1, 'Organ': 1}  # Ensure these at least once per batch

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
train_folder = "/mnt/scratch1/sachindu/Small_Data/gb/exp2_MRI_CT_1to1/train"
val_ct_folder = "/mnt/scratch1/sachindu/Small_Data/gb/exp2_MRI_CT_1to1/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Small_Data/gb/exp2_MRI_CT_1to1/val_mri"


train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation CT samples: {len(val_ct_dataset)}, Validation MRI samples: {len(val_mri_dataset)}")

batch_size = 8
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# ======================== Batch-wise Breakdown Logging ======================== #
def identify_label(idx, dataset):
    if idx in dataset.ct_organ_slices: return 'CT_Organ'
    elif idx in dataset.ct_non_organ_slices: return 'CT_NonOrgan'
    elif idx in dataset.mri_organ_slices: return 'MRI_Organ'
    elif idx in dataset.mri_non_organ_slices: return 'MRI_NonOrgan'
    return 'Unknown'

for batch_idx, batch in enumerate(train_loader):
    img_batch, mask_batch, paths = batch
    indices = [train_dataset.file_paths.index(p) for p in paths]
    labels = [identify_label(i, train_dataset) for i in indices]
    label_counts = Counter(labels)
    print(f"\nBatch {batch_idx + 1} - Image Shape: {img_batch.shape}, Mask Shape: {mask_batch.shape}")
    print(f"File Path Example: {paths[0]}")
    print(f"Label Counts: {label_counts}")
    if batch_idx >= 5:
        break



    
# ======================== Model ======================== #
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
        """Double convolution layers"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3)  # Prevent overfitting
        )

    def contract_block(self, in_channels, out_channels):
        """Downsampling Path with Pooling"""
        return nn.Sequential(
            self.double_conv(in_channels, out_channels),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def up_block(self, in_channels, out_channels):
        """Upsampling Path with Skip Connection"""
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            self.double_conv(out_channels * 2, out_channels)  # Ensure correct channels after concatenation
        )

    def forward(self, x):
    # Encoder
        enc1 = self.enc1(x)  # (batch, 32, H, W)
        enc2 = self.enc2(enc1)  # (batch, 64, H/2, W/2)
        enc3 = self.enc3(enc2)  # (batch, 128, H/4, W/4)

        # Bottleneck
        bottleneck = self.bottleneck(enc3)  # (batch, 256, H/8, W/8)

        # Decoder with Corrected Skip Connections
        dec3 = self.upconv3[0](bottleneck)  # (batch, 128, H/4, W/4)
        dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode="bilinear", align_corners=False)  
        dec3 = torch.cat((dec3, enc3), dim=1)  
        dec3 = self.upconv3[1](dec3)  

        dec2 = self.upconv2[0](dec3)  # (batch, 64, H/2, W/2)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode="bilinear", align_corners=False)  
        dec2 = torch.cat((dec2, enc2), dim=1)  
        dec2 = self.upconv2[1](dec2)  

        dec1 = self.upconv1[0](dec2)  # (batch, 32, H, W)
        dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode="bilinear", align_corners=False)  
        dec1 = torch.cat((dec1, enc1), dim=1)  
        dec1 = self.upconv1[1](dec1)  

        # ✅ Output layer with size matching the input
        output = self.out_layer(dec1)
        output = F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)  #  Fix size mismatch

        return output

    @staticmethod
    def _init_weights(m):
        """Improved Weight Initialization"""
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

# ====================== GIN (https://github.com/cheng-01037/Causality-Medical-Image-Domain-Generalization/blob/main/models/imagefilter.py) ====================== #


class GradlessGCReplayNonlinBlock(nn.Module):
    def __init__(self, out_channel=32, in_channel=1, scale_pool=[1, 3], layer_id=0, use_act=True, requires_grad=False, device='cpu', **kwargs):
        """
        Conv-leaky ReLU layer with group convolutions.
        - `in_channel=1` since your dataset is grayscale (MRI/CT images)
        """
        super(GradlessGCReplayNonlinBlock, self).__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.scale_pool = scale_pool
        self.layer_id = layer_id
        self.use_act = use_act
        self.requires_grad = requires_grad
        self.device = device
        assert requires_grad is False  # Ensure no gradients

    def forward(self, x_in):
        """
        Args:
            x_in: [batch_size (nb), channels (nc=1), height (nx=256), width (ny=256)]
        """
        # Ensure input is on the correct device and dtype
        x_in = x_in.to(self.device, dtype=x_in.dtype)
        nb, nc, nx, ny = x_in.shape

        # Ensure grayscale images stay 1-channel
        if nc != self.in_channel:
            raise ValueError(f"Expected {self.in_channel} channels, but got {nc}")

        # Random kernel selection
        idx_k = torch.randint(high=len(self.scale_pool), size=(1,), dtype=torch.long, device=self.device)
        k = self.scale_pool[idx_k.item()]

        dtype = x_in.dtype  # Use input dtype
        ker = torch.randn([self.out_channel, self.in_channel, k, k], requires_grad=self.requires_grad, device=self.device, dtype=dtype)
        shift = torch.randn([self.out_channel, 1, 1], requires_grad=self.requires_grad, device=self.device, dtype=dtype) * 1.0

        # Apply convolution
        x_conv = F.conv2d(x_in, ker, stride=1, padding=k // 2, dilation=1, groups=1)
        x_conv = x_conv + shift

        if self.use_act:
            x_conv = F.leaky_relu(x_conv)

        x_conv = x_conv.view(nb, self.out_channel, nx, ny)
        return x_conv


class GINGroupConv(nn.Module):
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1, 3], n_layer=4, 
                 out_norm='frob', use_custom_block=True, device='cpu'):
        """
        GIN with configurable convolutional layers.
        - `in_channel=1` for grayscale MRI/CT images
        - `use_custom_block`: If True, uses `GradlessGCReplayNonlinBlock`; otherwise, `nn.Conv2d`.
        - `device`: Specifies the device to move the model to.
        """
        super(GINGroupConv, self).__init__()
        self.scale_pool = scale_pool  
        self.n_layer = n_layer
        self.out_norm = out_norm
        self.out_channel = out_channel
        self.device = device
        self.use_custom_block = use_custom_block

        # Choose block type
        self.block_type = GradlessGCReplayNonlinBlock if use_custom_block else self._conv_block
        
        self.layers = nn.ModuleList()
        self.layers.append(
            self.block_type(out_channel=interm_channel, in_channel=in_channel, scale_pool=scale_pool, layer_id=0, device=device).to(device)
        )
        for ii in range(n_layer - 2):
            self.layers.append(
                self.block_type(out_channel=interm_channel, in_channel=interm_channel, scale_pool=scale_pool, layer_id=ii + 1, device=device).to(device)
            )
        self.layers.append(
            self.block_type(out_channel=out_channel, in_channel=interm_channel, scale_pool=scale_pool, layer_id=n_layer - 1, use_act=False, device=device).to(device)
        )

    def _conv_block(self, out_channel, in_channel, scale_pool, layer_id, use_act=True):
        """ Standard Conv2D Block (Alternative to GradlessGCReplayNonlinBlock) """
        kernel_size = scale_pool[layer_id % len(scale_pool)]  # Choose from scale_pool
        padding = kernel_size // 2
        conv = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, padding=padding)
        if use_act:
            return nn.Sequential(conv, nn.BatchNorm2d(out_channel), nn.LeakyReLU(0.2))
        else:
            return conv  # No activation in the final layer

    def forward(self, x_in):
        x_in = x_in.to(self.device)  # Ensure input tensor is on correct device

        if isinstance(x_in, list):
            x_in = torch.cat(x_in, dim=0)

        nb, nc, nx, ny = x_in.shape
        alphas = torch.rand(nb, device=self.device).view(-1, 1, 1, 1)  # Shape: (nb, 1, 1, 1)

        x = self.layers[0](x_in)
        for blk in self.layers[1:]:
            x = blk(x)

        # Ensure `x` is also on the correct device before interpolation
        x = x.to(self.device)

        # Optimized alpha interpolation using torch.lerp()
        mixed = torch.lerp(x_in, x, alphas)

        # Frobenius norm-based normalization
        if self.out_norm == 'frob':
            _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
            _self_frob = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
            mixed = mixed * (1.0 / (_self_frob + 1e-5)) * _in_frob

        return mixed


# ====================== GIN Wrapper Function ====================== #
def apply_gin(image_tensor, out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1, 3], n_layer=4, 
              out_norm='frob', use_custom_block=True, device='cpu'):
    """ Apply the optimized GIN augmentation for grayscale images (1-channel). """
    gin = GINGroupConv(out_channel, in_channel, interm_channel, scale_pool, n_layer, 
                       out_norm, use_custom_block, device).to(device)
    return gin(image_tensor.to(device))



# ✅ Combined Focal + Dice Loss (For Training)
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

# ✅ 2D Dice Score (For Training)
def dice_coefficient_2d(pred, true, smooth=1e-6):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    intersection = (pred * true).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + true.sum(dim=(1,2,3))
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean().item()

# ✅ 3D Dice Score (For Validation)
def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2. * intersection + smooth) / (union + smooth)

# ✅ Compute 3D Dice for Validation (No Loss)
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

    print(f"\n--- {dataset_name} 3D Dice Scores ---")
    #for patient, dice in patient_dice_scores.items():
        #print(f"Patient {patient}: Dice Score = {dice:.4f}")
    print(f"\nAverage {dataset_name} 3D Dice Score: {avg_dice_score:.4f}")

    return avg_dice_score


# ✅ Training Loop
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, min_lr=1e-5)
    loss_fn = CombinedLoss(alpha=0.5).to(device)
    scaler = torch.amp.GradScaler()

    # ⬇️ Instantiate FM Aug once
    fm_aug = FMAugLite(
        mixup_type=wandb.config.get("fm_mixup_type", "patch,grid,smooth"),
        remain_original=False,
        remain_prob=0.0,
        device=str(device),
    )
    fm_sync = bool(wandb.config.get("fm_sync_across_batch", True))

    best_val_dice = 0.0
    checkpoint_dir = "checkpoints_ds_r2/gb/gin+fmaug/1to1"
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_losses, train_dices = [], []
    val_ct_losses, val_mri_losses = [], []
    val_ct_dices, val_mri_dices = [], []
    learning_rates = []  

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        # Optional: quick device sanity check once per epoch
        for batch_idx, (inputs, masks, _) in enumerate(train_loader):
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            print(f"Batch {batch_idx} - Inputs on: {inputs.device}, Masks on: {masks.device}")
            break  # Check only first batch

        for inputs, masks, _ in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # ⬇️ Augmentation stage: GIN -> FM Aug
            with torch.no_grad():
                x_gin = apply_gin(inputs, device=str(device))  # BCHW

            optimizer.zero_grad()
            with autocast(device_type="cuda" if device.type == "cuda" else "cpu"):
                x_in = x_gin.to(device, dtype=next(model.parameters()).dtype)
                outputs = model(x_in)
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

        learning_rates.append(optimizer.param_groups[0]['lr'])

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
            wandb.save(model_path)  # ✅ W&B Change
            print(f"✅ Best Model Saved (Avg Val Dice: {best_val_dice:.4f})")

        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Dice: {epoch_train_dice:.4f}")
        print(f"Val CT Dice: {val_ct_dice:.4f} | Val MRI Dice: {val_mri_dice:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")

    final_model_path = os.path.join(checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    wandb.save(final_model_path)  # ✅ W&B Change
    print("✅ Final Model Saved")

    # ✅ Log final graphs to W&B
    wandb.log({"Final Train Loss": epoch_train_loss, "Final Val Dice": avg_val_dice})

    # ✅ Close W&B run
    wandb.finish()

# ✅ Run Training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(input_channels=1, n_classes=1).to(device)
print("✅ Model is on:", next(model.parameters()).device)
train_model(model, train_loader, val_ct_loader, val_mri_loader, device)