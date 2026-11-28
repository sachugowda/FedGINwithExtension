
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler 
from collections import defaultdict
from torch.utils.data import Sampler
import matplotlib.pyplot as plt
import torch.optim as optim

np.random.seed(123) 
torch.manual_seed(123)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import wandb  # ✅ W&B Change

# ✅ Initialize W&B
wandb.init(project="spleen_smalldata", name="1:2-nonGIN-3rd", config={
    "epochs": 100,
    "batch_size": 8,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4
})
# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    """Dataset loader for 2D CT & MRI slice segmentation with organ-specific masks."""
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
        self.mri_slices = []
        self.ct_slices = []
        self.mri_organ_slices = []
        self.mri_non_organ_slices = []
        self.ct_organ_slices = []
        self.ct_non_organ_slices = []

        # Loop over files to classify them based on their modality (MRI or CT)
        for idx, file_path in enumerate(self.file_paths):
            data = np.load(file_path, allow_pickle=True).item()
            mask = data['mask']
            modality = "MRI" if "MRI" in file_path else "CT"  # Detect modality based on file name

            if modality == "MRI":
                self.mri_slices.append(idx)
                if np.any(mask):
                    self.mri_organ_slices.append(idx)
                else:
                    self.mri_non_organ_slices.append(idx)
            elif modality == "CT":  # Ensure CT slices are identified correctly
                self.ct_slices.append(idx)
                if np.any(mask):
                    self.ct_organ_slices.append(idx)
                else:
                    self.ct_non_organ_slices.append(idx)

        # Debugging output to ensure proper counting
        print(f"Dataset loaded from: {folder_path}")
        print(f"Total slices: {len(self.file_paths)}")
        print(f"Total MRI slices: {len(self.mri_slices)}, Total CT slices: {len(self.ct_slices)}")
        print(f"MRI Organ: {len(self.mri_organ_slices)}, MRI Non-Organ: {len(self.mri_non_organ_slices)}")
        print(f"CT Organ: {len(self.ct_organ_slices)}, CT Non-Organ: {len(self.ct_non_organ_slices)}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        data = np.load(file_path, allow_pickle=True).item()

        img_slice = data['image'].astype(np.float32)
        mask_slice = data['mask'].astype(np.float32)

        img_tensor = torch.tensor(img_slice).unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.tensor(mask_slice).unsqueeze(0)  # (1, H, W)

        return img_tensor, mask_tensor, file_path

# ======================== Custom Sampler ======================== #

class CTMRIProportionalSampler(Sampler):
    """Ensures 2:1 CT:MRI ratio per batch, with organ slices reused when exhausted."""
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_batches = len(dataset) // batch_size
        self.mri_organ_slices = dataset.mri_organ_slices[:]
        self.mri_non_organ_slices = dataset.mri_non_organ_slices[:]
        self.ct_organ_slices = dataset.ct_organ_slices[:]
        self.ct_non_organ_slices = dataset.ct_non_organ_slices[:]

    def __iter__(self):
        np.random.shuffle(self.mri_organ_slices)
        np.random.shuffle(self.mri_non_organ_slices)
        np.random.shuffle(self.ct_organ_slices)
        np.random.shuffle(self.ct_non_organ_slices)

        mri_organ_idx, mri_non_organ_idx = 0, 0
        ct_organ_idx, ct_non_organ_idx = 0, 0

        for batch_idx in range(self.num_batches):
            batch = []

            # Select 1 MRI Organ (Recycle if exhausted)
            if len(self.mri_organ_slices) > 0:
                batch.append(self.mri_organ_slices[mri_organ_idx % len(self.mri_organ_slices)])
                mri_organ_idx += 1

            # Select 2 MRI Non-Organ (Check size before accessing)
            if len(self.mri_non_organ_slices) > 1 and mri_non_organ_idx + 1 < len(self.mri_non_organ_slices):
                batch.append(self.mri_non_organ_slices[mri_non_organ_idx])
                batch.append(self.mri_non_organ_slices[mri_non_organ_idx + 1])
                mri_non_organ_idx += 2
            elif len(self.mri_non_organ_slices) == 1 and mri_non_organ_idx < len(self.mri_non_organ_slices):
                batch.append(self.mri_non_organ_slices[mri_non_organ_idx])
                mri_non_organ_idx += 1

            # Select 2 CT Organ (Recycle if exhausted)
            if len(self.ct_organ_slices) > 1 and ct_organ_idx + 1 < len(self.ct_organ_slices):
                batch.append(self.ct_organ_slices[ct_organ_idx % len(self.ct_organ_slices)])
                batch.append(self.ct_organ_slices[(ct_organ_idx + 1) % len(self.ct_organ_slices)])
                ct_organ_idx += 2
            elif len(self.ct_organ_slices) == 1 and ct_organ_idx < len(self.ct_organ_slices):
                batch.append(self.ct_organ_slices[ct_organ_idx])
                ct_organ_idx += 1

            # Select 3 CT Non-Organ (Check size before accessing)
            if len(self.ct_non_organ_slices) > 2 and ct_non_organ_idx + 2 < len(self.ct_non_organ_slices):
                batch.append(self.ct_non_organ_slices[ct_non_organ_idx])
                batch.append(self.ct_non_organ_slices[ct_non_organ_idx + 1])
                batch.append(self.ct_non_organ_slices[ct_non_organ_idx + 2])
                ct_non_organ_idx += 3
            elif len(self.ct_non_organ_slices) == 2 and ct_non_organ_idx + 1 < len(self.ct_non_organ_slices):
                batch.append(self.ct_non_organ_slices[ct_non_organ_idx])
                batch.append(self.ct_non_organ_slices[ct_non_organ_idx + 1])
                ct_non_organ_idx += 2
            elif len(self.ct_non_organ_slices) == 1 and ct_non_organ_idx < len(self.ct_non_organ_slices):
                batch.append(self.ct_non_organ_slices[ct_non_organ_idx])
                ct_non_organ_idx += 1

            np.random.shuffle(batch)  # Shuffle within batch
            yield batch

    def __len__(self):
        return self.num_batches  # Ensure full dataset is used



# ======================== DataLoader Setup ======================== #
# Define dataset paths
train_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp3_MRI_CT_1to2/train"
val_ct_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp3_MRI_CT_1to2/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp3_MRI_CT_1to2/val_mri"

# Create dataset objects
train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

# Print dataset statistics
print(f"Training samples: {len(train_dataset)}")
print(f"Validation CT samples: {len(val_ct_dataset)}, Validation MRI samples: {len(val_mri_dataset)}")

# Create DataLoader objects
batch_size = 8  # Ensures 5 CT, 3 MRI per batch

train_sampler = CTMRIProportionalSampler(train_dataset, batch_size)

train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# Debug: Display batch info
for batch_idx, batch in enumerate(train_loader):
    img_batch, mask_batch, file_paths = batch  # ✅ Unpack correctly

    print(f"Batch {batch_idx + 1} - Image Batch Shape: {img_batch.shape}")
    print(f"Batch {batch_idx + 1} - Mask Batch Shape: {mask_batch.shape}")
    print(f"Batch {batch_idx + 1} - Example File Path: {file_paths[0]}")

    if batch_idx >= 2:  # Stop after a few batches to avoid excessive output
        break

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
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, min_lr=1e-5, verbose=True)
    loss_fn = CombinedLoss(alpha=0.5).to(device)
    scaler = torch.amp.GradScaler()

    best_val_dice = 0.0
    checkpoint_dir = "checkpoints_S/1:2_nonGIN"
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_losses, train_dices = [], []
    val_ct_losses, val_mri_losses = [], []
    val_ct_dices, val_mri_dices = [], []
    learning_rates = []  

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        for batch_idx, (inputs, masks, _) in enumerate(train_loader):
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            print(f"Batch {batch_idx} - Inputs on: {inputs.device}, Masks on: {masks.device}")
            break  # Check only first batch


        for inputs, masks, _ in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            #with torch.no_grad():
                #inputs_aug = apply_gin(inputs.to(device, non_blocking=True))

            optimizer.zero_grad()
            with autocast(device_type="cuda"):
                #inputs_aug = inputs_aug.to(device, dtype=next(model.parameters()).dtype) 
                outputs = model(inputs)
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
