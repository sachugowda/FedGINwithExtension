import os
import numpy as np
import random
from collections import Counter, defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.cuda.amp import autocast, GradScaler # Fixed import for older/newer torch versions
import wandb

# ✅ Initialize W&B
wandb.init(project="gb_alldata", name="ALL-SSC-only-2D-Fixed-v1", config={
    "epochs": 100,
    "batch_size": 8,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "ssc_delta": 2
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
                self.mri_slices.append(idx)
                (self.mri_organ_slices if np.any(mask) else self.mri_non_organ_slices).append(idx)
            elif filename.startswith("CT"):
                self.ct_slices.append(idx)
                (self.ct_organ_slices if np.any(mask) else self.ct_non_organ_slices).append(idx)

        print(f"Dataset loaded from: {folder_path}\nTotal slices: {len(self.file_paths)}")
        print(f"Total CT: {len(self.ct_slices)} | Total MRI: {len(self.mri_slices)}")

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
            'MRI_Organ': dataset.mri_organ_slices[:], 'MRI_NonOrgan': dataset.mri_non_organ_slices[:],
            'CT_Organ': dataset.ct_organ_slices[:], 'CT_NonOrgan': dataset.ct_non_organ_slices[:]
        }
        self.original_pools = {k: v[:] for k, v in self.buckets.items()}
        self.total_samples = sum(len(v) for v in self.buckets.values())
        self.length = self.total_samples // self.batch_size
        self._shuffle_all()

    def _shuffle_all(self):
        for k in self.buckets: random.shuffle(self.buckets[k])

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
            for k, c in zip(keys, counts): batch.extend(self._draw(k, c))

            # Constraints
            label_map = Counter()
            for idx in batch:
                if idx in self.dataset.ct_organ_slices: label_map['CT_Organ'] += 1
                elif idx in self.dataset.ct_non_organ_slices: label_map['CT_NonOrgan'] += 1
                elif idx in self.dataset.mri_organ_slices: label_map['MRI_Organ'] += 1
                elif idx in self.dataset.mri_non_organ_slices: label_map['MRI_NonOrgan'] += 1
            
            if label_map['MRI_NonOrgan'] < 1:
                batch.pop(); batch += self._draw('MRI_NonOrgan', 1)
            if label_map['CT_Organ'] + label_map['MRI_Organ'] < 1:
                batch.pop()
                batch += self._draw('MRI_Organ', 1) if len(self.original_pools['MRI_Organ']) > len(self.original_pools['CT_Organ']) else self._draw('CT_Organ', 1)

            random.shuffle(batch)
            yield batch

    def __len__(self): return self.length

# ======================== Paths and Loaders ======================== #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

train_folder = "/mnt/scratch1/sachindu/Data/All/gb/train"
val_ct_folder = "/mnt/scratch1/sachindu/Data/All/gb/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Data/All/gb/val_mri"

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

batch_size = 8
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)


# ======================== Model (Standard UNet) ======================== #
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
        return nn.Sequential(self.double_conv(in_channels, out_channels), nn.MaxPool2d(kernel_size=2, stride=2))

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2), self.double_conv(out_channels * 2, out_channels))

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
            if m.bias is not None: nn.init.zeros_(m.bias)

# ====================== SSC 2D Module (UPDATED) ====================== #
def filter1D_2d(img, weight, dim, padding_mode="replicate"):
    B, C, H, W = img.shape; N = weight.shape[0]
    padding = [0, 0, 0, 0]
    if dim == 0: padding[2] = N // 2; padding[3] = N // 2; view_shape = (1, 1, N, 1)
    elif dim == 1: padding[0] = N // 2; padding[1] = N // 2; view_shape = (1, 1, 1, N)
    return F.conv2d(F.pad(img.view(B * C, 1, H, W), padding, mode=padding_mode), weight.view(view_shape)).view(B, C, H, W)

def smooth_2d(img, sigma):
    device = img.device; sigma = torch.tensor([sigma], device=device)
    N = torch.ceil(sigma * 3.0 / 2.0).long().item() * 2 + 1
    weight = torch.exp(-torch.pow(torch.linspace(-(N // 2), N // 2, N, device=device), 2) / (2 * torch.pow(sigma, 2)))
    weight /= weight.sum()
    return filter1D_2d(filter1D_2d(img, weight, 0), weight, 1)

class SSC2D(nn.Module):
    def __init__(self, delta=2, sigma=1, randn_weighting=0.05):
        super().__init__()
        self.delta = delta; self.sigma = sigma; self.randn_weighting = randn_weighting
        self.out_channels = 4
        mshift1 = torch.zeros((4, 1, 3, 3)); mshift2 = torch.zeros((4, 1, 3, 3))
        idx_top, idx_right, idx_bottom, idx_left = 1, 5, 7, 3
        mshift1[0].view(-1)[idx_top] = 1; mshift2[0].view(-1)[idx_right] = 1
        mshift1[1].view(-1)[idx_right] = 1; mshift2[1].view(-1)[idx_bottom] = 1
        mshift1[2].view(-1)[idx_bottom] = 1; mshift2[2].view(-1)[idx_left] = 1
        mshift1[3].view(-1)[idx_left] = 1; mshift2[3].view(-1)[idx_top] = 1
        self.register_buffer('mshift1', mshift1); self.register_buffer('mshift2', mshift2)
        self.rpad = nn.ReplicationPad2d(delta)

    def forward(self, img):
        # 1. Edge Selection (Delta dilation)
        edge_selection = F.conv2d(self.rpad(img), self.mshift1, dilation=self.delta) - F.conv2d(self.rpad(img), self.mshift2, dilation=self.delta)
        
        # 2. Add Noise (Prevent overfitting to flat regions)
        if self.randn_weighting > 0: 
            edge_selection += self.randn_weighting * torch.randn_like(edge_selection)
        
        # 3. Square and Smooth
        ssd = smooth_2d(edge_selection**2, self.sigma)
        
        # 4. Subtract Min (The "MIND" concept)
        mind = ssd - torch.min(ssd, 1, keepdim=True)[0]
        
        # 5. Robust Variance Calculation (Local Instance-based)
        # Fix: Use local mean per pixel instead of batch mean to avoid CT vs MRI contrast issues
        local_var = torch.mean(mind, 1, keepdim=True) 
        
        # Clamping with small epsilon
        mind_var = torch.clamp(local_var, min=1e-5) 
        
        # 6. Output
        return torch.exp(-(mind / mind_var))

# ====================== Integration Module ====================== #
class SSC_Only_Integrated(nn.Module):
    def __init__(self, ssc_module):
        super().__init__()
        self.ssc = ssc_module
    
    def forward(self, x):
        return self.ssc(x)

# ====================== Losses & Metrics ====================== #
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0):
        super().__init__()
        self.alpha = alpha; self.gamma = gamma; self.focal_weight = focal_weight
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))

    def forward(self, y_pred, y_true):
        bce = nn.functional.binary_cross_entropy_with_logits(y_pred, y_true, reduction='none', pos_weight=self.pos_weight.to(y_pred.device))
        pt = torch.exp(-bce)
        focal = (self.focal_weight * (1 - pt) ** self.gamma * bce).mean()
        pred = torch.sigmoid(y_pred)
        dice = 1 - (2. * (pred * y_true).sum(dim=(1,2,3)) + 1e-5) / (pred.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3)) + 1e-5)
        return self.alpha * focal + (1 - self.alpha) * dice.mean()

def dice_coefficient_2d(pred, true, smooth=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    return ((2. * (pred * true).sum(dim=(1,2,3)) + smooth) / (pred.sum(dim=(1,2,3)) + true.sum(dim=(1,2,3)) + smooth)).mean().item()

def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32); true = (true > 0.5).astype(np.float32)
    return (2. * np.sum(pred * true) + smooth) / (np.sum(pred) + np.sum(true) + smooth)

# ✅ Metrics Function Updated (Includes Norm & Pipeline)
def compute_3d_dice(model, val_loader, pipeline, device, dataset_name="Validation"):
    model.eval()
    pipeline.eval()
    
    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})
    with torch.no_grad():
        for x, y, file_names in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            
            # Apply SSC
            x_struct = pipeline(x) 
            outputs = model(x_struct)

            for j in range(x.size(0)):
                fname = os.path.basename(file_names[j])
                try:
                    pid = fname.split('_')[1]
                    s_num = int(fname.split('_')[-1].replace('.npy', ''))
                    patient_volumes[pid]["slices"][s_num] = torch.sigmoid(outputs[j]).cpu().squeeze(0).numpy()
                    patient_volumes[pid]["gt_slices"][s_num] = y[j].cpu().squeeze(0).numpy()
                except: pass

    scores = []
    for pid, data in patient_volumes.items():
        slices = sorted(data["slices"].keys())
        if not slices: continue
        vol_p = np.stack([data["slices"][s] for s in slices])
        vol_g = np.stack([data["gt_slices"][s] for s in slices])
        scores.append(dice_coefficient_3d(vol_p, vol_g))
    
    avg = np.mean(scores) if scores else 0.0
    print(f"--- {dataset_name} 3D Dice: {avg:.4f}")
    return avg

# ====================== Training Loop ====================== #
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    loss_fn = CombinedLoss(alpha=0.5).to(device)
    scaler = torch.amp.GradScaler()

    # ✅ Initialize Modules
    # Using delta=2 to ignore high-freq noise (grain) and focus on structure
    ssc_model = SSC2D(delta=2, sigma=1).to(device) 
    pipeline = SSC_Only_Integrated(ssc_model)

    checkpoint_dir = "checkpoints_gin+ssc_2d/ssc-v1/gb/ALL/123"
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_dice = 0.0

    for epoch in range(num_epochs):
        model.train(); pipeline.train() 
        epoch_loss, epoch_dice = 0.0, 0.0

        for inputs, masks, _ in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # ✅ Pipeline: SSC (Structure Extraction)
            with torch.no_grad():
                inputs_struct = pipeline(inputs)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(inputs_struct) # Input is 4 channels
                loss = loss_fn(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            with torch.no_grad(): epoch_dice += dice_coefficient_2d(outputs, masks)

        epoch_loss /= len(train_loader)
        epoch_dice /= len(train_loader)

        # ✅ Validation (uses normalized inputs inside the function)
        val_ct_dice = compute_3d_dice(model, val_ct_loader, pipeline, device, "Validation CT")
        val_mri_dice = compute_3d_dice(model, val_mri_loader, pipeline, device, "Validation MRI")
        
        avg_val_dice = (val_ct_dice + val_mri_dice) / 2
        scheduler.step(1 - avg_val_dice)

        wandb.log({"Train Loss": epoch_loss, "Train Dice": epoch_dice, "Val CT": val_ct_dice, "Val MRI": val_mri_dice, "LR": optimizer.param_groups[0]['lr']}, step=epoch)

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, "best_model.pth"))
            wandb.save(os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"✅ Best Model Saved: {best_val_dice:.4f}")

        print(f"Epoch {epoch+1} | Loss: {epoch_loss:.4f} | Dice: {epoch_dice:.4f} | Val CT: {val_ct_dice:.4f} | Val MRI: {val_mri_dice:.4f}")

    torch.save(model.state_dict(), os.path.join(checkpoint_dir, "final_model.pth"))
    wandb.finish()

# ✅ Run
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(input_channels=4, n_classes=1).to(device)
print("✅ Model is on:", next(model.parameters()).device)
train_model(model, train_loader, val_ct_loader, val_mri_loader, device)