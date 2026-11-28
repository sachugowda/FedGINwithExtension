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

# ========================= W&B Init ========================= #
wandb.init(project="pancreas_dynamic_small", name="1:1-GIN-DSBN-run-215", config={
    "epochs": 100,
    "batch_size": 8,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4
})

# ======================== Reproducibility ======================== #
np.random.seed(215)
torch.manual_seed(215)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ======================== Dataset Loader (Same as before) ======================== #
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

# ======================== Adaptive Balanced Sampler (Same as before) ======================== #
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
            for k, c in zip(keys, counts):
                batch.extend(self._draw(k, c))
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
train_folder = "/mnt/scratch1/sachindu/Small_Data/pancreas/exp2_MRI_CT_1to1/train"
val_ct_folder = "/mnt/scratch1/sachindu/Small_Data/pancreas/exp2_MRI_CT_1to1/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Small_Data/pancreas/exp2_MRI_CT_1to1/val_mri"

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

batch_size = 8
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

def identify_label(idx, dataset):
    if idx in dataset.ct_organ_slices: return 'CT_Organ'
    elif idx in dataset.ct_non_organ_slices: return 'CT_NonOrgan'
    elif idx in dataset.mri_organ_slices: return 'MRI_Organ'
    elif idx in dataset.mri_non_organ_slices: return 'MRI_NonOrgan'
    return 'Unknown'

# ======================== DSBN BLOCKS FOR UNET ======================== #
class DomainSpecificBatchNorm2d(nn.Module):
    def __init__(self, num_features, num_domains=2, **kwargs):
        super().__init__()
        self.num_domains = num_domains
        self.bns = nn.ModuleList([nn.BatchNorm2d(num_features, **kwargs) for _ in range(num_domains)])
    def forward(self, x, domain_label):
        if isinstance(domain_label, int):
            idx = domain_label
        elif isinstance(domain_label, torch.Tensor):
            idx = int(domain_label[0]) if domain_label.numel() == 1 else int(domain_label[0].item())
        else:
            raise ValueError("Unsupported domain_label type")
        return self.bns[idx](x)

class DoubleConvDSBN(nn.Module):
    def __init__(self, in_channels, out_channels, num_domains=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = DomainSpecificBatchNorm2d(out_channels, num_domains)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = DomainSpecificBatchNorm2d(out_channels, num_domains)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        self.drop = nn.Dropout(0.3)
    def forward(self, x, domain_label):
        x = self.conv1(x)
        x = self.bn1(x, domain_label)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.bn2(x, domain_label)
        x = self.act2(x)
        x = self.drop(x)
        return x

class UNet_DSBN(nn.Module):
    def __init__(self, input_channels=1, n_classes=1, num_domains=2):
        super().__init__()
        self.enc1_conv = DoubleConvDSBN(input_channels, 32, num_domains)
        self.enc1_pool = nn.MaxPool2d(2)
        self.enc2_conv = DoubleConvDSBN(32, 64, num_domains)
        self.enc2_pool = nn.MaxPool2d(2)
        self.enc3_conv = DoubleConvDSBN(64, 128, num_domains)
        self.enc3_pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConvDSBN(128, 256, num_domains)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConvDSBN(256, 128, num_domains)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConvDSBN(128, 64, num_domains)
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConvDSBN(64, 32, num_domains)
        self.out_layer = nn.Conv2d(32, n_classes, kernel_size=1)
        self.apply(self._init_weights)
    def forward(self, x, domain_label):
        enc1 = self.enc1_conv(x, domain_label)
        enc1p = self.enc1_pool(enc1)
        enc2 = self.enc2_conv(enc1p, domain_label)
        enc2p = self.enc2_pool(enc2)
        enc3 = self.enc3_conv(enc2p, domain_label)
        enc3p = self.enc3_pool(enc3)
        bottleneck = self.bottleneck(enc3p, domain_label)
        dec3 = self.upconv3(bottleneck)
        dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode="bilinear", align_corners=False)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.dec3(dec3, domain_label)
        dec2 = self.upconv2(dec3)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode="bilinear", align_corners=False)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.dec2(dec2, domain_label)
        dec1 = self.upconv1(dec2)
        dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode="bilinear", align_corners=False)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.dec1(dec1, domain_label)
        output = self.out_layer(dec1)
        output = F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)
        return output
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

# ====================== GIN (same as before) ====================== #
class GradlessGCReplayNonlinBlock(nn.Module):
    def __init__(self, out_channel=32, in_channel=1, scale_pool=[1, 3], layer_id=0, use_act=True, requires_grad=False, device='cpu', **kwargs):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.scale_pool = scale_pool
        self.layer_id = layer_id
        self.use_act = use_act
        self.requires_grad = requires_grad
        self.device = device
        assert requires_grad is False
    def forward(self, x_in):
        x_in = x_in.to(self.device, dtype=x_in.dtype)
        nb, nc, nx, ny = x_in.shape
        if nc != self.in_channel:
            raise ValueError(f"Expected {self.in_channel} channels, but got {nc}")
        idx_k = torch.randint(high=len(self.scale_pool), size=(1,), dtype=torch.long, device=self.device)
        k = self.scale_pool[idx_k.item()]
        dtype = x_in.dtype
        ker = torch.randn([self.out_channel, self.in_channel, k, k], requires_grad=self.requires_grad, device=self.device, dtype=dtype)
        shift = torch.randn([self.out_channel, 1, 1], requires_grad=self.requires_grad, device=self.device, dtype=dtype) * 1.0
        x_conv = F.conv2d(x_in, ker, stride=1, padding=k // 2, dilation=1, groups=1)
        x_conv = x_conv + shift
        if self.use_act:
            x_conv = F.leaky_relu(x_conv)
        x_conv = x_conv.view(nb, self.out_channel, nx, ny)
        return x_conv

class GINGroupConv(nn.Module):
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1, 3], n_layer=4, 
                 out_norm='frob', use_custom_block=True, device='cpu'):
        super().__init__()
        self.scale_pool = scale_pool  
        self.n_layer = n_layer
        self.out_norm = out_norm
        self.out_channel = out_channel
        self.device = device
        self.use_custom_block = use_custom_block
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
        kernel_size = scale_pool[layer_id % len(scale_pool)]
        padding = kernel_size // 2
        conv = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, padding=padding)
        if use_act:
            return nn.Sequential(conv, nn.BatchNorm2d(out_channel), nn.LeakyReLU(0.2))
        else:
            return conv
    def forward(self, x_in):
        x_in = x_in.to(self.device)
        if isinstance(x_in, list):
            x_in = torch.cat(x_in, dim=0)
        nb, nc, nx, ny = x_in.shape
        alphas = torch.rand(nb, device=self.device).view(-1, 1, 1, 1)
        x = self.layers[0](x_in)
        for blk in self.layers[1:]:
            x = blk(x)
        x = x.to(self.device)
        mixed = torch.lerp(x_in, x, alphas)
        if self.out_norm == 'frob':
            _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
            _self_frob = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
            mixed = mixed * (1.0 / (_self_frob + 1e-5)) * _in_frob
        return mixed

def apply_gin(image_tensor, out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1, 3], n_layer=4, 
              out_norm='frob', use_custom_block=True, device='cpu'):
    gin = GINGroupConv(out_channel, in_channel, interm_channel, scale_pool, n_layer, 
                       out_norm, use_custom_block, device).to(device)
    return gin(image_tensor.to(device))

# ====================== Combined Loss, Dice, Compute3dDice (same as before) ====================== #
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

def compute_3d_dice(model, val_loader, device, dataset_name="Validation", domain_label=0):
    model.eval()
    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})
    with torch.no_grad():
        for x, y, file_names in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            outputs = model(x, domain_label)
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
    print(f"\nAverage {dataset_name} 3D Dice Score: {avg_dice_score:.4f}")
    return avg_dice_score

# ====================== Training Loop (with DSBN and GIN) ====================== #
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, min_lr=1e-5, verbose=True)
    loss_fn = CombinedLoss(alpha=0.5).to(device)
    scaler = GradScaler()

    best_val_dice = 0.0
    checkpoint_dir = "checkpoints_dsbn/pancreas/215/1to1"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        for inputs, masks, paths in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()
            # --------- Domain Label: 0 for CT, 1 for MRI (per batch, majority rule) ---------
            batch_domain_labels = []
            for path in paths:
                fname = os.path.basename(path)
                if fname.startswith("CT"):
                    batch_domain_labels.append(0)
                elif fname.startswith("MRI"):
                    batch_domain_labels.append(1)
                else:
                    raise ValueError(f"Unknown modality in file: {fname}")
            # If all batch is same, use int; else, use tensor (same domain per batch recommended)
            domain_label = int(Counter(batch_domain_labels).most_common(1)[0][0])
            # --------- GIN Augmentation ---------
            with torch.no_grad():
                inputs_aug = apply_gin(inputs, device=device)
            optimizer.zero_grad()
            with autocast(device_type="cuda" if device.type=="cuda" else "cpu"):
                inputs_aug = inputs_aug.to(device, dtype=next(model.parameters()).dtype)
                outputs = model(inputs_aug, domain_label=domain_label)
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

        # --------- Validation ---------
        val_ct_dice = compute_3d_dice(model, val_ct_loader, device, dataset_name="Validation CT", domain_label=0)
        val_mri_dice = compute_3d_dice(model, val_mri_loader, device, dataset_name="Validation MRI", domain_label=1)
        avg_val_dice = (val_ct_dice + val_mri_dice) / 2
        avg_val_loss = (1 - val_ct_dice + 1 - val_mri_dice) / 2  

        scheduler.step(avg_val_loss)
        wandb.log({
            "Train Loss": epoch_train_loss,
            "Train Dice": epoch_train_dice,
            "Validation CT Dice": val_ct_dice,
            "Validation MRI Dice": val_mri_dice,
            "Learning Rate": optimizer.param_groups[0]['lr']
        }, step=epoch)

        # Save best model
        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            model_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), model_path)
            wandb.save(model_path)
            print(f"✅ Best Model Saved (Avg Val Dice: {best_val_dice:.4f})")

        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Dice: {epoch_train_dice:.4f}")
        print(f"Val CT Dice: {val_ct_dice:.4f} | Val MRI Dice: {val_mri_dice:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")

    final_model_path = os.path.join(checkpoint_dir, "final_model.pth")
    torch.save(model.state_dict(), final_model_path)
    wandb.save(final_model_path)
    print("✅ Final Model Saved")
    wandb.log({"Final Train Loss": epoch_train_loss, "Final Val Dice": avg_val_dice})
    wandb.finish()

# ====================== Run Training ====================== #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet_DSBN(input_channels=1, n_classes=1, num_domains=2).to(device)
print("✅ Model is on:", next(model.parameters()).device)
train_model(model, train_loader, val_ct_loader, val_mri_loader, device)