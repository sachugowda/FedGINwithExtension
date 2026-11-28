import os
import numpy as np
import random
from collections import Counter, defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler
import wandb

# ✅ Initialize W&B
wandb.init(project="kidneys_alldata",
           name="ALL-FreeSDG_GIN-sequential",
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

            # Ensure at least one non-organ MRI and one organ slice
            label_map = Counter()
            for idx in batch:
                if idx in self.dataset.mri_non_organ_slices:
                    label_map['MRI_NonOrgan'] += 1
                if idx in self.dataset.mri_organ_slices or idx in self.dataset.ct_organ_slices:
                    label_map['Organ'] += 1

            if label_map['MRI_NonOrgan'] < 1:
                batch.pop()
                batch += self._draw('MRI_NonOrgan', 1)
            if label_map['Organ'] < 1:
                batch.pop()
                # pick any organ slice
                if len(self.dataset.mri_organ_slices) > len(self.dataset.ct_organ_slices):
                    batch += self._draw('MRI_Organ', 1)
                else:
                    batch += self._draw('CT_Organ', 1)

            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.length

# ======================== Collate ======================== #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ======================== Paths and Loaders ======================== #
train_folder = "/mnt/scratch1/sachindu/Data/All/kidneys/train"
val_ct_folder = "/mnt/scratch1/sachindu/Data/All/kidneys/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Data/All/kidneys/val_mri"

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

batch_size = 8
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(train_dataset, batch_sampler=train_sampler,
                          collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

# ======================== GIN Components ======================== #
class GradlessGCReplayNonlinBlock(nn.Module):
    def __init__(self, out_channel=32, in_channel=1,
                 scale_pool=[1, 3], layer_id=0, use_act=True,
                 requires_grad=False, device='cpu'):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.scale_pool = scale_pool
        self.use_act = use_act
        self.requires_grad = requires_grad
        self.device = device

    def forward(self, x_in):
        x_in = x_in.to(self.device, dtype=x_in.dtype)
        nb, nc, nx, ny = x_in.shape
        if nc != self.in_channel:
            raise ValueError(f"Expected {self.in_channel} channels, got {nc}")
        idx_k = torch.randint(high=len(self.scale_pool), size=(1,),
                              dtype=torch.long, device=self.device)
        k = self.scale_pool[idx_k.item()]
        ker = torch.randn([self.out_channel, self.in_channel, k, k],
                          requires_grad=self.requires_grad, device=self.device,
                          dtype=x_in.dtype)
        shift = torch.randn([self.out_channel, 1, 1],
                            requires_grad=self.requires_grad, device=self.device,
                            dtype=x_in.dtype)
        x_conv = F.conv2d(x_in, ker, stride=1, padding=k // 2, dilation=1)
        x_conv = x_conv + shift
        if self.use_act:
            x_conv = F.leaky_relu(x_conv)
        return x_conv.view(nb, self.out_channel, nx, ny)

class GINGroupConv(nn.Module):
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2,
                 scale_pool=[1, 3], n_layer=4,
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
        self.layers.append(self.block_type(out_channel=interm_channel, in_channel=in_channel,
                                           scale_pool=scale_pool, layer_id=0,
                                           device=device))
        for ii in range(n_layer - 2):
            self.layers.append(self.block_type(out_channel=interm_channel, in_channel=interm_channel,
                                               scale_pool=scale_pool, layer_id=ii + 1,
                                               device=device))
        self.layers.append(self.block_type(out_channel=out_channel, in_channel=interm_channel,
                                           scale_pool=scale_pool, layer_id=n_layer - 1,
                                           use_act=False, device=device))

    def _conv_block(self, out_channel, in_channel, scale_pool, layer_id, use_act=True):
        kernel_size = scale_pool[layer_id % len(scale_pool)]
        padding = kernel_size // 2
        conv = nn.Conv2d(in_channel, out_channel,
                         kernel_size=kernel_size, padding=padding)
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
        mixed = torch.lerp(x_in, x, alphas)
        if self.out_norm == 'frob':
            _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2),
                                  p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
            _self_frob = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1, -2),
                                    p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
            mixed = mixed * (1.0 / (_self_frob + 1e-5)) * _in_frob
        return mixed

def apply_gin(image_tensor, out_channel=1, in_channel=1, interm_channel=2,
              scale_pool=[1, 3], n_layer=4, out_norm='frob',
              use_custom_block=True, device='cpu'):
    gin = GINGroupConv(out_channel, in_channel, interm_channel,
                       scale_pool, n_layer, out_norm, use_custom_block, device).to(device)
    return gin(image_tensor.to(device))

# ======================== FMAug Components ======================== #
def gaussian_kernel(size, sigma, channels):
    ax = torch.arange(-size // 2 + 1., size // 2 + 1.)
    kernel = torch.exp(-0.5 * (ax / sigma) ** 2)
    kernel = kernel / kernel.sum()
    kernel2d = kernel[:, None] @ kernel[None, :]
    kernel2d = kernel2d.expand(channels, 1, size, size)
    return kernel2d

def apply_fmaug(inputs, masks, patch_size=100, r1=9, s1=5, r2=27, s2=9):
    b, c, h, w = inputs.shape
    device = inputs.device
    k1 = gaussian_kernel(r1, s1, c).to(device)
    k2 = gaussian_kernel(r2, s2, c).to(device)
    low1 = F.conv2d(inputs, k1, padding=r1 // 2, groups=c)
    low2 = F.conv2d(inputs, k2, padding=r2 // 2, groups=c)
    high1 = inputs - low1
    high2 = inputs - low2
    aug = high1.clone()
    for i in range(b):
        px = random.randint(0, h - patch_size)
        py = random.randint(0, w - patch_size)
        aug[i, :, px:px + patch_size, py:py + patch_size] = \
            high2[i, :, px:px + patch_size, py:py + patch_size]
    return aug

# ======================== Combined Strategies ======================== #
def fm_then_gin(inputs, masks, device):
    """Strategy 1: apply FMAug first, then GIN."""
    fm = apply_fmaug(inputs, masks)
    return apply_gin(fm.to(device), device=device)

def stochastic_aug(inputs, masks, device, p_fm=0.33, p_gin=0.33):
    """Strategy 2: randomly apply FMAug, GIN, or no augmentation."""
    r = random.random()
    if r < p_fm:
        return apply_fmaug(inputs, masks)
    elif r < p_fm + p_gin:
        return apply_gin(inputs.to(device), device=device)
    else:
        return inputs

def hybrid_aug(inputs, masks, device, patch_size=100,
               r=27, s=9):
    """
    Strategy 3: use a Gaussian blur for one high view, GIN for the other.
    Mix a patch from GIN output into the Gaussian high-pass view.
    """
    b, c, h, w = inputs.shape
    # high1 via Gaussian
    k = gaussian_kernel(r, s, c).to(device)
    low = F.conv2d(inputs, k, padding=r // 2, groups=c)
    high1 = inputs - low
    # high2 via GIN
    high2 = apply_gin(inputs.to(device), device=device)
    aug = high1.clone()
    for i in range(b):
        px = random.randint(0, h - patch_size)
        py = random.randint(0, w - patch_size)
        aug[i, :, px:px + patch_size, py:py + patch_size] = \
            high2[i, :, px:px + patch_size, py:py + patch_size]
    return aug

# Choose augmentation strategy here: "sequential", "stochastic", or "hybrid"
AUG_STRATEGY = "sequential"  # options: sequential, stochastic, hybrid

def augment_batch(inputs, masks, device):
    if AUG_STRATEGY == "sequential":
        return fm_then_gin(inputs, masks, device)
    elif AUG_STRATEGY == "stochastic":
        return stochastic_aug(inputs, masks, device)
    elif AUG_STRATEGY == "hybrid":
        return hybrid_aug(inputs, masks, device)
    else:
        return inputs

# ======================== Model Definition ======================== #
class UNet(nn.Module):
    def __init__(self, input_channels=1, n_classes=1):
        super().__init__()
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

# ====================== Loss and Metrics ====================== #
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
    return ((2. * intersection + smooth) / (union + smooth)).mean().item()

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
    for pid, data in patient_volumes.items():
        sorted_slices = sorted(data["slices"].keys())
        pred_volume = np.stack([data["slices"][s] for s in sorted_slices], axis=0)
        gt_volume = np.stack([data["gt_slices"][s] for s in sorted_slices], axis=0)
        patient_dice_scores[pid] = dice_coefficient_3d(pred_volume, gt_volume)
    avg_dice_score = np.mean(list(patient_dice_scores.values()))
    print(f"\nAverage {dataset_name} 3D Dice Score: {avg_dice_score:.4f}")
    return avg_dice_score

# ====================== Training Loop ====================== #
def train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3,
                                                     factor=0.5, min_lr=1e-5)
    loss_fn = CombinedLoss(alpha=0.5).to(device)
    scaler = GradScaler()
    best_val_dice = 0.0
    checkpoint_dir = "checkpoints_ds_combined/kidneys/ALL/sequential"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss, epoch_train_dice = 0.0, 0.0

        for inputs, masks, _ in train_loader:
            inputs, masks = inputs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()
            # Choose augmentation according to strategy
            with torch.no_grad():
                inputs_aug = augment_batch(inputs, masks, device)
            optimizer.zero_grad()
            with autocast(device_type="cuda"):
                inputs_aug = inputs_aug.to(device, dtype=next(model.parameters()).dtype)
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

        wandb.log({
            "Train Loss": epoch_train_loss,
            "Train Dice": epoch_train_dice,
            "Validation CT Dice": val_ct_dice,
            "Validation MRI Dice": val_mri_dice,
            "Learning Rate": optimizer.param_groups[0]['lr']
        }, step=epoch)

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
    wandb.finish()

# ✅ Run Training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(input_channels=1, n_classes=1).to(device)
print("✅ Model is on:", next(model.parameters()).device)
train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=100)
