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
import wandb
from tqdm import tqdm

# ======================== CONFIG & SETUP ======================== #
CONFIG = {
    # Training
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 5e-4,
    "weight_decay": 1e-4,
    "num_workers": 4,

    # Loss
    "focal_alpha": 0.5,
    "focal_gamma": 2.0,
    "focal_weight": 0.25,
    "pos_weight": 3.0,

    # ProGIN Parameters
    "progin_interm_channel": 2,
    "progin_n_layer": 4,
    "progin_use_frequency": False,
    "progin_use_adaptive_mixing": True,
    "progin_use_multiscale": False,
    "progin_scale_pool": [1.0, 0.75],

    # Paths
    "train_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/train",
    "val_ct_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/val_ct",
    "val_mri_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/val_mri",
    "checkpoint_dir": "checkpoints_src/pancreas/ALL_ProGIN+1/",

    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ✅ Speed up Matrix Multiplications on newer GPUs (Ampere+)
torch.set_float32_matmul_precision('high')

wandb.init(
    project="pancreas",
    name="ALL-ProGIN-Full+1",
    config=CONFIG,
)

# ======================== Reproducibility ======================== #
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.benchmark = True 
torch.backends.cudnn.deterministic = False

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
        img_tensor = torch.from_numpy(data['image']).float().unsqueeze(0)
        mask_tensor = torch.from_numpy(data['mask']).float().unsqueeze(0)
        return img_tensor, mask_tensor, self.file_paths[idx]

# ======================== Adaptive Sampler ======================== #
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

# ======================== Data Loaders ======================== #
train_folder = CONFIG["train_folder"]
val_ct_folder = CONFIG["val_ct_folder"]
val_mri_folder = CONFIG["val_mri_folder"]

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

batch_size = CONFIG["batch_size"]
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)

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


# ======================== ProGIN AUGMENTATION ======================== #

class ProgressiveGCBlock(nn.Module):
    """Progressive Random Convolution Block with small 3x3 kernels"""
    def __init__(self, out_channel=32, in_channel=1, kernel_size=3, 
                 layer_id=0, use_act=True):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel_size = kernel_size
        self.layer_id = layer_id
        self.use_act = use_act
    
    def forward(self, x_in):
        nb, nc, nx, ny = x_in.shape
        k = self.kernel_size
        
        # Generate random kernel and bias on same device
        ker = torch.randn(
            [self.out_channel * nb, self.in_channel, k, k],
            device=x_in.device,
            dtype=x_in.dtype
        )
        shift = torch.randn(
            [self.out_channel * nb, 1, 1],
            device=x_in.device,
            dtype=x_in.dtype
        ) * 0.5
        
        # Group convolution
        x_in_grouped = x_in.view(1, nb * nc, nx, ny)
        x_conv = F.conv2d(x_in_grouped, ker, stride=1, padding=k//2, groups=nb)
        x_conv = x_conv + shift
        
        if self.use_act:
            x_conv = F.leaky_relu(x_conv, negative_slope=0.2)
        
        return x_conv.view(nb, self.out_channel, nx, ny)


class FrequencyAwareAugmentation(nn.Module):
    """Frequency domain augmentation for CT/MRI differences"""
    def __init__(self, augment_prob=0.5, amp_range=(0.8, 1.2), phase_range=0.2):
        super().__init__()
        self.augment_prob = augment_prob
        self.amp_range = amp_range
        self.phase_range = phase_range
    
    def forward(self, x):
        if torch.rand(1).item() > self.augment_prob:
            return x
        
        nb, nc, h, w = x.shape
        
        # FFT to frequency domain
        x_fft = torch.fft.rfft2(x, dim=(-2, -1), norm='ortho')
        
        # Random amplitude perturbation
        amp_factor = (self.amp_range[0] + 
                     (self.amp_range[1] - self.amp_range[0]) * 
                     torch.rand(nb, nc, 1, 1, device=x.device))
        
        # Random phase shift
        phase_shift = (torch.rand(nb, nc, 1, 1, device=x.device) - 0.5) * self.phase_range
        
        # Apply perturbations
        magnitude = torch.abs(x_fft) * amp_factor
        phase = torch.angle(x_fft) + phase_shift
        x_fft_aug = magnitude * torch.exp(1j * phase)
        
        # Inverse FFT
        x_freq_aug = torch.fft.irfft2(x_fft_aug, s=(h, w), dim=(-2, -1), norm='ortho')
        
        return x_freq_aug.real


class AdaptiveEdgeAwareMixing(nn.Module):
    """Adaptive mixing that preserves edges"""
    def __init__(self, edge_threshold=0.1, edge_weight=0.3):
        super().__init__()
        self.edge_threshold = edge_threshold
        self.edge_weight = edge_weight
        
        # Sobel kernels
        self.register_buffer('sobel_x', torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3))
        
        self.register_buffer('sobel_y', torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3))
    
    def compute_edge_map(self, x):
        nb, nc, h, w = x.shape
        x_gray = x.view(nb * nc, 1, h, w)
        
        grad_x = F.conv2d(x_gray, self.sobel_x, padding=1)
        grad_y = F.conv2d(x_gray, self.sobel_y, padding=1)
        
        edge_magnitude = torch.sqrt(grad_x**2 + grad_y**2)
        edge_magnitude = edge_magnitude.view(nb, nc, h, w)
        edge_magnitude = edge_magnitude / (edge_magnitude.max() + 1e-5)
        
        return edge_magnitude
    
    def forward(self, x_original, x_augmented):
        nb, nc, h, w = x_original.shape
        
        edge_map = self.compute_edge_map(x_original)
        
        # Base random alpha
        base_alpha = torch.rand(nb, 1, 1, 1, device=x_original.device)
        base_alpha = base_alpha.repeat(1, nc, 1, 1)
        
        # Increase alpha near edges
        edge_mask = (edge_map > self.edge_threshold).float()
        adaptive_alpha = torch.clamp(base_alpha + self.edge_weight * edge_mask, 0, 1)
        
        # Mix
        mixed = adaptive_alpha * x_original + (1.0 - adaptive_alpha) * x_augmented
        
        return mixed, adaptive_alpha


class MultiScaleProcessor(nn.Module):
    """Process at multiple resolutions"""
    def __init__(self, scales=[1.0, 0.75], blend_mode='average'):
        super().__init__()
        self.scales = scales
        self.blend_mode = blend_mode
    
    def forward(self, x, augment_fn):
        nb, nc, h, w = x.shape
        augmented_scales = []
        
        for scale in self.scales:
            if scale != 1.0:
                new_h, new_w = int(h * scale), int(w * scale)
                x_scaled = F.interpolate(x, size=(new_h, new_w), 
                                        mode='bilinear', align_corners=False)
            else:
                x_scaled = x
            
            x_aug_scaled = augment_fn(x_scaled)
            
            if scale != 1.0:
                x_aug_scaled = F.interpolate(x_aug_scaled, size=(h, w),
                                            mode='bilinear', align_corners=False)
            
            augmented_scales.append(x_aug_scaled)
        
        # Blend
        if self.blend_mode == 'average':
            blended = torch.stack(augmented_scales).mean(dim=0)
        else:
            blended = augmented_scales[0]
        
        return blended


class ProGIN(nn.Module):
    """
    Progressive Multi-Scale GIN (ProGIN)
    
    Improvements over baseline GIN:
    1. Progressive stacked 3x3 convolutions (preserves structure)
    2. Multi-scale processing (captures different organ sizes)
    3. Frequency-aware augmentation (handles CT/MRI differences)
    4. Adaptive edge-aware mixing (preserves boundaries)
    """
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2,
                 n_layer=4, scale_pool=[1.0, 0.75], out_norm='frob',
                 use_frequency=True, use_adaptive_mixing=True, 
                 use_multiscale=True):
        super().__init__()
        
        self.n_layer = n_layer
        self.out_norm = out_norm
        self.out_channel = out_channel
        self.use_frequency = use_frequency
        self.use_adaptive_mixing = use_adaptive_mixing
        self.use_multiscale = use_multiscale
        
        # Progressive convolution layers (all 3x3 kernels)
        self.layers = nn.ModuleList()
        
        self.layers.append(
            ProgressiveGCBlock(
                out_channel=interm_channel,
                in_channel=in_channel,
                kernel_size=3,
                layer_id=0
            )
        )
        
        for ii in range(n_layer - 2):
            self.layers.append(
                ProgressiveGCBlock(
                    out_channel=interm_channel,
                    in_channel=interm_channel,
                    kernel_size=3,
                    layer_id=ii + 1
                )
            )
        
        self.layers.append(
            ProgressiveGCBlock(
                out_channel=out_channel,
                in_channel=interm_channel,
                kernel_size=3,
                layer_id=n_layer - 1,
                use_act=False
            )
        )
        
        # Optional modules
        if self.use_frequency:
            self.freq_aug = FrequencyAwareAugmentation(augment_prob=0.5)
        
        if self.use_adaptive_mixing:
            self.adaptive_mixer = AdaptiveEdgeAwareMixing(
                edge_threshold=0.1,
                edge_weight=0.3
            )
        
        if self.use_multiscale:
            self.multiscale_processor = MultiScaleProcessor(
                scales=scale_pool,
                blend_mode='average'
            )
    
    def _apply_progressive_conv(self, x):
        """Apply progressive convolutional layers"""
        x = self.layers[0](x)
        for blk in self.layers[1:]:
            x = blk(x)
        return x
    
    def forward(self, x_in):
        if isinstance(x_in, list):
            x_in = torch.cat(x_in, dim=0)
        
        nb, nc, nx, ny = x_in.shape
        
        # Multi-scale processing
        if self.use_multiscale:
            x = self.multiscale_processor(x_in, self._apply_progressive_conv)
        else:
            x = self._apply_progressive_conv(x_in)
        
        # Frequency augmentation
        if self.use_frequency:
            x = self.freq_aug(x)
        
        # Adaptive or uniform mixing
        if self.use_adaptive_mixing:
            mixed, _ = self.adaptive_mixer(x_in, x)
        else:
            alphas = torch.rand(nb, 1, 1, 1, device=x_in.device)
            alphas = alphas.repeat(1, nc, 1, 1)
            mixed = alphas * x_in + (1.0 - alphas) * x
        
        # Frobenius norm normalization
        if self.out_norm == 'frob':
            in_flat = x_in.reshape(nb * nc, -1)
            mix_flat = mixed.reshape(nb * nc, -1)
            
            in_norm = torch.norm(in_flat, p='fro', dim=1).view(nb, nc, 1, 1)
            mix_norm = torch.norm(mix_flat, p='fro', dim=1).view(nb, nc, 1, 1)
            
            mixed = mixed * (in_norm / (mix_norm + 1e-8))
        
        return mixed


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
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    inter = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2. * inter + smooth) / (union + smooth)

def compute_3d_dice(model, val_loader, device, dataset_name="Val"):
    model.eval()
    patient_volumes = defaultdict(lambda: {"slices": {}, "gt_slices": {}})
    
    with torch.no_grad():
        for x, y, paths in tqdm(val_loader, desc=f"{dataset_name} Eval", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.cpu().numpy()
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

    # ✅ Initialize ProGIN augmentation
    progin = ProGIN(
        out_channel=1,
        in_channel=1,
        interm_channel=CONFIG["progin_interm_channel"],
        n_layer=CONFIG["progin_n_layer"],
        scale_pool=CONFIG["progin_scale_pool"],
        out_norm='frob',
        use_frequency=CONFIG["progin_use_frequency"],
        use_adaptive_mixing=CONFIG["progin_use_adaptive_mixing"],
        use_multiscale=CONFIG["progin_use_multiscale"]
    ).to(device)
    
    best_val_dice = 0.0
    checkpoint_dir = CONFIG["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_dice = 0.0, 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for inputs, masks, _ in pbar:
            inputs = inputs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # ✅ ProGIN Augmentation (replaces SRC)
            with torch.no_grad():
                inputs = progin(inputs)

            optimizer.zero_grad(set_to_none=True)
            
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
    print(f"✅ Model loaded on {device}")
    print(f"✅ ProGIN Config: frequency={CONFIG['progin_use_frequency']}, "
          f"adaptive_mixing={CONFIG['progin_use_adaptive_mixing']}, "
          f"multiscale={CONFIG['progin_use_multiscale']}")
    train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=CONFIG["epochs"])