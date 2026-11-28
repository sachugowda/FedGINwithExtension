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
from typing import Tuple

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

    # Paths
    "train_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/train",
    "val_ct_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/val_ct",
    "val_mri_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/val_mri",
    "checkpoint_dir": "checkpoints_/pancreas/ALL/",

    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ✅ Speed up Matrix Multiplications on newer GPUs (Ampere+)
torch.set_float32_matmul_precision('high')

wandb.init(
    project="pancreas",
    name="All-GIN+RafeeSDG+OI-Stocastic",
    config=CONFIG,
)

# ======================== Reproducibility ======================== #
np.random.seed(42)
torch.manual_seed(42)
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

# ============================================
# HYBRID AUGMENTATION (Best of ProgRandConv + GIN)
# ============================================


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

def apply_gin(image_tensor, masks, out_channel=1, in_channel=1, interm_channel=2,
              scale_pool=[1, 3], n_layer=4, out_norm='frob',
              use_custom_block=True, device='cpu'):
    """Apply GIN augmentation - masks are returned unchanged."""
    gin = GINGroupConv(out_channel, in_channel, interm_channel,
                       scale_pool, n_layer, out_norm, use_custom_block, device).to(device)
    return gin(image_tensor.to(device)), masks

# ======================== FMAug Components ======================== #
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


_freeaug = RaffeSDGFreeAug(d0_max_ratio=0.04, n_max=3, num_filters=2, clamp=True)

def apply_rfaug(images: torch.Tensor, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """RaffeSDG FreeAug – masks are returned unchanged."""
    return _freeaug(images), masks



# ------------------------------------------------------------------
# 2.  Deterministic 40-40-20 stochastic augmentation
# ------------------------------------------------------------------
def stochastic_aug(inputs, masks, device, p_fm=0.30, p_gin=0.60):
    """Strategy 2: randomly apply FMAug, GIN, or no augmentation."""
    r = random.random()
    if r < p_fm:
        return apply_rfaug(inputs, masks)
    elif r < p_fm + p_gin:
        return apply_gin(inputs, masks, device=device)
    else:
        return inputs, masks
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

            # SRC+GIN Augmentation
            with torch.no_grad():
                inputs, masks = stochastic_aug(inputs, masks, device)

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