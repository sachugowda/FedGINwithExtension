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

    # GIN Adaptive Selector (NEW!)
    "gin_candidates": 3,          # Number of candidates per image
    "gin_min_score": 0.4,         # Minimum quality score (below = use original)
    "gin_interm_channel": 32,
    "gin_n_layer": 4,
    "gin_scale_pool": [1, 3, 5],

    # Loss
    "focal_alpha": 0.5,
    "focal_gamma": 2.0,
    "focal_weight": 0.25,
    "pos_weight": 3.0,

    # Paths
    "train_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/train",
    "val_ct_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/val_ct",
    "val_mri_folder": "/mnt/scratch1/sachindu/Data/All/pancreas/val_mri",
    "checkpoint_dir": "checkpoints_gin_adaptive/pancreas/ALL/",

    # Device
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ✅ Speed up Matrix Multiplications on newer GPUs (Ampere+)
torch.set_float32_matmul_precision('high')

wandb.init(
    project="pancreas",
    name="ALL-GIN-Adaptive-Selector",
    config=CONFIG,
)

# ======================== Reproducibility ======================== #
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.benchmark = True 
torch.backends.cudnn.deterministic = False

# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        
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
            
            torch.save({
                'file_paths': self.file_paths,
                'mri_slices': self.mri_slices, 'ct_slices': self.ct_slices,
                'mri_organ_slices': self.mri_organ_slices, 'mri_non_organ_slices': self.mri_non_organ_slices,
                'ct_organ_slices': self.ct_organ_slices, 'ct_non_organ_slices': self.ct_non_organ_slices
            }, cache_path)
            print("✅ Cache saved.")

        self._print_stats()

    def _print_stats(self):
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


# ============================================================
# ⭐ GIN COMPONENTS ⭐
# ============================================================

class GradlessGCReplayNonlinBlock(nn.Module):
    def __init__(self, out_channel=32, in_channel=1, scale_pool=[1, 3], 
                 device='cpu', use_act=True, **kwargs):
        super().__init__()
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.scale_pool = scale_pool
        self.device = device
        self.use_act = use_act

    def forward(self, x_in):
        nb, nc, nx, ny = x_in.shape
        
        idx_k = torch.randint(high=len(self.scale_pool), size=(1,), device=self.device).item()
        k = self.scale_pool[idx_k]
        
        ker = torch.randn(self.out_channel, self.in_channel, k, k, 
                          device=self.device, dtype=x_in.dtype)
        shift = torch.randn(self.out_channel, 1, 1, 
                            device=self.device, dtype=x_in.dtype)

        x_conv = F.conv2d(x_in, ker, padding=k // 2) + shift
        
        if self.use_act:
            return F.leaky_relu(x_conv)
        return x_conv


class GINGroupConv(nn.Module):
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, 
                 scale_pool=[1, 3], n_layer=4, out_norm='frob', 
                 device='cpu', **kwargs):
        super().__init__()
        self.device = device
        self.out_norm = out_norm
        self.out_channel = out_channel
        
        self.layers = nn.ModuleList()
        self.layers.append(GradlessGCReplayNonlinBlock(
            interm_channel, in_channel, scale_pool, device=device, use_act=True))
        for _ in range(n_layer - 2):
            self.layers.append(GradlessGCReplayNonlinBlock(
                interm_channel, interm_channel, scale_pool, device=device, use_act=True))
        self.layers.append(GradlessGCReplayNonlinBlock(
            out_channel, interm_channel, scale_pool, device=device, use_act=False))
                                        
    def forward(self, x_in):
        x_in = x_in.to(self.device)
        nb, nc, nx, ny = x_in.shape
        
        x = x_in
        for blk in self.layers:
            x = blk(x)
        
        alphas = torch.rand(nb, 1, 1, 1, device=self.device, dtype=x.dtype)
        mixed = torch.lerp(x_in, x, alphas)

        if self.out_norm == 'frob':
            _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro').view(nb, 1, 1, 1)
            _self_frob = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1, -2), p='fro').view(nb, 1, 1, 1)
            mixed = mixed * (1.0 / (_self_frob + 1e-5)) * _in_frob

        return mixed


# ============================================================
# ⭐ NEW: AUGMENTATION QUALITY SCORER ⭐
# ============================================================

class AugmentationScorer(nn.Module):
    """
    Multi-criteria scorer for augmentation quality. 
    
    Scores:
    1. Structure: Low-frequency preservation (organ shape)
    2.  Edges: Gradient preservation (organ boundaries)
    3.  Intensity: Mean/std consistency
    4. Diversity: Optimal difference (not too much/little)
    
    BETTER THAN MI because it measures what matters for segmentation! 
    """
    
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device
        
        # Pre-compute Sobel kernels
        self.register_buffer('sobel_x', torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
            dtype=torch.float32
        ).view(1, 1, 3, 3))
        
        self.register_buffer('sobel_y', torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
            dtype=torch.float32
        ).view(1, 1, 3, 3))
    
    @torch.no_grad()
    def _structure_score(self, orig: torch.Tensor, aug: torch.Tensor) -> torch.Tensor:
        """Low-frequency similarity (structure preservation)."""
        B, C, H, W = orig.shape
        
        # FFT
        orig_fft = torch.fft.fft2(orig, dim=(-2, -1))
        aug_fft = torch.fft.fft2(aug, dim=(-2, -1))
        
        orig_fft_shift = torch.fft.fftshift(orig_fft, dim=(-2, -1))
        aug_fft_shift = torch.fft.fftshift(aug_fft, dim=(-2, -1))
        
        # Low-frequency mask (center 15%)
        cy, cx = H // 2, W // 2
        radius = int(min(H, W) * 0.15)
        
        y = torch.arange(H, device=self.device).float() - cy
        x = torch.arange(W, device=self.device).float() - cx
        Y, X = torch.meshgrid(y, x, indexing='ij')
        D = torch.sqrt(X**2 + Y**2)
        low_freq_mask = (D <= radius).float().unsqueeze(0).unsqueeze(0)
        
        # Compare low frequencies
        orig_low = torch.abs(orig_fft_shift) * low_freq_mask
        aug_low = torch.abs(aug_fft_shift) * low_freq_mask
        
        # Cosine similarity
        orig_flat = orig_low.view(B, -1)
        aug_flat = aug_low.view(B, -1)
        
        orig_norm = orig_flat / (orig_flat.norm(dim=1, keepdim=True) + 1e-8)
        aug_norm = aug_flat / (aug_flat.norm(dim=1, keepdim=True) + 1e-8)
        
        return (orig_norm * aug_norm).sum(dim=1)
    
    @torch.no_grad()
    def _edge_score(self, orig: torch.Tensor, aug: torch.Tensor) -> torch.Tensor:
        """Edge preservation score using Sobel gradients."""
        B = orig.shape[0]
        
        # Move Sobel kernels to correct device/dtype
        sobel_x = self.sobel_x.to(orig.device, orig.dtype)
        sobel_y = self.sobel_y.to(orig.device, orig.dtype)
        
        # Compute edges
        orig_gx = F.conv2d(orig, sobel_x, padding=1)
        orig_gy = F.conv2d(orig, sobel_y, padding=1)
        orig_edges = torch.sqrt(orig_gx**2 + orig_gy**2 + 1e-8)
        
        aug_gx = F.conv2d(aug, sobel_x, padding=1)
        aug_gy = F.conv2d(aug, sobel_y, padding=1)
        aug_edges = torch.sqrt(aug_gx**2 + aug_gy**2 + 1e-8)
        
        # Correlation
        orig_flat = orig_edges.view(B, -1)
        aug_flat = aug_edges.view(B, -1)
        
        orig_norm = (orig_flat - orig_flat.mean(dim=1, keepdim=True)) / (orig_flat.std(dim=1, keepdim=True) + 1e-8)
        aug_norm = (aug_flat - aug_flat.mean(dim=1, keepdim=True)) / (aug_flat.std(dim=1, keepdim=True) + 1e-8)
        
        correlation = (orig_norm * aug_norm).mean(dim=1)
        return (correlation + 1) / 2  # Map [-1,1] to [0,1]
    
    @torch.no_grad()
    def _intensity_score(self, orig: torch.Tensor, aug: torch.Tensor) -> torch.Tensor:
        """Intensity statistics consistency."""
        B = orig.shape[0]
        
        orig_mean = orig.view(B, -1).mean(dim=1)
        aug_mean = aug.view(B, -1).mean(dim=1)
        orig_std = orig.view(B, -1).std(dim=1)
        aug_std = aug.view(B, -1).std(dim=1)
        
        mean_diff = torch.abs(orig_mean - aug_mean) / (torch.abs(orig_mean) + 1e-5)
        std_diff = torch.abs(orig_std - aug_std) / (torch.abs(orig_std) + 1e-5)
        
        mean_score = 1.0 - torch.clamp(mean_diff, 0, 1)
        std_score = 1.0 - torch.clamp(std_diff, 0, 1)
        
        return (mean_score + std_score) / 2.0
    
    @torch.no_grad()
    def _diversity_score(self, orig: torch.Tensor, aug: torch.Tensor) -> torch.Tensor:
        """Optimal diversity score (not too similar, not too different)."""
        B = orig.shape[0]
        
        mse = ((orig - aug) ** 2).view(B, -1).mean(dim=1)
        orig_var = orig.view(B, -1).var(dim=1) + 1e-8
        
        normalized_diff = mse / orig_var
        
        # Optimal: ~25% difference
        optimal = 0.25
        distance = torch.abs(normalized_diff - optimal)
        
        return torch.exp(-2.0 * (distance / optimal) ** 2)
    
    @torch.no_grad()
    def forward(self, orig: torch.Tensor, aug: torch.Tensor) -> torch.Tensor:
        """
        Compute overall quality score. 
        
        Returns:
            scores: [B] (higher = better augmentation)
        """
        structure = self._structure_score(orig, aug)
        edges = self._edge_score(orig, aug)
        intensity = self._intensity_score(orig, aug)
        diversity = self._diversity_score(orig, aug)
        
        # Weighted combination (structure and edges most important!)
        score = (
            0.35 * structure +
            0.30 * edges +
            0.20 * intensity +
            0.15 * diversity
        )
        
        return score


# ============================================================
# ⭐ NEW: GIN ADAPTIVE SELECTOR ⭐
# ============================================================

class GIN_Adaptive_Selector(nn.Module):
    """
    GIN with Adaptive Selection (Replaces MI-based selector). 
    
    For each image:
    1. Generate K different GIN augmentations
    2. Score each with multi-criteria scorer
    3. Select the BEST one
    4. If all bad, use original image
    
    BETTER THAN MI because:
    - Measures structure preservation
    - Measures edge preservation (organ boundaries!)
    - Measures intensity consistency
    - Ensures optimal diversity
    """
    
    def __init__(self, gin_module: nn.Module, k: int = 3, 
                 min_score: float = 0.4, device: str = "cuda"):
        """
        Args:
            gin_module: GIN augmentation module
            k: Number of candidates per image
            min_score: Minimum score threshold (below = use original)
            device: Target device
        """
        super().__init__()
        self.gin = gin_module
        self.k = k
        self.min_score = min_score
        self.device = device
        self.scorer = AugmentationScorer(device=device).to(device)
    
    @torch.no_grad()
    def forward(self, x: torch.Tensor, return_stats: bool = False):
        """
        Apply adaptive GIN selection. 
        
        Args:
            x: Input images [B, C, H, W]
            return_stats: If True, return statistics about augmentation
        
        Returns:
            If return_stats=False: Best augmented images [B, C, H, W]
            If return_stats=True: (output, stats_dict) where stats_dict contains:
                - 'augmented': number of images that passed augmentation
                - 'original': number of images that used original
                - 'avg_score': average best score
        """
        B, C, H, W = x.shape
        x = x.to(self.device)
        
        # Repeat batch K times: [B*K, C, H, W]
        x_repeated = x.repeat_interleave(self.k, dim=0)
        
        # Generate K candidates (each GIN call has random kernels)
        candidates = self.gin(x_repeated)
        
        # Ensure same size
        if candidates.shape[-2:] != (H, W):
            candidates = F.interpolate(candidates, size=(H, W), 
                                        mode='bilinear', align_corners=False)
        
        # Score all candidates: [B*K]
        scores = self.scorer(x_repeated, candidates)
        
        # Reshape: [B, K]
        scores = scores.view(B, self.k)
        candidates = candidates.view(B, self.k, C, H, W)
        
        # Select best per image
        best_indices = scores.argmax(dim=1)  # [B]
        best_scores = scores.max(dim=1).values  # [B]
        
        # Gather best candidates
        batch_idx = torch.arange(B, device=self.device)
        best_candidates = candidates[batch_idx, best_indices]  # [B, C, H, W]
        
        # If best score < threshold, use original
        use_original = (best_scores < self.min_score)  # [B]
        use_original_mask = use_original.view(B, 1, 1, 1)
        output = torch.where(use_original_mask.expand_as(x), x, best_candidates)
        
        if return_stats:
            num_augmented = (use_original == False).sum().item()
            num_original = use_original.sum().item()
            avg_score = best_scores.mean().item()
            stats = {
                'augmented': num_augmented,
                'original': num_original,
                'avg_score': avg_score
            }
            return output, stats
        
        return output


# ============================================================
# ⭐ BUILD FUNCTION ⭐
# ============================================================

def build_gin_selector(device="cuda"):
    """
    Build GIN with Adaptive Selection. 
    Drop-in replacement for old MI-based selector.
    """
    gin = GINGroupConv(
        out_channel=1,
        in_channel=1,
        interm_channel=CONFIG["gin_interm_channel"],
        scale_pool=CONFIG["gin_scale_pool"],
        n_layer=CONFIG["gin_n_layer"],
        out_norm='frob',
        device=device,
    ).to(device)

    gin_selector = GIN_Adaptive_Selector(
        gin_module=gin,
        k=CONFIG["gin_candidates"],
        min_score=CONFIG["gin_min_score"],
        device=device
    ).to(device)
    
    print(f"✅ Built GIN Adaptive Selector with k={CONFIG['gin_candidates']} candidates")

    return gin_selector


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

    # ⭐ NEW: Build Adaptive GIN Selector
    gin_selector = build_gin_selector(device=device)

    best_val_dice = 0.0
    checkpoint_dir = CONFIG["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss, train_dice = 0.0, 0.0
        
        # Track augmentation statistics for first 5 batches
        batch_aug_stats = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for batch_idx, (inputs, masks, _) in enumerate(pbar):
            inputs = inputs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            # ⭐ NEW: Adaptive GIN Augmentation (replaces MI-based)
            with torch.no_grad():
                # Track stats for first 5 batches
                if batch_idx < 5:
                    inputs, aug_stats = gin_selector(inputs, return_stats=True)
                    batch_aug_stats.append(aug_stats)
                else:
                    inputs = gin_selector(inputs, return_stats=False)

            optimizer.zero_grad(set_to_none=True)
            
            # Use autocast only for CUDA devices
            device_type = "cuda" if device.type == "cuda" else "cpu"
            with autocast(device_type=device_type):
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
        
        # Display augmentation statistics for first 5 batches
        if batch_aug_stats:
            total_augmented = sum(stats['augmented'] for stats in batch_aug_stats)
            total_original = sum(stats['original'] for stats in batch_aug_stats)
            avg_score = np.mean([stats['avg_score'] for stats in batch_aug_stats])
            
            print(f"\n📊 GIN Augmentation Stats (First 5 Batches):")
            print(f"   Augmented Images: {total_augmented} ({100*total_augmented/(total_augmented+total_original):.1f}%)")
            print(f"   Original Images:  {total_original} ({100*total_original/(total_augmented+total_original):.1f}%)")
            print(f"   Avg Quality Score: {avg_score:.4f}")
            print(f"   Batch Details:")
            for i, stats in enumerate(batch_aug_stats):
                print(f"      Batch {i+1}: Aug={stats['augmented']}, Orig={stats['original']}, Score={stats['avg_score']:.4f}")
            print()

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
    train_model(model, train_loader, val_ct_loader, val_mri_loader, device, num_epochs=CONFIG["epochs"])