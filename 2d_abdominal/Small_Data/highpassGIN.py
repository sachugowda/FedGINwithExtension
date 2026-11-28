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




# ======================== Configuration ======================== #
CONFIG = {
    "epochs": 100,
    "batch_size": 32,
    "learning_rate": 5e-4,  
    "weight_decay": 1e-4,
    "num_workers": 4,
    "p_aug": 1.0,
    "gin_type": "curriculum",  # "vanilla" | "freq_mixed" | "curriculum" | "modality_aware"
}




# ======================== Reproducibility ======================== #
def set_seed(seed=123):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True 




set_seed()




# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
        self.mri_slices, self.ct_slices = [], []
        self.mri_organ_slices, self.mri_non_organ_slices = [], []
        self.ct_organ_slices, self.ct_non_organ_slices = [], []




        for idx, file_path in enumerate(self.file_paths):
            try:
                data = np.load(file_path, allow_pickle=True).item()
                mask = data['mask']
                filename = os.path.basename(file_path)
                has_organ = np.any(mask > 0)
                
                if filename.startswith("MRI"):
                    self.mri_slices.append(idx)
                    (self.mri_organ_slices if has_organ else self.mri_non_organ_slices).append(idx)
                elif filename.startswith("CT"):
                    self.ct_slices.append(idx)
                    (self.ct_organ_slices if has_organ else self.ct_non_organ_slices).append(idx)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")




        print(f"Dataset loaded from: {folder_path} | Total: {len(self.file_paths)}")




    def __len__(self):
        return len(self.file_paths)




    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        img_tensor = torch.tensor(data['image'].astype(np.float32)).unsqueeze(0)
        mask_tensor = torch.tensor(data['mask'].astype(np.float32)).unsqueeze(0)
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
        self.buckets = {k: v for k, v in self.buckets.items() if len(v) > 0}
        
        self.total_samples = sum(len(v) for v in self.buckets.values())
        self.length = self.total_samples // self.batch_size
        self._shuffle_all()




    def _shuffle_all(self):
        for k in self.buckets:
            random.shuffle(self.buckets[k])




    def _draw(self, category, n):
        if category not in self.buckets: return []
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
            random.shuffle(batch)
            yield batch




    def __len__(self):
        return self.length




def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths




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
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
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
        dec3 = self.upconv3[1](torch.cat((dec3, enc3), dim=1))
        dec2 = self.upconv2[0](dec3)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode="bilinear", align_corners=False)
        dec2 = self.upconv2[1](torch.cat((dec2, enc2), dim=1))
        dec1 = self.upconv1[0](dec2)
        dec1 = F.interpolate(dec1, size=enc1.shape[2:], mode="bilinear", align_corners=False)
        dec1 = self.upconv1[1](torch.cat((dec1, enc1), dim=1))
        output = self.out_layer(dec1)
        return F.interpolate(output, size=x.shape[2:], mode="bilinear", align_corners=False)




    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")




# ======================== GIN Components ======================== #
class GradlessGCReplayNonlinBlock(nn.Module):
    """Random convolution block for GIN augmentation."""
    def __init__(self, out_channel=32, in_channel=1, scale_pool=[1, 3], device='cpu', **kwargs):
        super().__init__()
        self.device = device
        self.out_channel = out_channel
        self.in_channel = in_channel
        self.scale_pool = scale_pool




    def forward(self, x_in):
        nb, nc, nx, ny = x_in.shape
        idx_k = torch.randint(high=len(self.scale_pool), size=(1,), device=self.device)
        k = self.scale_pool[idx_k.item()]
        ker = torch.randn([self.out_channel, self.in_channel, k, k], device=self.device, dtype=x_in.dtype)
        shift = torch.randn([self.out_channel, 1, 1], device=self.device, dtype=x_in.dtype)
        x_conv = F.conv2d(x_in, ker, padding=k // 2) + shift
        return F.leaky_relu(x_conv)




# ======================== VANILLA GIN (Fixed Frobenius Normalization) ======================== #
class GINGroupConv(nn.Module):
    """✅ BASELINE: Vanilla GIN with FIXED Frobenius normalization"""
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, device='cpu'):
        super().__init__()
        self.device = device
        self.out_channel = out_channel
        self.layers = nn.ModuleList([
            GradlessGCReplayNonlinBlock(interm_channel, in_channel, device=device),
            GradlessGCReplayNonlinBlock(interm_channel, interm_channel, device=device),
            GradlessGCReplayNonlinBlock(interm_channel, interm_channel, device=device),
            GradlessGCReplayNonlinBlock(out_channel, interm_channel, device=device)
        ])




    def forward(self, x_in):
        """Vanilla GIN forward pass with FIXED Frobenius normalization."""
        x_in = x_in.to(self.device)
        nb, nc, nx, ny = x_in.shape
        
        # Apply random convolution layers
        alphas = torch.rand(nb, device=self.device).view(-1, 1, 1, 1)
        x = x_in
        for blk in self.layers: 
            x = blk(x)
        
        # Linear interpolation
        mixed = torch.lerp(x_in, x, alphas)
        
        # ✅ FIXED FROBENIUS NORMALIZATION
        _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        _mixed_frob = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        output = mixed * (1.0 / (_mixed_frob + 1e-5)) * _in_frob
        
        return output




# ======================== FREQUENCY-MIXED GIN (Corrected Phase-Swap) ======================== #
class FrequencyMixedGIN(nn.Module):
    """
    ✅ NOVELTY: Frequency-Domain Mixing with Phase Preservation.
    - Magnitude (Style): Comes from GIN (Augmented)
    - Phase (Structure): Kept from Input (Original)
    """
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, device='cpu'):
        super().__init__()
        self.gin = GINGroupConv(out_channel, in_channel, interm_channel, device=device)
        self.device = device
        
    def forward(self, x_in):
        """Frequency-mixed GIN forward pass with FIXED Frobenius normalization."""
        x_in = x_in.to(self.device)
        nb, nc, nx, ny = x_in.shape
        
        # 1. Apply Vanilla GIN to generate a "Style Reference"
        # This creates an image with new texture but roughly same content
        x_gin = self.gin(x_in)
        
        # 2. FFT Decomposition of BOTH images
        # We need rfft2 for real-valued inputs (more efficient)
        fft_orig = torch.fft.rfft2(x_in)
        fft_aug = torch.fft.rfft2(x_gin)
        
        # 3. Extract Components
        # Content comes from Phase of ORIGINAL image
        phase_orig = torch.angle(fft_orig) 
        
        # Style comes from Magnitude of AUGMENTED image
        # (Optional: We can mix the magnitudes to control strength)
        mag_aug = torch.abs(fft_aug)
        
        # 4. Adaptive Mixing (Optional refinement)
        # Instead of pure replacement, we can blend magnitudes for stability
        # alpha = 1.0 means pure style swap. alpha = 0.0 means no change.
        alpha = torch.rand(nb, 1, 1, 1, device=self.device) * 0.5 + 0.5 # Mix between 0.5 and 1.0
        mag_orig = torch.abs(fft_orig)
        mag_mixed = (1 - alpha) * mag_orig + alpha * mag_aug

        # 5. Reconstruct the Spectrum
        # Combine Augmented Magnitude + Original Phase
        fft_reconstructed = mag_mixed * torch.exp(1j * phase_orig)
        
        # 6. Inverse FFT to get back to spatial domain
        x_mixed = torch.fft.irfft2(fft_reconstructed, s=(nx, ny))
        
        # 7. ✅ FIXED FROBENIUS NORMALIZATION
        # Ensure the energy matches the input to prevent exploding gradients
        _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        _mixed_frob = torch.norm(x_mixed.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        
        output = x_mixed * (1.0 / (_mixed_frob + 1e-5)) * _in_frob
        
        return output




# ======================== CURRICULUM GIN (Fixed Frobenius Normalization) ======================== #
class CurriculumGIN(nn.Module):
    """✅ PROGRESSIVE: Curriculum augmentation with FIXED Frobenius norm"""
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, device='cpu', total_epochs=100):
        super().__init__()
        self.vanilla_gin = GINGroupConv(out_channel, in_channel, interm_channel, device=device)
        self.device = device
        self.total_epochs = total_epochs
        self.current_epoch = 0
        
    def set_epoch(self, epoch):
        """Update curriculum strength based on current epoch"""
        self.current_epoch = epoch
        
    def get_augmentation_strength(self):
        """Curriculum schedule: warm-up then ramp"""
        if self.current_epoch < 10:
            return 0.3
        
        progress = (self.current_epoch - 10) / max(self.total_epochs - 10, 1)
        return 0.3 + 0.7 * min(progress, 1.0)
    
    def forward(self, x_in):
        x_in = x_in.to(self.device)
        nb, nc, nx, ny = x_in.shape
        
        aug_strength = self.get_augmentation_strength()
        alphas = torch.rand(nb, device=self.device).view(-1, 1, 1, 1) * aug_strength
        
        x = x_in
        for blk in self.vanilla_gin.layers:
            x = blk(x)
        
        mixed = torch.lerp(x_in, x, alphas)
        
        # ✅ FIXED FROBENIUS NORMALIZATION
        _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        _mixed_frob = torch.norm(mixed.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        output = mixed * (1.0 / (_mixed_frob + 1e-5)) * _in_frob
        
        return output




# ======================== MODALITY-AWARE GIN (Fixed Frobenius Normalization) ======================== #
class ModalityAwareGIN(nn.Module):
    """✅ ADAPTIVE: Modality-aware with FIXED Frobenius norm"""
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, device='cpu'):
        super().__init__()
        self.vanilla_gin = GINGroupConv(out_channel, in_channel, interm_channel, device=device)
        self.device = device
        
    def detect_modality(self, x):
        """Detect modality based on intensity variance"""
        x_flat = x.view(x.size(0), -1)
        hist_variance = torch.var(x_flat, dim=1)
        return hist_variance < hist_variance.median()
    
    def forward(self, x_in):
        x_in = x_in.to(self.device)
        nb, nc, nx, ny = x_in.shape
        
        x_gin = x_in
        for blk in self.vanilla_gin.layers:
            x_gin = blk(x_gin)
        
        alphas = torch.rand(nb, device=self.device).view(-1, 1, 1, 1)
        mixed = torch.lerp(x_in, x_gin, alphas)
        
        is_ct = self.detect_modality(x_in)
        output = mixed.clone()
        
        # CT: Enhance edges
        if is_ct.any():
            ct_idx = torch.where(is_ct)[0]
            x_ct = mixed[ct_idx]
            
            kernel = torch.tensor([[-1, -1, -1],
                                   [-1,  8, -1],
                                   [-1, -1, -1]], 
                                  dtype=x_ct.dtype, device=self.device) / 8.0
            kernel = kernel.unsqueeze(0).unsqueeze(0)
            
            edges = F.conv2d(x_ct, kernel, padding=1)
            output[ct_idx] = x_ct + 0.2 * edges
        
        # MRI: Preserve smooth transitions
        if (~is_ct).any():
            mri_idx = torch.where(~is_ct)[0]
            x_mri = mixed[mri_idx]
            
            kernel_mri = torch.tensor([[1, 2, 1],
                                       [2, 4, 2],
                                       [1, 2, 1]], 
                                      dtype=x_mri.dtype, device=self.device) / 16.0
            kernel_mri = kernel_mri.unsqueeze(0).unsqueeze(0)
            
            smooth = F.conv2d(x_mri, kernel_mri, padding=1)
            output[mri_idx] = 0.85 * x_mri + 0.15 * smooth
        
        # ✅ FIXED FROBENIUS NORMALIZATION
        _in_frob = torch.norm(x_in.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        _output_frob = torch.norm(output.view(nb, nc, -1), dim=(-1, -2), p='fro', keepdim=False).view(nb, 1, 1, 1).to(self.device)
        normalized = output * (1.0 / (_output_frob + 1e-5)) * _in_frob
        
        return normalized




# ======================== GIN Factory Function ======================== #
def get_gin_augmenter(gin_type="freq_mixed", device='cpu', total_epochs=100):
    """Factory function to select GIN variant."""
    if gin_type == "vanilla":
        print("✅ Using Vanilla GIN (Baseline)")
        return GINGroupConv(out_channel=1, in_channel=1, interm_channel=2, device=device)
    elif gin_type == "curriculum":
        print("✅ Using Curriculum GIN (Progressive)")
        return CurriculumGIN(out_channel=1, in_channel=1, interm_channel=2, 
                            device=device, total_epochs=total_epochs)
    elif gin_type == "modality_aware":
        print("✅ Using Modality-Aware GIN (CT vs MRI)")
        return ModalityAwareGIN(out_channel=1, in_channel=1, interm_channel=2, device=device)
    elif gin_type == "freq_mixed":
        print("✅ Using Frequency-Mixed GIN (Recommended) ⭐")
        return FrequencyMixedGIN(out_channel=1, in_channel=1, interm_channel=2, device=device)
    else:
        raise ValueError(f"Unknown GIN type: {gin_type}")




def apply_gin(image_tensor, gin_augmenter, epoch=None, device='cpu'):
    """Apply selected GIN augmentation."""
    if hasattr(gin_augmenter, 'set_epoch') and epoch is not None:
        gin_augmenter.set_epoch(epoch)
    
    with torch.no_grad():
        return gin_augmenter(image_tensor.to(device))




# ======================== Combined Focal + Dice Loss ======================== #
class CombinedLoss(nn.Module):
    """✅ PROVEN LOSS: Focal Loss + Dice Loss (NO SSC)"""
    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))


    def forward(self, y_pred, y_true):
        """Focal Loss + Dice Loss"""
        # Focal Loss
        bce_per_element = nn.functional.binary_cross_entropy_with_logits(
            y_pred, y_true, reduction='none', pos_weight=self.pos_weight.to(y_pred.device)
        )
        pt = torch.exp(-bce_per_element)
        focal_loss = (self.focal_weight * (1 - pt) ** self.gamma * bce_per_element).mean()

        # Dice Loss
        y_pred_sigmoid = torch.sigmoid(y_pred)
        intersection = (y_pred_sigmoid * y_true).sum(dim=(1,2,3))
        union = y_pred_sigmoid.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3))
        dice_loss = 1 - (2. * intersection + 1e-5) / (union + 1e-5)
        dice_loss = dice_loss.mean()

        return self.alpha * focal_loss + (1 - self.alpha) * dice_loss




def dice_coefficient_3d(pred, true):
    """Calculate 3D Dice coefficient for volume."""
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    if np.sum(true) == 0:
        return 1.0 if np.sum(pred) == 0 else 0.0
    inter = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2. * inter + 1e-6) / (union + 1e-6)




def compute_3d_dice_streaming(model, val_loader, device, dataset_name="Validation"):
    """Compute 3D Dice coefficient on validation set."""
    model.eval()
    patient_dice_scores = {}
    current_id = None
    curr_preds, curr_gts = [], []

    with torch.no_grad():
        for x, y, file_names in val_loader:
            x = x.to(device, non_blocking=True)
            outputs = torch.sigmoid(model(x)).cpu().numpy()
            y = y.numpy()

            for i in range(len(file_names)):
                fname = os.path.basename(file_names[i])
                pid = fname.split('_')[1] 
                
                if current_id is not None and pid != current_id:
                    vol_p = np.concatenate(curr_preds, axis=0)
                    vol_g = np.concatenate(curr_gts, axis=0)
                    patient_dice_scores[current_id] = dice_coefficient_3d(vol_p, vol_g)
                    curr_preds, curr_gts = [], []

                current_id = pid
                curr_preds.append(outputs[i])
                curr_gts.append(y[i])

        if current_id is not None and curr_preds:
            vol_p = np.concatenate(curr_preds, axis=0)
            vol_g = np.concatenate(curr_gts, axis=0)
            patient_dice_scores[current_id] = dice_coefficient_3d(vol_p, vol_g)

    if not patient_dice_scores: 
        return 0.0
    
    avg_dice = np.mean(list(patient_dice_scores.values()))
    print(f"[{dataset_name}] Avg 3D Dice: {avg_dice:.4f}")
    return avg_dice




# ======================== Training Loop ======================== #
def train_model():
    """Main training loop with GIN augmentation."""
    
    wandb.init(
        project="gb_alldata", 
        name=f"GB-{CONFIG['gin_type']}-Fixed",
        config=CONFIG
    )
    
    device = torch.device("cuda")
    print(f"✅ Training on {torch.cuda.get_device_name(0)}")
    print(f"✅ Using GIN Type: {CONFIG['gin_type'].upper()}")
    print(f"✅ Loss: Focal + Dice (NO SSC)")
    print(f"✅ Frobenius Normalization: FIXED ✓")

    # ======================== Data Loading ======================== #
    train_folder = "/mnt/scratch1/sachindu/Data/Small/gb/exp3_MRI_CT_1to2/train"
    val_ct_folder = "/mnt/scratch1/sachindu/Data/Small/gb/exp3_MRI_CT_1to2/val_ct"
    val_mri_folder = "/mnt/scratch1/sachindu/Data/Small/gb/exp3_MRI_CT_1to2/val_mri"

    train_ds = CTMaskDataset(train_folder)
    val_ct_ds = CTMaskDataset(val_ct_folder)
    val_mri_ds = CTMaskDataset(val_mri_folder)

    train_loader = DataLoader(
        train_ds, 
        batch_sampler=AdaptiveDrainSampler(train_ds, CONFIG['batch_size']), 
        collate_fn=custom_collate, 
        num_workers=CONFIG['num_workers'], 
        pin_memory=True
    )
    val_ct_loader = DataLoader(val_ct_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4, pin_memory=True)
    val_mri_loader = DataLoader(val_mri_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # ======================== Model & Optimizer Setup ======================== #
    model = UNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, verbose=True)
    
    # Initialize GIN augmenter
    gin_augmenter = get_gin_augmenter(
        gin_type=CONFIG['gin_type'],
        device=device,
        total_epochs=CONFIG['epochs']
    ).to(device)
    
    loss_fn = CombinedLoss().to(device)
    scaler = GradScaler()

    # ======================== Checkpoint Setup ======================== #
    best_val_dice = 0.0
    checkpoint_dir = f"checkpoints/AHN-s/gb_{CONFIG['gin_type']}_fixed"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    print(f"✅ Checkpoint directory: {checkpoint_dir}")

    # ======================== Training Loop ======================== #
    for epoch in range(CONFIG['epochs']):
        model.train()
        epoch_loss = 0.0
        epoch_aug_strength = 0.0
        
        for i, (imgs, masks, _) in enumerate(train_loader):
            imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            masks = (masks > 0).float()

            with autocast("cuda"):
                # Apply GIN augmentation
                if torch.rand(1).item() < CONFIG['p_aug']:
                    with torch.no_grad():
                        imgs = apply_gin(imgs, gin_augmenter, epoch=epoch, device=device)
                
                # Forward pass
                preds = model(imgs)
                loss = loss_fn(preds, masks)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            
            # Track augmentation strength
            if hasattr(gin_augmenter, 'get_augmentation_strength'):
                epoch_aug_strength = gin_augmenter.get_augmentation_strength()
            
            if i % 10 == 0:
                wandb.log({
                    "batch_loss": loss.item(),
                    "augmentation_strength": epoch_aug_strength if hasattr(gin_augmenter, 'get_augmentation_strength') else 1.0
                })

        epoch_loss /= len(train_loader)
        
        # ======================== Validation ======================== #
        val_ct_dice = compute_3d_dice_streaming(model, val_ct_loader, device, "Val CT")
        val_mri_dice = compute_3d_dice_streaming(model, val_mri_loader, device, "Val MRI")
        avg_dice = (val_ct_dice + val_mri_dice) / 2

        scheduler.step(1 - avg_dice)
        
        # ======================== Logging ======================== #
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": epoch_loss,
            "val_ct_dice": val_ct_dice,
            "val_mri_dice": val_mri_dice,
            "avg_val_dice": avg_dice,
            "lr": scheduler.get_last_lr()[0],
            "augmentation_strength": epoch_aug_strength if hasattr(gin_augmenter, 'get_augmentation_strength') else 1.0
        })

        print(f"Epoch {epoch+1}/{CONFIG['epochs']} | Loss: {epoch_loss:.4f} | "
              f"CT Dice: {val_ct_dice:.4f} | MRI Dice: {val_mri_dice:.4f} | "
              f"Avg Dice: {avg_dice:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        # ======================== Best Model Saving ======================== #
        if avg_dice > best_val_dice:
            best_val_dice = avg_dice
            path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), path)
            print(f"✅ Saved Best Model (Dice: {best_val_dice:.4f})")
            wandb.save(path)
            
    
    print(f"\n✅ Training Complete!")
    print(f"✅ Best Validation Dice: {best_val_dice:.4f}")
    print(f"✅ Final Model Directory: {checkpoint_dir}")
    print(f"✅ GIN Type: {CONFIG['gin_type'].upper()}")
    wandb.finish()


if __name__ == "__main__":
    train_model()