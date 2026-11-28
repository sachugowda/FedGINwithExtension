#!/usr/bin/env python
# coding: utf-8

# In[1]:


import random
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class HFCFilter(nn.Module):
    """
    Base class for high-frequency component filters.
    Provides optional median padding and robust percentile normalization.
    """
    def __init__(self, do_median_padding: bool = True, normalization_percentile_threshold: float = 3.0, sub_mask: bool = False):
        super().__init__()
        self.do_median_padding = do_median_padding
        self.normalization_percentile_threshold = float(normalization_percentile_threshold)
        self.sub_mask = bool(sub_mask)

    @staticmethod
    def median_padding(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x, mask: [B,C,H,W]
        b, c, h, w = x.shape
        med = x.view(b, c, -1).median(dim=-1).values  # [B,C]
        med = (med + 0.2).unsqueeze(-1).unsqueeze(-1)  # [B,C,1,1]
        return mask * x + (1.0 - mask) * med

    def _percentile_norm(self, t: torch.Tensor) -> torch.Tensor:
        # Robust percentile normalization on GPU
        p = self.normalization_percentile_threshold / 100.0
        flat = t.flatten(2)  # [B,C,HW]
        lo = torch.quantile(flat, q=p, dim=-1, keepdim=True).unsqueeze(-1)  # [B,C,1,1]
        hi = torch.quantile(flat, q=1.0 - p, dim=-1, keepdim=True).unsqueeze(-1)
        t = (t - lo) / (hi - lo + 1e-6)
        return t.clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B,C,H,W]
        device = x.device
        if mask is None:
            mask = torch.ones_like(x, device=device)

        if self.do_median_padding:
            x = self.median_padding(x, mask)

        res = self.get_hfc(x, mask)
        res = self._percentile_norm(res)
        if self.sub_mask:
            res = res * mask
        return res

    def get_hfc(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError


def _butterworth_highpass_mask(h: int, w: int, d0_ratio: float, order: int, device: torch.device) -> torch.Tensor:
    """
    Centered Butterworth high-pass mask H(u,v), shape [1,1,H,W], to multiply with fftshifted spectrum.
    d0_ratio ~ 0.01..0.15, order in {1,2,3}.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-0.5, 0.5, steps=h, device=device),
        torch.linspace(-0.5, 0.5, steps=w, device=device),
        indexing="ij",
    )
    d = torch.sqrt(xx * xx + yy * yy) + 1e-8
    d0 = max(float(d0_ratio), 1e-4)
    low = 1.0 / (1.0 + (d / d0).pow(2 * int(order)))  # Butterworth low-pass
    high = 1.0 - low
    return high.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]


class FourierButterworthHFCFilter(HFCFilter):
    """
    Applies Butterworth high-pass filtering in the Fourier domain with fftshift alignment.
    """
    def __init__(
        self,
        butterworth_d0_ratio: float = 0.05,
        butterworth_n: int = 2,
        do_median_padding: bool = True,
        normalization_percentile_threshold: float = 3.0,
        sub_mask: bool = False,
    ):
        super().__init__(do_median_padding, normalization_percentile_threshold, sub_mask)
        self.d0_ratio = float(butterworth_d0_ratio)
        self.order = int(butterworth_n)

    def get_hfc(self, x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        # x: [B,C,H,W]
        b, c, h, w = x.shape
        device = x.device
        X = torch.fft.fft2(x.to(torch.float32), dim=(-2, -1))
        Xc = torch.fft.fftshift(X, dim=(-2, -1))
        H = _butterworth_highpass_mask(h, w, self.d0_ratio, self.order, device=device)
        Yc = Xc * H  # broadcast across B,C
        Y = torch.fft.ifftshift(Yc, dim=(-2, -1))
        y = torch.fft.ifft2(Y, dim=(-2, -1)).real
        return y.to(x.dtype)


# ---------------------- Mixup mask generators (optional) ---------------------- #
def _gaussian_kernel2d(ksize: int, sigma: float, device: torch.device):
    ax = torch.arange(ksize, device=device) - (ksize - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel


def _mask_patch(h: int, w: int, device: torch.device, num_patches: int = 4, min_frac=0.1, max_frac=0.3):
    m = torch.zeros((1, 1, h, w), device=device)
    for _ in range(num_patches):
        ph = int(random.uniform(min_frac, max_frac) * h)
        pw = int(random.uniform(min_frac, max_frac) * w)
        y0 = random.randint(0, max(0, h - ph))
        x0 = random.randint(0, max(0, w - pw))
        m[:, :, y0 : y0 + ph, x0 : x0 + pw] = 1.0
    return m


def _mask_grid(h: int, w: int, device: torch.device, cells: int = 8, fill_prob: float = 0.5):
    m = torch.zeros((1, 1, h, w), device=device)
    cell_h = max(1, h // cells)
    cell_w = max(1, w // cells)
    for i in range(cells):
        for j in range(cells):
            if random.random() < fill_prob:
                y0 = i * cell_h
                x0 = j * cell_w
                m[:, :, y0 : min(h, y0 + cell_h), x0 : min(w, x0 + cell_w)] = 1.0
    return m


def _mask_smooth(h: int, w: int, device: torch.device, ksize: int = 31, sigma: float = 7.0, thresh: float = 0.5):
    noise = torch.rand((1, 1, h, w), device=device)
    ksize = max(3, ksize | 1)  # odd
    kernel = _gaussian_kernel2d(ksize, sigma, device=device).view(1, 1, ksize, ksize)
    pad = ksize // 2
    smooth = F.conv2d(noise, kernel, padding=pad)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-6)
    mask = (smooth > thresh).float()
    return mask


def _generate_merge_mask(h: int, w: int, device: torch.device, mask_types: List[str]):
    mtype = random.choice(mask_types)
    if mtype == "patch":
        return _mask_patch(h, w, device)
    elif mtype == "grid":
        return _mask_grid(h, w, device)
    elif mtype == "smooth":
        return _mask_smooth(h, w, device)
    else:
        return torch.ones((1, 1, h, w), device=device)


class FMAug(nn.Module):
    """
    FM Aug for grayscale 2D segmentation.
    - Random Butterworth high-pass in Fourier domain.
    - Optional mixup between two differently filtered versions via a spatial mask.
    - Works on BCHW tensors with C=1.
    """
    def __init__(
        self,
        mixup_type: str = "None",       # "None" or comma-separated: "patch,grid,smooth"
        do_median_padding: bool = True,
        normalization_percentile_threshold: float = 3.0,
        sub_mask: bool = False,         # if True and mask is provided, output is masked by GT
        device: str = "cuda",
    ):
        super().__init__()
        self.device = torch.device(device)
        self.mask_types = [] if mixup_type == "None" else [t.strip() for t in mixup_type.split(",")]
        self.do_median_padding = do_median_padding
        self.normalization_percentile_threshold = normalization_percentile_threshold
        self.sub_mask = sub_mask

        # Discrete choices similar in spirit to original work
        self.d0_choices = [0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
        self.n_choices = [1, 2, 3]

    def _make_filter(self, d0: float, n: int) -> FourierButterworthHFCFilter:
        return FourierButterworthHFCFilter(
            butterworth_d0_ratio=d0,
            butterworth_n=n,
            do_median_padding=self.do_median_padding,
            normalization_percentile_threshold=self.normalization_percentile_threshold,
            sub_mask=self.sub_mask,
        ).to(self.device)

    @torch.no_grad()
    def forward(
        self,
        image: torch.Tensor,                # [B,1,H,W], float
        mask: Optional[torch.Tensor] = None,  # [B,1,H,W], binary; optional
        sync_across_batch: bool = True,
    ) -> torch.Tensor:
        assert image.dim() == 4 and image.shape[1] == 1, "FMAug expects BCHW with C=1."
        image = image.to(self.device)
        mask = mask.to(self.device) if mask is not None else None
        b, c, h, w = image.shape

        # Sample shared parameters if sync is on (one filter choice per batch)
        d0_1 = random.choice(self.d0_choices)
        n_1 = random.choice(self.n_choices)

        filt1 = self._make_filter(d0_1, n_1)
        y1 = filt1(image, mask)  # [B,1,H,W]

        if not self.mask_types:
            return y1

        # Mixup: sample second filter and merge mask
        d0_2 = random.choice(self.d0_choices)
        n_2 = random.choice(self.n_choices)
        filt2 = self._make_filter(d0_2, n_2)
        y2 = filt2(image, mask)

        merge_mask = _generate_merge_mask(h, w, self.device, self.mask_types)  # [1,1,H,W]
        # broadcast to batch
        merge_mask = merge_mask.expand(b, 1, h, w)
        out = merge_mask * y1 + (1.0 - merge_mask) * y2
        return out


# In[2]:


# Enhanced visualization function
def enhanced_visualization(patient_vols, out_dir, viz_patients=8):
    """
    Enhanced visualization showing:
    1. Original image
    2. FM Augmented input (if available) 
    3. Ground Truth
    4. Prediction
    5. Overlay comparison (Red=GT, Green=Pred)
    """
    if out_dir is None:
        return

    keys = list(patient_vols.keys())
    random.shuffle(keys)

    for key in keys[:min(viz_patients, len(keys))]:
        d = patient_vols[key]
        sids = sorted(d["s"].keys())
        if not sids: 
            continue

        mid = sids[len(sids)//2]
        img, gt, pr = d["x"][mid], d["g"][mid], d["s"][mid]
        show_aug = "x_aug" in d and mid in d["x_aug"]

        # Create figure with better layout
        n_cols = 5 if show_aug else 4
        fig, axes = plt.subplots(1, n_cols, figsize=(20, 4) if show_aug else (16, 4))
        if n_cols == 1:
            axes = [axes]

        # Original image
        axes[0].imshow(img, cmap="gray")
        axes[0].set_title(f"Original Image\n{key} | slice {mid}", fontsize=10)
        axes[0].axis("off")

        col_idx = 1

        # Augmented input (if available)
        if show_aug:
            axes[1].imshow(d["x_aug"][mid], cmap="gray")
            axes[1].set_title("FM Augmented\nInput", fontsize=10)
            axes[1].axis("off")
            col_idx = 2

        # Ground Truth
        axes[col_idx].imshow(gt, cmap="hot", vmin=0, vmax=1)
        axes[col_idx].set_title("Ground Truth", fontsize=10)
        axes[col_idx].axis("off")

        # Prediction
        axes[col_idx+1].imshow(pr, cmap="hot", vmin=0, vmax=1)
        axes[col_idx+1].set_title("Prediction", fontsize=10)
        axes[col_idx+1].axis("off")

        # Overlay comparison (GT vs Prediction)
        overlay = np.zeros((*gt.shape, 3))
        overlay[:, :, 0] = gt  # Red for GT
        overlay[:, :, 1] = pr  # Green for Prediction
        overlay[:, :, 2] = 0  # No blue
        axes[col_idx+2].imshow(overlay)
        axes[col_idx+2].set_title("Overlay\nRed=GT, Green=Pred", fontsize=10)
        axes[col_idx+2].axis("off")

        # Add dice score to title
        dice_score = dice_coefficient_3d(pr, gt)
        fig.suptitle(f"{key} | Dice: {dice_score:.3f}", fontsize=12, y=0.95)

        plt.tight_layout()
        outp = os.path.join(out_dir, f"{key}_slice{mid}.png")
        plt.savefig(outp, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved visualization: {outp}")

# Replace the existing visualization call in the evaluate function
def evaluate_with_enhanced_viz(model, folders, device, batch_size=4, num_workers=2, thr=0.5, viz_dir=None, viz_patients=8,
             fm_aug: FMAug = None, fm_use_mask=False, fm_sync=True, tag="orig"):
    """
    Enhanced evaluation with better visualization
    """
    model.eval(); model.to(device)
    patient_vols = defaultdict(lambda: {"s":{}, "g":{}, "x":{}, "x_aug":{}, "mod": None})

    if viz_dir is not None:
        out_dir = os.path.join(viz_dir, tag)
        os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = None

    for folder in folders:
        ds = MRI_CTMaskDataset(folder)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        for x, y, files in loader:
            y = y.to(device, non_blocking=True)
            if fm_aug is not None:
                x_aug = fm_aug(x, mask=y if fm_use_mask else None, sync_across_batch=fm_sync)
                logits = infer_batch(model, x_aug, device)
            else:
                x_aug = None
                logits = infer_batch(model, x, device)

            probs = torch.sigmoid(logits).cpu().numpy()
            ys    = y.cpu().numpy()
            xs    = x.cpu().numpy()
            xs_aug= x_aug.cpu().numpy() if x_aug is not None else None

            for j in range(x.shape[0]):
                mod, pid, sid = parse_filename(files[j])
                key = f"{mod}_{pid}"
                patient_vols[key]["s"][sid]   = (probs[j,0] > thr).astype(np.float32)
                patient_vols[key]["g"][sid]   = ys[j,0].astype(np.float32)
                patient_vols[key]["x"][sid]   = xs[j,0].astype(np.float32)
                if xs_aug is not None:
                    patient_vols[key]["x_aug"][sid] = xs_aug[j,0].astype(np.float32)
                patient_vols[key]["mod"]      = mod

    rows = []
    for key, d in patient_vols.items():
        sids = sorted(d["s"].keys())
        if not sids: continue
        pv = np.stack([d["s"][k] for k in sids], axis=0)
        gv = np.stack([d["g"][k] for k in sids], axis=0)
        dice = dice_coefficient_3d(pv, gv)
        rows.append({"patient_key": key, "modality": d["mod"], "n_slices": len(sids), "dice3d": float(dice)})

    if not rows:
        raise RuntimeError(f"[{tag}] No patients reconstructed. Check filenames and folder contents.")

    table = pd.DataFrame(rows).sort_values(by=["modality","patient_key"]).reset_index(drop=True)
    summary = {
        "avg_all": float(table["dice3d"].mean()),
        "avg_ct":  float(table.loc[table["modality"]=="CT","dice3d"].mean()) if (table["modality"]=="CT").any() else float("nan"),
        "avg_mri": float(table.loc[table["modality"]=="MRI","dice3d"].mean()) if (table["modality"]=="MRI").any() else float("nan"),
    }

    # Enhanced visualization
    enhanced_visualization(patient_vols, out_dir, viz_patients)

    return table, summary, patient_vols


# In[2]:


# Example usage with enhanced visualization
# Update your main() function to use the enhanced evaluation:

def main_with_enhanced_viz():
    device = torch.device(DEVICE)
    model = UNet(input_channels=1, n_classes=1).to(device).eval()
    state = torch.load(MODEL_CKPT, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)

    # Build FM Aug (for test-time augmentation)
    fm_aug = FMAug(
        mixup_type=FMAUG_MIXUP_TYPE,
        do_median_padding=True,
        normalization_percentile_threshold=3.0,
        sub_mask=False,  # avoid GT leakage at test
        device=str(device)
    ) if APPLY_FMAUG else None

    # Prepare test folders
    folders = []
    if os.path.isdir(TEST_CT_DIR):  folders.append(TEST_CT_DIR)
    if os.path.isdir(TEST_MRI_DIR): folders.append(TEST_MRI_DIR)
    if not folders:
        raise ValueError("No valid test folders. Check TEST_CT_DIR / TEST_MRI_DIR.")

    # Evaluate ORIGINAL with enhanced visualization
    table_orig, summary_orig, vols_orig = evaluate_with_enhanced_viz(
        model=model,
        folders=folders,
        device=device,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        thr=THRESHOLD_ORIG,
        viz_dir=VIZ_DIR,
        viz_patients=VIZ_PATIENTS,
        fm_aug=None,
        fm_use_mask=False,
        fm_sync=True,
        tag="orig"
    )

    print("\n=== ORIG: Per-patient 3D Dice ===")
    print(table_orig.to_string(index=False, justify="left", col_space=12, max_colwidth=30))
    print("\n=== ORIG: Averages ===")
    for k, v in summary_orig.items():
        print(f"{k}: {v:.4f}" if v == v else f"{k}: NaN")

    # Evaluate FM AUG with enhanced visualization (optional)
    if APPLY_FMAUG and fm_aug is not None:
        table_fm, summary_fm, vols_fm = evaluate_with_enhanced_viz(
            model=model,
            folders=folders,
            device=device,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            thr=THRESHOLD_FMAUG,
            viz_dir=VIZ_DIR,
            viz_patients=VIZ_PATIENTS,
            fm_aug=fm_aug,
            fm_use_mask=FMAUG_USE_MASK,
            fm_sync=FMAUG_SYNC_BATCH,
            tag="fmaug"
        )

        print("\n=== FM AUG: Per-patient 3D Dice ===")
        print(table_fm.to_string(index=False, justify="left", col_space=12, max_colwidth=30))
        print("\n=== FM AUG: Averages ===")
        for k, v in summary_fm.items():
            print(f"{k}: {v:.4f}" if v == v else f"{k}: NaN")

        print(f"\nEnhanced visualizations saved under: {VIZ_DIR}/orig and {VIZ_DIR}/fmaug")

# To use enhanced visualization, replace the main() call with:
# main_with_enhanced_viz()


# In[ ]:


#!/usr/bin/env python3
import os
import re
import random
import numpy as np
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# =========================
# USER SETTINGS (EDIT THESE)
# =========================
MODEL_CKPT = "/mnt/scratch1/sachindu/Cur-ProRand/checkpoints_rc-unet/pancreas/1:1/123/best_model.pth"
TEST_CT_DIR = "/mnt/scratch1/sachindu/Data/Test/gb/test_ct"
TEST_MRI_DIR = "/mnt/scratch1/sachindu/Data/Test/gb/test_mri"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
NUM_WORKERS = 2

# Thresholding
THRESHOLD_ORIG = 0.5     # for binarizing probabilities (no-aug)
THRESHOLD_FMAUG = 0.5    # for FM Aug predictions
OPTIONAL_SWEEP_THRESHOLDS = False # set True to find better threshold on union

# Outputs
SAVE_CSV_PATH_ORIG = None         # e.g., "results_orig.csv"
SAVE_CSV_PATH_FMAUG = None        # e.g., "results_fmaug.csv"
VIZ_DIR = None                    # e.g., "viz_compare"
VIZ_PATIENTS = 8

# FM Aug controls (test-time)
APPLY_FMAUG = True                # if True, also run FM Aug evaluation
FMAUG_MIXUP_TYPE = "None"         # "None" or "patch,grid,smooth"
FMAUG_USE_MASK = False            # if True, uses GT mask in augmentation (not recommended for test)
FMAUG_SYNC_BATCH = True           # same random params across a batch
# =========================


# =========================
# UNet (same as your training)
# =========================
class UNet(nn.Module):
    def __init__(self, input_channels=1, n_classes=1):
        super().__init__()
        self.enc1 = self._contract_block(input_channels, 32)
        self.enc2 = self._contract_block(32, 64)
        self.enc3 = self._contract_block(64, 128)
        self.bottleneck = self._double_conv(128, 256)
        self.upconv3 = self._up_block(256, 128)
        self.upconv2 = self._up_block(128, 64)
        self.upconv1 = self._up_block(64, 32)
        self.out_layer = nn.Conv2d(32, n_classes, kernel_size=1)
        self.apply(self._init_weights)

    def _double_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3)
        )

    def _contract_block(self, in_channels, out_channels):
        return nn.Sequential(self._double_conv(in_channels, out_channels), nn.MaxPool2d(kernel_size=2, stride=2))

    def _up_block(self, in_channels, out_channels):
        return nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
                             self._double_conv(out_channels * 2, out_channels))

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
        out = self.out_layer(dec1)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

# =========================
# Dataset and parsing
# =========================
class MRI_CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = sorted([os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')])
        if len(self.file_paths) == 0:
            raise ValueError(f"No .npy files in {folder_path}")
    def __len__(self): return len(self.file_paths)
    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        data = np.load(file_path, allow_pickle=True)
        if isinstance(data, np.ndarray) and data.shape == ():
            data = data.item()
        if not isinstance(data, dict):
            raise ValueError(f"Unsupported format in {file_path}")
        img = data.get('image', None); msk = data.get('mask', None)
        if img is None or msk is None:
            raise ValueError(f"Missing image/mask in {file_path}")
        img = img.astype(np.float32)
        msk = (msk.astype(np.float32) > 0.5).astype(np.float32)
        return torch.tensor(img).unsqueeze(0), torch.tensor(msk).unsqueeze(0), file_path

_pat = re.compile(r'^(?P<mod>CT|MRI)[^_]*_(?P<p1>[^_]+)_(?P<p2>[^_]+)_(?P<slice>\d+)\.npy$', re.IGNORECASE)
def parse_filename(fp):
    base = os.path.basename(fp)
    mod = 'CT' if base.upper().startswith('CT') else ('MRI' if base.upper().startswith('MRI') else 'UNK')
    m = _pat.match(base)
    if m:
        pid = m.group('p2')
        sid = int(m.group('slice'))
        return mod, pid, sid
    parts = base.replace('.npy','').split('_')
    sid = None
    for p in parts[::-1]:
        if p.isdigit():
            sid = int(p); break
    if sid is None: raise ValueError(f"Cannot parse slice id from {base}")
    pid = parts[1] if len(parts) > 2 else parts[0]
    return mod, pid, sid

# =========================
# FM Aug (inference-time)
# =========================
def _butterworth_highpass_mask(h: int, w: int, d0_ratio: float, order: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(-0.5, 0.5, steps=h, device=device),
        torch.linspace(-0.5, 0.5, steps=w, device=device),
        indexing="ij",
    )
    d = torch.sqrt(xx * xx + yy * yy) + 1e-8
    d0 = max(float(d0_ratio), 1e-4)
    low = 1.0 / (1.0 + (d / d0).pow(2 * int(order)))
    high = 1.0 - low
    return high.unsqueeze(0).unsqueeze(0)

class HFCFilter(nn.Module):
    def __init__(self, do_median_padding=True, normalization_percentile_threshold=3.0, sub_mask=False):
        super().__init__()
        self.do_median_padding = do_median_padding
        self.normalization_percentile_threshold = float(normalization_percentile_threshold)
        self.sub_mask = bool(sub_mask)

    @staticmethod
    def median_padding(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        med = x.view(b, c, -1).median(dim=-1).values
        med = (med + 0.2).unsqueeze(-1).unsqueeze(-1)
        return mask * x + (1.0 - mask) * med

    def _percentile_norm(self, t: torch.Tensor) -> torch.Tensor:
        p = self.normalization_percentile_threshold / 100.0
        flat = t.flatten(2)
        lo = torch.quantile(flat, q=p, dim=-1, keepdim=True).unsqueeze(-1)
        hi = torch.quantile(flat, q=1.0 - p, dim=-1, keepdim=True).unsqueeze(-1)
        t = (t - lo) / (hi - lo + 1e-6)
        return t.clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        device = x.device
        if mask is None:
            mask = torch.ones_like(x, device=device)
        if self.do_median_padding:
            x = self.median_padding(x, mask)
        res = self.get_hfc(x, mask)
        res = self._percentile_norm(res)
        if self.sub_mask:
            res = res * mask
        return res

    def get_hfc(self, x, mask):
        raise NotImplementedError

class FourierButterworthHFCFilter(HFCFilter):
    def __init__(self, butterworth_d0_ratio=0.05, butterworth_n=2, do_median_padding=True, normalization_percentile_threshold=3.0, sub_mask=False):
        super().__init__(do_median_padding, normalization_percentile_threshold, sub_mask)
        self.d0_ratio = float(butterworth_d0_ratio)
        self.order = int(butterworth_n)

    def get_hfc(self, x, mask=None):
        b, c, h, w = x.shape
        device = x.device
        X = torch.fft.fft2(x.to(torch.float32), dim=(-2, -1))
        Xc = torch.fft.fftshift(X, dim=(-2, -1))
        H = _butterworth_highpass_mask(h, w, self.d0_ratio, self.order, device=device)
        Yc = Xc * H
        Y = torch.fft.ifftshift(Yc, dim=(-2, -1))
        y = torch.fft.ifft2(Y, dim=(-2, -1)).real
        return y.to(x.dtype)

def _gaussian_kernel2d(ksize: int, sigma: float, device: torch.device):
    ax = torch.arange(ksize, device=device) - (ksize - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel

def _mask_patch(h: int, w: int, device: torch.device, num_patches: int = 4, min_frac=0.1, max_frac=0.3):
    m = torch.zeros((1, 1, h, w), device=device)
    for _ in range(num_patches):
        ph = int(random.uniform(min_frac, max_frac) * h)
        pw = int(random.uniform(min_frac, max_frac) * w)
        y0 = random.randint(0, max(0, h - ph))
        x0 = random.randint(0, max(0, w - pw))
        m[:, :, y0 : y0 + ph, x0 : x0 + pw] = 1.0
    return m

def _mask_grid(h: int, w: int, device: torch.device, cells: int = 8, fill_prob: float = 0.5):
    m = torch.zeros((1, 1, h, w), device=device)
    cell_h = max(1, h // cells)
    cell_w = max(1, w // cells)
    for i in range(cells):
        for j in range(cells):
            if random.random() < fill_prob:
                y0 = i * cell_h; x0 = j * cell_w
                m[:, :, y0 : min(h, y0 + cell_h), x0 : min(w, x0 + cell_w)] = 1.0
    return m

def _mask_smooth(h: int, w: int, device: torch.device, ksize: int = 31, sigma: float = 7.0, thresh: float = 0.5):
    noise = torch.rand((1, 1, h, w), device=device)
    ksize = max(3, ksize | 1)
    kernel = _gaussian_kernel2d(ksize, sigma, device=device).view(1, 1, ksize, ksize)
    pad = ksize // 2
    smooth = F.conv2d(noise, kernel, padding=pad)
    smooth = (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-6)
    mask = (smooth > thresh).float()
    return mask

def _generate_merge_mask(h: int, w: int, device: torch.device, mask_types):
    mtype = random.choice(mask_types)
    if mtype == "patch":
        return _mask_patch(h, w, device)
    elif mtype == "grid":
        return _mask_grid(h, w, device)
    elif mtype == "smooth":
        return _mask_smooth(h, w, device)
    else:
        return torch.ones((1, 1, h, w), device=device)

class FMAug(nn.Module):
    def __init__(self, mixup_type="None", do_median_padding=True, normalization_percentile_threshold=3.0, sub_mask=False, device="cuda"):
        super().__init__()
        self.device = torch.device(device)
        self.mask_types = [] if mixup_type == "None" else [t.strip() for t in mixup_type.split(",")]
        self.do_median_padding = do_median_padding
        self.normalization_percentile_threshold = normalization_percentile_threshold
        self.sub_mask = sub_mask
        self.d0_choices = [0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15]
        self.n_choices = [1, 2, 3]

    def _make_filter(self, d0, n):
        return FourierButterworthHFCFilter(
            butterworth_d0_ratio=d0,
            butterworth_n=n,
            do_median_padding=self.do_median_padding,
            normalization_percentile_threshold=self.normalization_percentile_threshold,
            sub_mask=self.sub_mask
        ).to(self.device)

    @torch.no_grad()
    def forward(self, image: torch.Tensor, mask: torch.Tensor = None, sync_across_batch=True) -> torch.Tensor:
        assert image.dim() == 4 and image.shape[1] == 1, "FMAug expects BCHW with C=1."
        image = image.to(self.device)
        mask = mask.to(self.device) if mask is not None else None
        b, c, h, w = image.shape

        # First HFC
        d0_1 = random.choice(self.d0_choices)
        n_1 = random.choice(self.n_choices)
        y1 = self._make_filter(d0_1, n_1)(image, mask)

        if not self.mask_types:
            return y1

        # Second HFC + mask mix
        d0_2 = random.choice(self.d0_choices)
        n_2 = random.choice(self.n_choices)
        y2 = self._make_filter(d0_2, n_2)(image, mask)

        merge_mask = _generate_merge_mask(h, w, self.device, self.mask_types).expand(b, 1, h, w)
        out = merge_mask * y1 + (1.0 - merge_mask) * y2
        return out

# =========================
# Metrics
# =========================
def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    inter = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    if union == 0: return 1.0
    return (2.0 * inter + smooth) / (union + smooth)

# =========================
# Inference (plain UNet)
# =========================
@torch.no_grad()
def infer_batch(model, x, device):
    x = x.to(device, non_blocking=True)
    logits = model(x)
    return logits

# =========================
# Evaluation helper
# =========================
@torch.no_grad()
def evaluate(model, folders, device, batch_size=4, num_workers=2, thr=0.5, viz_dir=None, viz_patients=8,
             fm_aug: FMAug = None, fm_use_mask=False, fm_sync=True, tag="orig"):
    """
    If fm_aug is provided, evaluates with FM augmentation applied to inputs before inference.
    tag: used to save visualizations in subfolder (e.g., 'orig' or 'fmaug')
    """
    model.eval(); model.to(device)
    patient_vols = defaultdict(lambda: {"s":{}, "g":{}, "x":{}, "x_aug":{}, "mod": None})

    if viz_dir is not None:
        out_dir = os.path.join(viz_dir, tag)
        os.makedirs(out_dir, exist_ok=True)
    else:
        out_dir = None

    for folder in folders:
        ds = MRI_CTMaskDataset(folder)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        for x, y, files in loader:
            y = y.to(device, non_blocking=True)
            if fm_aug is not None:
                x_aug = fm_aug(x, mask=y if fm_use_mask else None, sync_across_batch=fm_sync)
                logits = infer_batch(model, x_aug, device)
            else:
                x_aug = None
                logits = infer_batch(model, x, device)

            probs = torch.sigmoid(logits).cpu().numpy()
            ys    = y.cpu().numpy()
            xs    = x.cpu().numpy()
            xs_aug= x_aug.cpu().numpy() if x_aug is not None else None

            for j in range(x.shape[0]):
                mod, pid, sid = parse_filename(files[j])
                key = f"{mod}_{pid}"
                patient_vols[key]["s"][sid]   = (probs[j,0] > thr).astype(np.float32)
                patient_vols[key]["g"][sid]   = ys[j,0].astype(np.float32)
                patient_vols[key]["x"][sid]   = xs[j,0].astype(np.float32)
                if xs_aug is not None:
                    patient_vols[key]["x_aug"][sid] = xs_aug[j,0].astype(np.float32)
                patient_vols[key]["mod"]      = mod

    rows = []
    for key, d in patient_vols.items():
        sids = sorted(d["s"].keys())
        if not sids: continue
        pv = np.stack([d["s"][k] for k in sids], axis=0)
        gv = np.stack([d["g"][k] for k in sids], axis=0)
        dice = dice_coefficient_3d(pv, gv)
        rows.append({"patient_key": key, "modality": d["mod"], "n_slices": len(sids), "dice3d": float(dice)})

    if not rows:
        raise RuntimeError(f"[{tag}] No patients reconstructed. Check filenames and folder contents.")

    table = pd.DataFrame(rows).sort_values(by=["modality","patient_key"]).reset_index(drop=True)
    summary = {
        "avg_all": float(table["dice3d"].mean()),
        "avg_ct":  float(table.loc[table["modality"]=="CT","dice3d"].mean()) if (table["modality"]=="CT").any() else float("nan"),
        "avg_mri": float(table.loc[table["modality"]=="MRI","dice3d"].mean()) if (table["modality"]=="MRI").any() else float("nan"),
    }

    # Visualize mid-slice per patient (input, optionally augmented input, GT, Prediction)
    if out_dir is not None:
        keys = list(patient_vols.keys()); random.shuffle(keys)
        for key in keys[:min(viz_patients, len(keys))]:
            d = patient_vols[key]; sids = sorted(d["s"].keys())
            if not sids: continue
            mid = sids[len(sids)//2]
            img, gt, pr = d["x"][mid], d["g"][mid], d["s"][mid]
            show_aug = "x_aug" in d and mid in d["x_aug"]
            plt.figure(figsize=(16,4) if show_aug else (12,4))
            plt.subplot(1,4,1); plt.title(f"{key} | input {mid}"); plt.imshow(img, cmap="gray"); plt.axis("off")
            col = 2
            if show_aug:
                plt.subplot(1,4,2); plt.title("FM Input"); plt.imshow(d["x_aug"][mid], cmap="gray"); plt.axis("off")
                col = 3
            plt.subplot(1,4,col); plt.title("Ground Truth"); plt.imshow(gt, cmap="hot"); plt.axis("off")
            plt.subplot(1,4,col+1); plt.title("Prediction"); plt.imshow(pr, cmap="hot"); plt.axis("off")
            outp = os.path.join(out_dir, f"{key}_slice{mid}.png")
            plt.tight_layout(); plt.savefig(outp, dpi=120); plt.close()

    return table, summary, patient_vols

# =========================
# Optional: threshold sweep helper (with transform)
# =========================
@torch.no_grad()
def sweep_thresholds(model, loader, device, grid=np.linspace(0.15,0.65,11), transform=None):
    files_all, P_all, G_all = [], [], []
    for x, y, files in loader:
        x = x.to(device); y = y.to(device)
        if transform is not None:
            x = transform(x, y)
        P_all.append(torch.sigmoid(model(x)).cpu().numpy())
        G_all.append(y.cpu().numpy()); files_all.extend(files)
    P = np.concatenate(P_all, 0); G = np.concatenate(G_all, 0)

    def dice_for_thr(thr):
        vols = defaultdict(lambda: {"s":{}, "g":{}})
        for j, fp in enumerate(files_all):
            mod, pid, sid = parse_filename(fp)
            key = f"{mod}_{pid}"
            vols[key]["s"][sid] = (P[j,0] > thr).astype(np.float32)
            vols[key]["g"][sid] = G[j,0].astype(np.float32)
        dices=[]
        for key, d in vols.items():
            sids = sorted(d["s"].keys())
            if not sids: continue
            pv = np.stack([d["s"][k] for k in sids], 0); gv = np.stack([d["g"][k] for k in sids], 0)
            inter = (pv*gv).sum(); uni = pv.sum()+gv.sum()
            dices.append(1.0 if uni==0 else (2*inter+1e-6)/(uni+1e-6))
        return float(np.mean(dices)) if dices else float("nan")

    best = (0.5, -1.0)
    for t in grid:
        d = dice_for_thr(float(t))
        if d == d and d > best[1]:
            best = (float(t), d)
    return best

# =========================
# Run
# =========================
def main():
    device = torch.device(DEVICE)
    model = UNet(input_channels=1, n_classes=1).to(device).eval()
    state = torch.load(MODEL_CKPT, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)

    # Build FM Aug (for test-time augmentation)
    fm_aug = FMAug(
        mixup_type=FMAUG_MIXUP_TYPE,
        do_median_padding=True,
        normalization_percentile_threshold=3.0,
        sub_mask=False,  # avoid GT leakage at test
        device=str(device)
    ) if APPLY_FMAUG else None

    # Prepare test folders
    folders = []
    if os.path.isdir(TEST_CT_DIR):  folders.append(TEST_CT_DIR)
    if os.path.isdir(TEST_MRI_DIR): folders.append(TEST_MRI_DIR)
    if not folders:
        raise ValueError("No valid test folders. Check TEST_CT_DIR / TEST_MRI_DIR.")

    # Optionally sweep threshold(s)
    thr_orig = THRESHOLD_ORIG
    thr_fm   = THRESHOLD_FMAUG

    if OPTIONAL_SWEEP_THRESHOLDS:
        # Build a single loader over the union for consistent sweep
        ds_all = []
        if os.path.isdir(TEST_CT_DIR):  ds_all.append(MRI_CTMaskDataset(TEST_CT_DIR))
        if os.path.isdir(TEST_MRI_DIR): ds_all.append(MRI_CTMaskDataset(TEST_MRI_DIR))
        from torch.utils.data import ConcatDataset
        loader_all = DataLoader(ConcatDataset(ds_all), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

        # Sweep for baseline (no transform)
        best_thr_o, best_dice_o = sweep_thresholds(model, loader_all, device)
        thr_orig = best_thr_o
        print(f"[Sweep ORIG] Best thr={thr_orig:.2f}, Avg Dice={best_dice_o:.4f}")

        # Sweep for FM Aug (with transform)
        if APPLY_FMAUG:
            def tform(x, y): return fm_aug(x, mask=y if FMAUG_USE_MASK else None, sync_across_batch=FMAUG_SYNC_BATCH)
            best_thr_f, best_dice_f = sweep_thresholds(model, loader_all, device, transform=tform)
            thr_fm = best_thr_f
            print(f"[Sweep FM] Best thr={thr_fm:.2f}, Avg Dice={best_dice_f:.4f}")

    # Evaluate ORIGINAL
    table_orig, summary_orig, vols_orig = evaluate(
        model=model,
        folders=folders,
        device=device,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        thr=thr_orig,
        viz_dir=VIZ_DIR,
        viz_patients=VIZ_PATIENTS,
        fm_aug=None,
        fm_use_mask=False,
        fm_sync=True,
        tag="orig"
    )

    print("\n=== ORIG: Per-patient 3D Dice ===")
    print(table_orig.to_string(index=False, justify="left", col_space=12, max_colwidth=30))
    print("\n=== ORIG: Averages ===")
    for k, v in summary_orig.items():
        print(f"{k}: {v:.4f}" if v == v else f"{k}: NaN")

    if SAVE_CSV_PATH_ORIG:
        os.makedirs(os.path.dirname(SAVE_CSV_PATH_ORIG) or ".", exist_ok=True)
        table_orig.to_csv(SAVE_CSV_PATH_ORIG, index=False)
        print(f"Saved ORIG results to: {SAVE_CSV_PATH_ORIG}")

    # Evaluate FM AUG (optional)
    if APPLY_FMAUG and fm_aug is not None:
        table_fm, summary_fm, vols_fm = evaluate(
            model=model,
            folders=folders,
            device=device,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            thr=thr_fm,
            viz_dir=VIZ_DIR,
            viz_patients=VIZ_PATIENTS,
            fm_aug=fm_aug,
            fm_use_mask=FMAUG_USE_MASK,
            fm_sync=FMAUG_SYNC_BATCH,
            tag="fmaug"
        )

        print("\n=== FM AUG: Per-patient 3D Dice ===")
        print(table_fm.to_string(index=False, justify="left", col_space=12, max_colwidth=30))
        print("\n=== FM AUG: Averages ===")
        for k, v in summary_fm.items():
            print(f"{k}: {v:.4f}" if v == v else f"{k}: NaN")

        if SAVE_CSV_PATH_FMAUG:
            os.makedirs(os.path.dirname(SAVE_CSV_PATH_FMAUG) or ".", exist_ok=True)
            table_fm.to_csv(SAVE_CSV_PATH_FMAUG, index=False)
            print(f"Saved FM AUG results to: {SAVE_CSV_PATH_FMAUG}")

        # If visualization enabled, also create side-by-side comparison for a few patients
        if VIZ_DIR is not None:
            print(f"Saved visualizations under: {VIZ_DIR}/orig and {VIZ_DIR}/fmaug")

if __name__ == "__main__":
    main()


# In[5]:


# ------------------------- CONFIG: EDIT THESE PATHS -------------------------
MODEL_CKPT = "/mnt/scratch1/sachindu/RC-Unet/checkpoints_rc-unet/FL/gb/1:1/42/best.pth"
TEST_CT_DIR = "/mnt/scratch1/sachindu/Data/Test/gb/test_ct"
TEST_MRI_DIR = "/mnt/scratch1/sachindu/Data/Test/gb/test_mri"
# ----------------------------------------------------------------------------

import os
import random
from collections import defaultdict, OrderedDict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ========================= Model (match training UNet) =========================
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

        out = self.out_layer(dec1)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ========================= Dataset =========================
class TestMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
        self.file_paths.sort()

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        img = torch.tensor(data['image'].astype(np.float32)).unsqueeze(0)  # [1,H,W]
        mask = torch.tensor(data['mask'].astype(np.float32)).unsqueeze(0)  # [1,H,W]
        path = self.file_paths[idx]
        return img, mask, path


# ========================= Filename parsing =========================
def parse_patient_and_slice(file_path):
    """
    Pattern: <MODALITY>_<DATASET>_<PATIENT>_slice_<SLICE>.npy
      e.g., CT_amos_0006_slice_1.npy, MRI_amos_0012_slice_23.npy
    Returns: (modality, patient_id, slice_number)
    Groups by patient_id = "{dataset}_{patient}" e.g., "amos_0006"
    """
    fname = os.path.basename(file_path)
    stem = fname[:-4] if fname.endswith('.npy') else os.path.splitext(fname)[0]
    parts = stem.split('_')  # [modality, dataset, patient, 'slice', slice_no]

    modality_token = parts[0].upper() if len(parts) > 0 else ""
    modality = 'CT' if modality_token.startswith('CT') else ('MRI' if modality_token.startswith('MRI') else modality_token)

    dataset = parts[1] if len(parts) > 1 else ""
    patient = parts[2] if len(parts) > 2 else ""

    # Slice number after literal 'slice'
    slice_num = None
    if 'slice' in parts:
        i = parts.index('slice')
        if i + 1 < len(parts):
            try:
                slice_num = int(parts[i + 1])
            except ValueError:
                pass
    if slice_num is None:
        # Fallback: last numeric token
        for p in reversed(parts):
            if p.isdigit():
                slice_num = int(p)
                break
    if slice_num is None:
        raise ValueError(f"Cannot parse slice number from filename: {fname}")

    patient_id = f"{dataset}_{patient}" if dataset and patient else (patient or stem)
    return modality, patient_id, slice_num


# ========================= Metrics =========================
def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2.0 * intersection + smooth) / (union + smooth)


# ========================= Inference helpers =========================
def _clean_state_dict_keys(state_dict):
    """Remove 'module.' prefix if model was saved from DataParallel/Distributed."""
    if not state_dict:
        return state_dict
    sample_key = next(iter(state_dict.keys()))
    if sample_key.startswith('module.'):
        return {k[len('module.'):]: v for k, v in state_dict.items()}
    return state_dict

def load_model(model_ckpt, device):
    model = UNet(input_channels=1, n_classes=1).to(device)
    state = torch.load(model_ckpt, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    state = _clean_state_dict_keys(state)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

@torch.no_grad()
def run_test_on_dir(model, test_dir, device, batch_size=8, num_workers=2):
    ds = TestMaskDataset(test_dir)
    if len(ds) == 0:
        return OrderedDict(), OrderedDict(), {}

    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    patients = defaultdict(lambda: {"slices": {}, "gt_slices": {}, "img_slices": {}, "modality": None})

    model.eval()
    for images, masks, paths in dl:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        masks_np = masks.numpy()
        imgs_np = images.cpu().numpy()

        for j in range(len(paths)):
            modality, pid, sidx = parse_patient_and_slice(paths[j])
            patients[pid]["modality"] = modality
            patients[pid]["slices"][sidx] = probs[j, 0]      # [H,W]
            patients[pid]["gt_slices"][sidx] = masks_np[j, 0]
            patients[pid]["img_slices"][sidx] = imgs_np[j, 0]

    # Per-patient Dice and also keep all slices for later visualization
    patient_dice = OrderedDict()
    for pid in sorted(patients.keys()):
        pdata = patients[pid]
        idxs = sorted(pdata["slices"].keys())
        if len(idxs) == 0:
            continue
        pred_vol = np.stack([pdata["slices"][k] for k in idxs], axis=0)   # [D,H,W]
        gt_vol = np.stack([pdata["gt_slices"][k] for k in idxs], axis=0)  # [D,H,W]
        dsc = dice_coefficient_3d(pred_vol, gt_vol)
        patient_dice[pid] = (dsc, pdata["modality"])

    return patient_dice, patients


# ========================= Reporting/Visualization =========================
def print_scores(scores, title):
    if not scores:
        print(f"{title}: No patients found.")
        return
    print(f"\n{title}:")
    for pid, (d, mod) in scores.items():
        print(f"  Patient {pid} [{mod}]: Dice = {d:.4f}")
    avg = np.mean([d for d, _ in scores.values()])
    print(f"  Average {title} Dice: {avg:.4f}")

def select_middle_organ_slice(pdata):
    # pdata: {"slices": {idx: prob2d}, "gt_slices": {idx: gt2d}, "img_slices": {idx: img2d}, ...}
    organ_idxs = [k for k, gt in pdata["gt_slices"].items() if np.sum(gt) > 0]
    if not organ_idxs:
        return None
    organ_idxs.sort()
    mid = organ_idxs[len(organ_idxs) // 2]
    return pdata["img_slices"][mid], pdata["gt_slices"][mid], pdata["slices"][mid]

def build_vis_samples(patients_dict, scores_dict, max_n=5):
    # Collect patients that have at least one organ slice
    eligible = []
    for pid, pdata in patients_dict.items():
        sample = select_middle_organ_slice(pdata)
        if sample is not None:
            dice, _mod = scores_dict.get(pid, (np.nan, ""))
            eligible.append((pid, sample, dice))
    random.shuffle(eligible)
    chosen = eligible[:min(max_n, len(eligible))]
    return {pid: (sample[0], sample[1], sample[2], dice) for pid, sample, dice in chosen}

def visualize_samples(samples_dict, title):
    if len(samples_dict) == 0:
        print(f"No patients with organ slices to visualize for {title}.")
        return
    nrows, ncols = len(samples_dict), 3
    plt.figure(figsize=(4 * ncols, 3.5 * nrows))
    for i, (pid, (img, gt, pred, dice)) in enumerate(samples_dict.items()):
        pred_bin = (pred > 0.5).astype(np.float32)

        ax = plt.subplot(nrows, ncols, i * ncols + 1)
        ax.imshow(img, cmap='gray'); ax.set_title(f"{pid}: Image"); ax.axis('off')

        ax = plt.subplot(nrows, ncols, i * ncols + 2)
        ax.imshow(gt, cmap='gray'); ax.set_title("GT Mask"); ax.axis('off')

        ax = plt.subplot(nrows, ncols, i * ncols + 3)
        ax.imshow(pred_bin, cmap='gray'); ax.set_title(f"Pred Mask (Dice {dice:.3f})"); ax.axis('off')
    plt.suptitle(title, y=1.02, fontsize=14)
    plt.tight_layout()
    plt.show()


# ========================= Run =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Reproducibility for sampling
random.seed(123)
np.random.seed(123)
torch.manual_seed(123)

# Load model
model = load_model(MODEL_CKPT, device)

# Evaluate CT and MRI separately
ct_scores, ct_patients = run_test_on_dir(model, TEST_CT_DIR, device, batch_size=8, num_workers=2)
mri_scores, mri_patients = run_test_on_dir(model, TEST_MRI_DIR, device, batch_size=8, num_workers=2)

# Print per-modality scores only (no combined section)
print_scores(ct_scores, "CT Patients")
print_scores(mri_scores, "MRI Patients")

# Visualize middle ORGAN slice of 5 CT and 5 MRI patients
ct_vis = build_vis_samples(ct_patients, ct_scores, max_n=5)
mri_vis = build_vis_samples(mri_patients, mri_scores, max_n=5)

visualize_samples(ct_vis, "CT: Middle ORGAN slice (5 patients)")
visualize_samples(mri_vis, "MRI: Middle ORGAN slice (5 patients)")



# In[51]:


# ============================================================================
#                        CONFIG: EDIT THESE PATHS
# ============================================================================
MODEL_CKPT   = "/mnt/scratch1/sachindu/Testing/checkpoints_rc-unet/FL/gb/ALL/best_round97_dice0.4351.pth"
TEST_CT_DIR  = "/mnt/scratch1/sachindu/Data/Test/gb/test_ct"
TEST_MRI_DIR = "/mnt/scratch1/sachindu/Data/Test/gb/test_mri"
BATCH_SIZE   = 8
NUM_WORKERS  = 2
VIS_PATIENTS = 5        # number of patients to visualize per modality
SEED         = 123
# ============================================================================

import os
import random
from collections import defaultdict, OrderedDict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ========================= Model =========================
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
            nn.Dropout(0.3),
        )

    def contract_block(self, in_channels, out_channels):
        return nn.Sequential(
            self.double_conv(in_channels, out_channels),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            self.double_conv(out_channels * 2, out_channels),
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

        out = self.out_layer(dec1)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ========================= Dataset =========================
class TestMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = sorted(
            [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(".npy")]
        )

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        img  = torch.tensor(data["image"].astype(np.float32)).unsqueeze(0)
        mask = torch.tensor(data["mask"].astype(np.float32)).unsqueeze(0)
        return img, mask, self.file_paths[idx]


# ========================= Filename parsing =========================
def parse_patient_and_slice(file_path):
    fname = os.path.basename(file_path)
    stem  = fname.replace(".npy", "")
    parts = stem.split("_")

    modality_token = parts[0].upper() if parts else ""
    modality = "CT" if modality_token.startswith("CT") else (
               "MRI" if modality_token.startswith("MRI") else modality_token)

    dataset = parts[1] if len(parts) > 1 else ""
    patient = parts[2] if len(parts) > 2 else ""

    slice_num = None
    if "slice" in parts:
        i = parts.index("slice")
        if i + 1 < len(parts):
            try:
                slice_num = int(parts[i + 1])
            except ValueError:
                pass
    if slice_num is None:
        for p in reversed(parts):
            if p.isdigit():
                slice_num = int(p)
                break
    if slice_num is None:
        raise ValueError(f"Cannot parse slice number from filename: {fname}")

    patient_id = f"{dataset}_{patient}" if dataset and patient else (patient or stem)
    return modality, patient_id, slice_num


# ========================= Metrics =========================
def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32)
    true = (true > 0.5).astype(np.float32)
    intersection = np.sum(pred * true)
    union = np.sum(pred) + np.sum(true)
    return (2.0 * intersection + smooth) / (union + smooth)


# ========================= Checkpoint loader (FL + Centralized) =========================
def _clean_state_dict_keys(state_dict):
    if not state_dict:
        return state_dict
    sample_key = next(iter(state_dict.keys()))
    if sample_key.startswith("module."):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def load_model(model_ckpt, device):
    model = UNet(input_channels=1, n_classes=1).to(device)
    state = torch.load(model_ckpt, map_location=device, weights_only=False)

    # ---- Handle different checkpoint formats ----
    if isinstance(state, dict):
        if "model_state_dict" in state:          # FL checkpoint format
            print(f"  [info] FL checkpoint detected  |  round={state.get('round')}"
                  f"  best_val_dice={state.get('best_val_dice')}")
            state = state["model_state_dict"]
        elif "state_dict" in state:              # Centralized checkpoint format
            state = state["state_dict"]

    state = _clean_state_dict_keys(state)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"  [info] Model loaded from: {model_ckpt}")
    return model


# ========================= Inference =========================
@torch.no_grad()
def run_test_on_dir(model, test_dir, device, batch_size=8, num_workers=2):
    ds = TestMaskDataset(test_dir)
    if len(ds) == 0:
        return OrderedDict(), {}

    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True)

    patients = defaultdict(lambda: {"slices": {}, "gt_slices": {}, "img_slices": {}, "modality": None})

    model.eval()
    for images, masks, paths in dl:
        images  = images.to(device, non_blocking=True)
        logits  = model(images)
        probs   = torch.sigmoid(logits).cpu().numpy()
        masks_np = masks.numpy()
        imgs_np  = images.cpu().numpy()

        for j in range(len(paths)):
            modality, pid, sidx = parse_patient_and_slice(paths[j])
            patients[pid]["modality"]           = modality
            patients[pid]["slices"][sidx]        = probs[j, 0]
            patients[pid]["gt_slices"][sidx]     = masks_np[j, 0]
            patients[pid]["img_slices"][sidx]    = imgs_np[j, 0]

    patient_dice = OrderedDict()
    for pid in sorted(patients.keys()):
        pdata = patients[pid]
        idxs  = sorted(pdata["slices"].keys())
        if not idxs:
            continue
        pred_vol = np.stack([pdata["slices"][k]    for k in idxs], axis=0)
        gt_vol   = np.stack([pdata["gt_slices"][k] for k in idxs], axis=0)
        patient_dice[pid] = (dice_coefficient_3d(pred_vol, gt_vol), pdata["modality"])

    return patient_dice, patients


# ========================= Reporting / Visualization =========================
def print_scores(scores, title):
    if not scores:
        print(f"\n{title}: No patients found.")
        return
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}")
    for pid, (d, mod) in scores.items():
        print(f"  Patient {pid:>20s} [{mod:>3s}] : Dice = {d:.4f}")
    avg = np.mean([d for d, _ in scores.values()])
    print(f"{'─'*60}")
    print(f"  {'Average Dice':>24s}       : {avg:.4f}")
    print(f"{'='*60}")


def select_middle_organ_slice(pdata):
    organ_idxs = sorted([k for k, gt in pdata["gt_slices"].items() if np.sum(gt) > 0])
    if not organ_idxs:
        return None
    mid = organ_idxs[len(organ_idxs) // 2]
    return pdata["img_slices"][mid], pdata["gt_slices"][mid], pdata["slices"][mid]


def build_vis_samples(patients_dict, scores_dict, max_n=5):
    eligible = []
    for pid, pdata in patients_dict.items():
        sample = select_middle_organ_slice(pdata)
        if sample is not None:
            dice, _ = scores_dict.get(pid, (np.nan, ""))
            eligible.append((pid, sample, dice))
    random.shuffle(eligible)
    return {pid: (*sample, dice) for pid, sample, dice in eligible[:max_n]}


def visualize_samples(samples_dict, title):
    if not samples_dict:
        print(f"No patients with organ slices to visualize for {title}.")
        return
    nrows, ncols = len(samples_dict), 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    if nrows == 1:
        axes = [axes]
    for i, (pid, (img, gt, pred, dice)) in enumerate(samples_dict.items()):
        pred_bin = (pred > 0.5).astype(np.float32)
        axes[i][0].imshow(img, cmap="gray");      axes[i][0].set_title(f"{pid}: Image");              axes[i][0].axis("off")
        axes[i][1].imshow(gt, cmap="gray");        axes[i][1].set_title("GT Mask");                    axes[i][1].axis("off")
        axes[i][2].imshow(pred_bin, cmap="gray");  axes[i][2].set_title(f"Pred Mask (Dice {dice:.3f})"); axes[i][2].axis("off")
    fig.suptitle(title, y=1.02, fontsize=14)
    plt.tight_layout()
    plt.show()


# ========================= RUN =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Load model (works for both FL and centralized checkpoints)
model = load_model(MODEL_CKPT, device)

# Evaluate
ct_scores,  ct_patients  = run_test_on_dir(model, TEST_CT_DIR,  device, BATCH_SIZE, NUM_WORKERS)
mri_scores, mri_patients = run_test_on_dir(model, TEST_MRI_DIR, device, BATCH_SIZE, NUM_WORKERS)

# Print scores
print_scores(ct_scores,  "CT Patients")
print_scores(mri_scores, "MRI Patients")

# Visualize
ct_vis  = build_vis_samples(ct_patients,  ct_scores,  max_n=VIS_PATIENTS)
mri_vis = build_vis_samples(mri_patients, mri_scores, max_n=VIS_PATIENTS)

visualize_samples(ct_vis,  "CT: Middle ORGAN slice (5 patients)")
visualize_samples(mri_vis, "MRI: Middle ORGAN slice (5 patients)")


# In[2]:


# ======================== Imports & Setup ======================== #
import os, random
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
import matplotlib.pyplot as plt

# for reproducibility (optional)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
        self.file_paths.sort()  # stable order helps debugging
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
        # image, mask -> float32 tensors with channel dim [1,H,W]
        img_tensor = torch.tensor(data['image'].astype(np.float32)).unsqueeze(0)
        mask_tensor = torch.tensor(data['mask'].astype(np.float32)).unsqueeze(0)
        return img_tensor, mask_tensor, self.file_paths[idx]

# ======================== Adaptive Balanced Sampler ======================== #
class AdaptiveDrainSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = int(batch_size)

        self.buckets = {
            'MRI_Organ': dataset.mri_organ_slices[:],
            'MRI_NonOrgan': dataset.mri_non_organ_slices[:],
            'CT_Organ': dataset.ct_organ_slices[:],
            'CT_NonOrgan': dataset.ct_non_organ_slices[:]
        }
        self.original_pools = {k: v[:] for k, v in self.buckets.items()}
        self.total_samples = sum(len(v) for v in self.buckets.values())
        # length = number of batches per epoch; ensure at least 1 for probing
        self.length = max(1, self.total_samples // max(1, self.batch_size))
        self._shuffle_all()

        # at least one MRI_NonOrgan and one Organ (any modality) per batch
        self.mandatory_per_batch = {'MRI_NonOrgan': 1, 'Organ': 1}

    def _shuffle_all(self):
        for k in self.buckets:
            random.shuffle(self.buckets[k])

    def _draw(self, category, n):
        samples = []
        while n > 0:
            if not self.buckets[category]:
                # recycle original pool if bucket depleted
                self.buckets[category] = self.original_pools[category][:] 
                random.shuffle(self.buckets[category])
            take = min(n, len(self.buckets[category]))
            samples.extend(self.buckets[category][:take])
            self.buckets[category] = self.buckets[category][take:]
            n -= take
        return samples

    def _label_counts(self, indices):
        label_counter = Counter()
        ds = self.dataset
        ct_org = set(ds.ct_organ_slices); ct_norg = set(ds.ct_non_organ_slices)
        mri_org = set(ds.mri_organ_slices); mri_norg = set(ds.mri_non_organ_slices)
        for idx in indices:
            if idx in ct_org:         label_counter['CT_Organ'] += 1
            elif idx in ct_norg:      label_counter['CT_NonOrgan'] += 1
            elif idx in mri_org:      label_counter['MRI_Organ'] += 1
            elif idx in mri_norg:     label_counter['MRI_NonOrgan'] += 1
        return label_counter

    def __iter__(self):
        self._shuffle_all()
        keys = list(self.buckets.keys())
        tot = sum(len(self.original_pools[k]) for k in keys)
        if tot == 0:
            raise RuntimeError("Sampler: dataset appears empty.")
        weights = np.array([len(self.original_pools[k]) for k in keys], dtype=np.float32)
        weights = weights / (weights.sum() if weights.sum() > 0 else 1.0)

        for _ in range(self.length):
            # multinomial draw for proportions
            counts = np.random.multinomial(self.batch_size, weights)
            batch = []
            # initial sample per bucket
            for k, c in zip(keys, counts):
                if c > 0:
                    batch.extend(self._draw(k, int(c)))

            # enforce constraints: at least 1 MRI_NonOrgan and 1 Organ (any modality)
            label_map = self._label_counts(batch)
            if label_map['MRI_NonOrgan'] < 1:
                if batch: batch.pop()
                batch += self._draw('MRI_NonOrgan', 1)

            if (label_map['CT_Organ'] + label_map['MRI_Organ']) < 1:
                # pick from the modality with larger original pool
                if len(self.original_pools['MRI_Organ']) >= len(self.original_pools['CT_Organ']):
                    batch += self._draw('MRI_Organ', 1)
                else:
                    batch += self._draw('CT_Organ', 1)

            # if batch somehow drifted above size, trim; if below, pad from largest pool
            if len(batch) > self.batch_size:
                batch = batch[:self.batch_size]
            while len(batch) < self.batch_size:
                # pick from the largest remaining pool
                largest_key = max(self.buckets.keys(), key=lambda k: len(self.buckets[k]))
                if len(self.buckets[largest_key]) == 0:
                    largest_key = max(self.original_pools.keys(), key=lambda k: len(self.original_pools[k]))
                batch.extend(self._draw(largest_key, 1))

            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.length

# ======================== Custom Collate Function ======================== #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ======================== Paths and Loaders ======================== #
# >>>>> EDIT THESE IF NEEDED <<<<<
train_folder   = "/mnt/scratch1/sachindu/Data/Small/gb/exp2_MRI_CT_1to1/train"
val_ct_folder  = "/mnt/scratch1/sachindu/Data/Small/gb/exp2_MRI_CT_1to1/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Data/Small/gb/exp2_MRI_CT_1to1/val_mri"

# Build datasets
assert os.path.isdir(train_folder),   f"Train folder not found: {train_folder}"
assert os.path.isdir(val_ct_folder),  f"Val-CT folder not found: {val_ct_folder}"
assert os.path.isdir(val_mri_folder), f"Val-MRI folder not found: {val_mri_folder}"

train_dataset  = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset= CTMaskDataset(val_mri_folder)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation CT samples: {len(val_ct_dataset)}, Validation MRI samples: {len(val_mri_dataset)}")

# DataLoaders
batch_size = 8
# For notebook probing, keep num_workers=0 & pin_memory=False (safer across environments)
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader  = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=custom_collate,
                           num_workers=0, pin_memory=False)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=False)
val_mri_loader= DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=False)

# ======================== One-Batch Probe & Metadata Display ======================== #
def modality_from_path(p):
    name = os.path.basename(p)
    if name.startswith("CT"):  return "CT"
    if name.startswith("MRI"): return "MRI"
    return "Unknown"

def is_organ(mask_tensor):
    # mask is [1,H,W] float32 per __getitem__
    return bool((mask_tensor > 0).any().item())

# Pull exactly one training batch
batch_imgs, batch_masks, batch_paths = next(iter(train_loader))  # imgs: [B,1,H,W], masks: [B,1,H,W]
B, _, H, W = batch_imgs.shape
print(f"\nLoaded ONE batch from train_loader: B={B}, H={H}, W={W}")

# Per-sample metadata DataFrame
rows = []
for i in range(B):
    img = batch_imgs[i]   # [1,H,W]
    msk = batch_masks[i]  # [1,H,W]
    path = batch_paths[i]
    mod  = modality_from_path(path)
    organ= is_organ(msk)

    img_np = img.numpy()
    msk_np = msk.numpy()

    rows.append({
        "idx_in_batch": i,
        "path": path,
        "modality": mod,
        "organ_present": organ,
        "img_shape": tuple(img.shape),
        "mask_shape": tuple(msk.shape),
        "dtype_img": str(img.dtype).replace("torch.", ""),
        "dtype_mask": str(msk.dtype).replace("torch.", ""),
        "img_min": round(float(np.nanmin(img_np)), 3),
        "img_max": round(float(np.nanmax(img_np)), 3),
        "img_mean": round(float(np.nanmean(img_np)), 3),
        "img_std": round(float(np.nanstd(img_np)), 3),
        "mask_sum": round(float(msk_np.sum()), 3),
        "mask_pos_vox": int((msk_np > 0).sum()),
        "mask_pos_frac": round(float((msk_np > 0).mean()), 6),
    })

df = pd.DataFrame(rows)

# Batch-level summary
counts = Counter((r["modality"], "Organ" if r["organ_present"] else "NonOrgan") for r in rows)
ct_org   = counts.get(("CT","Organ"), 0)
ct_norg  = counts.get(("CT","NonOrgan"), 0)
mri_org  = counts.get(("MRI","Organ"), 0)
mri_norg = counts.get(("MRI","NonOrgan"), 0)

print("\n=== Batch Summary ===")
print(f"CT_Organ: {ct_org} | CT_NonOrgan: {ct_norg} | MRI_Organ: {mri_org} | MRI_NonOrgan: {mri_norg}")

# Display per-sample table
with pd.option_context('display.max_colwidth', None, 'display.width', 200):
    print(df.to_string(index=False))

# Optional: quick visual preview of first two samples
n_preview = min(2, B)
for i in range(n_preview):
    img0 = batch_imgs[i,0].cpu().numpy()
    msk0 = batch_masks[i,0].cpu().numpy()
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1); plt.title(f"[{i}] {modality_from_path(batch_paths[i])} Image"); plt.imshow(img0, cmap="gray"); plt.axis("off")
    plt.subplot(1,2,2); plt.title(f"[{i}] Image + Mask"); plt.imshow(img0, cmap="gray"); plt.imshow(msk0, alpha=0.35); plt.axis("off")
    plt.tight_layout(); plt.show()

# ======================== What I need from you next ======================== #
# 1) Copy the "=== Batch Summary ===" line and the table printed above.
# 2) Tell me the typical img_min/max/mean/std ranges you see for CT vs MRI.
# With that I’ll give you a drop-in SSC module (vectorized, 2D) wired to your loader,
# and show how to feed SSC maps into your model.


# In[3]:


# ======================== SSC (Self-Similarity Context) for 2D ======================== #
import torch
import torch.nn.functional as F
import math

def _gaussian_kernel1d(kernel_size: int, sigma: float, device):
    # Centered 1D Gaussian
    coords = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    g = g / g.sum()
    return g

def _make_window_kernel(kernel_size: int, gaussian: bool, sigma: float, device):
    if gaussian:
        g1 = _gaussian_kernel1d(kernel_size, sigma, device)
        g2 = g1[:, None] @ g1[None, :]  # outer product -> 2D Gaussian
        k = g2
    else:
        k = torch.ones((kernel_size, kernel_size), device=device) / float(kernel_size * kernel_size)
    return k

def compute_ssc2d(
    imgs: torch.Tensor,
    patch_radius: int = 1,
    offsets=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)),  # 6-neigh by default
    gaussian_window: bool = True,
    sigma: float = 1.0,
    eps: float = 1e-8,
):
    """
    Compute SSC maps for a batch of 2D images.

    Args:
        imgs: [B,1,H,W] float32
        patch_radius: r -> window size = 2r+1
        offsets: tuple of (dy, dx) neighbor offsets
        gaussian_window: if True, use Gaussian weighting inside the patch; else uniform box
        sigma: Gaussian sigma (in pixels) for the patch window
    Returns:
        ssc: [B, C, H, W] where C = number of neighbor-neighbor pairs
             (pairs are formed as all unique i<j combinations of the given offsets)
        meta: dict with keys 'pairs', 'window_size'
    """
    assert imgs.dim() == 4 and imgs.size(1) == 1, "Expect [B,1,H,W]"
    device = imgs.device
    B, _, H, W = imgs.shape

    # Build separable/2D window kernel
    ksz = 2 * patch_radius + 1
    k2d = _make_window_kernel(ksz, gaussian_window, sigma, device)  # [ksz, ksz]
    k2d = k2d[None, None, :, :]  # [1,1,ksz,ksz]

    # Pad for valid conv at borders
    pad = patch_radius

    # Pre-shifted neighbors (one channel per offset)
    # Using F.pad + torch.roll keeps shapes constant and is fast
    neighs = []
    for (dy, dx) in offsets:
        # Roll first, then pad-convolve later
        n = torch.roll(imgs, shifts=(dy, dx), dims=(2, 3))  # [B,1,H,W]
        neighs.append(n)
    neighs = torch.cat(neighs, dim=1)  # [B, N, H, W] (N = len(offsets))

    # Prepare all unique neighbor-neighbor pairs (i < j)
    pairs = []
    N = len(offsets)
    for i in range(N):
        for j in range(i+1, N):
            pairs.append((i, j))
    C = len(pairs)

    # For SSD over a window: sum((A-B)^2) = sum(A^2) + sum(B^2) - 2*sum(A*B)
    # We'll get these sums via conv2d with the patch kernel.
    # Compute for all neighbors in one go (vectorized).
    # neighs: [B,N,H,W]
    A = neighs  # alias
    A2 = A * A

    # Convolve each neighbor channel independently: use groups=N
    # We need [B*N,1,H,W] to apply same kernel then reshape back, or use groups.
    # We'll use groups=N by reshaping weight/repeat.
    # Build conv that handles N channels with groups=N
    weight = k2d.repeat(A.size(1), 1, 1, 1)  # [N,1,ksz,ksz]
    A_sum = F.conv2d(F.pad(A, (pad,pad,pad,pad), mode='replicate'), weight, bias=None, stride=1, padding=0, groups=A.size(1))  # [B,N,H,W]
    A2_sum = F.conv2d(F.pad(A2, (pad,pad,pad,pad), mode='replicate'), weight, bias=None, stride=1, padding=0, groups=A.size(1))  # [B,N,H,W]

    # Cross terms for each pair need sum(A_i * A_j) inside the same window
    # We can compute products per pair and convolve.
    ssc_maps = []
    for (i, j) in pairs:
        Ai = A[:, i:i+1]  # [B,1,H,W]
        Aj = A[:, j:j+1]  # [B,1,H,W]
        # sums over window
        Ai2_sum = A2_sum[:, i:i+1]               # sum(Ai^2)
        Aj2_sum = A2_sum[:, j:j+1]               # sum(Aj^2)
        Aij_sum = F.conv2d(
            F.pad(Ai * Aj, (pad,pad,pad,pad), mode='replicate'),
            k2d, bias=None, stride=1, padding=0, groups=1
        )                                        # sum(Ai*Aj)

        ssd_ij = Ai2_sum + Aj2_sum - 2.0 * Aij_sum   # [B,1,H,W]
        ssc_maps.append(ssd_ij)

    D = torch.cat(ssc_maps, dim=1)  # [B,C,H,W] patch SSDs per pair

    # Local scale V: mean of pairwise SSDs at each pixel
    V = D.mean(dim=1, keepdim=True)  # [B,1,H,W]
    ssc = torch.exp(-D / (V + eps))  # [B,C,H,W]

    meta = {
        "pairs": [(offsets[i], offsets[j]) for (i,j) in pairs],
        "window_size": ksz,
        "gaussian_window": gaussian_window,
        "sigma": sigma
    }
    return ssc, meta

# ======================== Run SSC on YOUR one batch ======================== #
device = batch_imgs.device
batch_imgs = batch_imgs.to(device).float()  # [B,1,H,W]

# Choose offsets (good 6-channel set) and patch params
offsets = ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1))
ssc_maps, meta = compute_ssc2d(
    batch_imgs,
    patch_radius=1,          # 3x3 window; try 2 (5x5) if noisier
    offsets=offsets,
    gaussian_window=True,    # Gaussian patch weighting
    sigma=1.0,               # ~patch_radius
)

print(f"SSC maps shape: {ssc_maps.shape}  (B, C, H, W) where C={len(meta['pairs'])}, window={meta['window_size']}x{meta['window_size']}")
print("Pairs (dy,dx) used:")
for k,(a,b) in enumerate(meta["pairs"]):
    print(f"  {k}: {a} vs {b}")

# ======================== Quick diagnostics ======================== #
# Per-sample SSC stats (mean/std over spatial dims for each channel)
B, C, H, W = ssc_maps.shape
ssc_mean = ssc_maps.view(B, C, -1).mean(-1).cpu().numpy()
ssc_std  = ssc_maps.view(B, C, -1).std(-1).cpu().numpy()

import pandas as pd
rows = []
for i in range(B):
    rows.append({
        "idx_in_batch": i,
        "modality": ("CT" if os.path.basename(batch_paths[i]).startswith("CT") else "MRI"),
        **{f"ch{k}_mean": float(ssc_mean[i,k]) for k in range(C)},
        **{f"ch{k}_std":  float(ssc_std[i,k])  for k in range(C)},
    })
pd.set_option("display.width", 180)
pd.set_option("display.max_columns", 200)
print("\nSSC per-sample channel stats (means/stds):")
print(pd.DataFrame(rows).to_string(index=False))

# ======================== Visualize first sample’s SSC channels ======================== #
import matplotlib.pyplot as plt
i0 = 0
img0 = batch_imgs[i0,0].cpu().numpy()
plt.figure(figsize=(12,3))
plt.subplot(1,4,1); plt.title(f"Image[{i0}]"); plt.imshow(img0, cmap="gray"); plt.axis("off")

# Show up to 3 SSC channels
max_show = min(3, C)
for k in range(max_show):
    ch = ssc_maps[i0,k].cpu().numpy()
    plt.subplot(1,4,2+k); plt.title(f"SSC ch{k}")
    plt.imshow(ch, cmap="gray"); plt.axis("off")
plt.tight_layout(); plt.show()


# In[4]:


# ======================== SSC (Self-Similarity Context) — 2D, no training ======================== #
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ---------- Core helpers ----------
def _gaussian_kernel1d(kernel_size: int, sigma: float, device):
    coords = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    return g / g.sum()

def _make_window_kernel(kernel_size: int, gaussian: bool, sigma: float, device):
    if gaussian:
        g1 = _gaussian_kernel1d(kernel_size, sigma, device)
        k = g1[:, None] @ g1[None, :]          # 2D Gaussian via outer product
    else:
        k = torch.ones((kernel_size, kernel_size), device=device) / float(kernel_size * kernel_size)
    return k[None, None]                        # [1,1,ksz,ksz]

# ---------- Batch SSC ----------
@torch.no_grad()
def compute_ssc2d(
    imgs: torch.Tensor,                 # [B,1,H,W], float32
    patch_radius: int = 1,              # r -> window = (2r+1)x(2r+1); r=1 => 3x3
    offsets=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)),  # 6 neighbors -> 15 channels
    gaussian_window: bool = True,
    sigma: float = 1.0,
    eps: float = 1e-8,
):
    """
    Returns:
        ssc:  [B, C, H, W]  where C = len(offsets) choose 2 (all i<j neighbor pairs)
        meta: dict with 'pairs', 'window_size', 'gaussian_window', 'sigma'
    """
    assert imgs.dim() == 4 and imgs.size(1) == 1, "imgs must be [B,1,H,W]"
    device = imgs.device
    B, _, H, W = imgs.shape
    ksz = 2*patch_radius + 1
    k2d = _make_window_kernel(ksz, gaussian_window, sigma, device)  # [1,1,ksz,ksz]
    pad = patch_radius

    # 1) Shift image to get neighbor fields
    neighs = [torch.roll(imgs, shifts=(dy, dx), dims=(2,3)) for (dy,dx) in offsets]
    neighs = torch.cat(neighs, dim=1)      # [B, N, H, W]
    N = neighs.size(1)

    # 2) Precompute windowed sums for A and A^2 via grouped conv
    weight = k2d.repeat(N, 1, 1, 1)        # [N,1,ksz,ksz]
    A, A2 = neighs, neighs*neighs
    A_sum  = F.conv2d(F.pad(A,  (pad,pad,pad,pad), mode='replicate'), weight, groups=N)   # sum(A)
    A2_sum = F.conv2d(F.pad(A2, (pad,pad,pad,pad), mode='replicate'), weight, groups=N)  # sum(A^2)

    # 3) For each neighbor pair (i<j): SSD(P_i,P_j) = sum(Ai^2)+sum(Aj^2) - 2*sum(Ai*Aj)
    pairs = [(i,j) for i in range(N) for j in range(i+1, N)]
    D_maps = []
    for i,j in pairs:
        Ai2 = A2_sum[:, i:i+1]
        Aj2 = A2_sum[:, j:j+1]
        Aij = F.conv2d(F.pad(A[:, i:i+1]*A[:, j:j+1], (pad,pad,pad,pad), mode='replicate'), k2d)
        D = Ai2 + Aj2 - 2.0*Aij             # [B,1,H,W]
        D_maps.append(D)
    D = torch.cat(D_maps, dim=1)            # [B,C,H,W]

    # 4) Local scale V: mean over channels at each pixel (robust, contrast-invariant)
    V = D.mean(dim=1, keepdim=True)         # [B,1,H,W]

    # 5) SSC channels
    ssc = torch.exp(-D / (V + eps))         # [B,C,H,W]

    meta = {
        "pairs": [(offsets[i], offsets[j]) for (i,j) in pairs],
        "window_size": ksz,
        "gaussian_window": gaussian_window,
        "sigma": sigma
    }
    return ssc, meta

# ---------- Pixel inspector (numerical, transparent) ----------
def inspect_pixel_ssc(
    img: torch.Tensor,            # [1,H,W] single image
    y: int, x: int,
    patch_radius: int = 1,
    offsets=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)),
    gaussian_window: bool = True,
    sigma: float = 1.0,
):
    """
    Prints the exact neighbor 3x3 (or 5x5) patches around (y,x), all pairwise SSDs,
    V (mean), and the final SSC values at that pixel. Helps *understand* SSC.
    """
    assert img.dim()==3 and img.size(0)==1, "img must be [1,H,W]"
    device = img.device
    H, W = img.shape[-2], img.shape[-1]
    ksz = 2*patch_radius + 1

    def crop(p, yy, xx):
        y0, y1 = yy-patch_radius, yy+patch_radius+1
        x0, x1 = xx-patch_radius, xx+patch_radius+1
        y0c, x0c = max(y0,0), max(x0,0)
        y1c, x1c = min(y1,H), min(x1,W)
        patch = torch.zeros((ksz, ksz), device=device, dtype=img.dtype)
        patch[(y0c-y0):(y0c-y0)+(y1c-y1+ksz), (x0c-x0):(x0c-x0)+(x1c-x1+ksz)] = p[0, y0c:y1c, x0c:x1c]
        return patch

    # Collect neighbor patches
    neigh = {}
    for name,(dy,dx) in zip(["R","L","U","D","DR","UL"], offsets):  # labels for readability (matches default set)
        ny, nx = (y+dy, x+dx)
        ny = max(0, min(H-1, ny))
        nx = max(0, min(W-1, nx))
        neigh[name] = crop(img, ny, nx)

    # Form pairs (consistent with default compute)
    pair_labels = [("R","L"),("R","U"),("R","D"),("R","DR"),("R","UL"),
                   ("L","U"),("L","D"),("L","DR"),("L","UL"),
                   ("U","D"),("U","DR"),("U","UL"),("D","DR"),("D","UL"),("DR","UL")]

    # Window (for weighted SSD)
    k2d = _make_window_kernel(ksz, gaussian_window, sigma, device)[0,0]  # [ksz,ksz]

    def ssd_w(a,b):
        d = (a-b)**2
        return float((d*k2d).sum().item())

    ssds = []
    for (a,b) in pair_labels:
        ssds.append(ssd_w(neigh[a], neigh[b]))
    V = np.mean(ssds)

    ssc_vals = [np.exp(-d/(V+1e-8)) for d in ssds]

    # Report
    df = pd.DataFrame({
        "Pair": [f"{a}-{b}" for (a,b) in pair_labels],
        "SSD":  np.round(ssds, 6),
        "SSC":  np.round(ssc_vals, 6)
    })
    print(f"\n--- Pixel @ (y={y}, x={x}), window={ksz}x{ksz}, gaussian={gaussian_window}, sigma={sigma} ---")
    print(df.to_string(index=False))
    print(f"Scale V (mean SSD): {V:.6f}")

    return {"patches": neigh, "pairs": pair_labels, "table": df, "V": V}

# ---------- Diagnostics / Visualization ----------
def ssc_summary(ssc: torch.Tensor, paths):
    """Print per-sample channel means/stds (sanity check invariance)."""
    B, C, H, W = ssc.shape
    ssc_mean = ssc.view(B, C, -1).mean(-1).cpu().numpy()
    ssc_std  = ssc.view(B, C, -1).std(-1).cpu().numpy()
    rows = []
    for i in range(B):
        mod = "CT" if str(paths[i]).split("/")[-1].startswith("CT") else "MRI"
        row = {"idx_in_batch": i, "modality": mod}
        for k in range(C):
            row[f"ch{k}_mean"] = float(ssc_mean[i,k])
            row[f"ch{k}_std"]  = float(ssc_std[i,k])
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

def show_ssc_channels(img_1chw: torch.Tensor, ssc_1chw: torch.Tensor, n_show=4, title_prefix=""):
    """Visualize image + a few SSC channels."""
    img = img_1chw[0].cpu().numpy()
    B, C, H, W = 1, ssc_1chw.shape[0], ssc_1chw.shape[-2], ssc_1chw.shape[-1]
    n_show = min(n_show, C)
    plt.figure(figsize=(3*(n_show+1), 3))
    plt.subplot(1, n_show+1, 1); plt.title(f"{title_prefix}Image"); plt.imshow(img, cmap="gray"); plt.axis("off")
    for k in range(n_show):
        ch = ssc_1chw[k].cpu().numpy()
        plt.subplot(1, n_show+1, 2+k); plt.title(f"SSC ch{k}")
        plt.imshow(ch, cmap="gray"); plt.axis("off")
    plt.tight_layout(); plt.show()

# ======================== HOW TO USE (on your already-loaded batch) ======================== #
# Assumes you already have: batch_imgs, batch_masks, batch_paths from your loader probe.
# 1) Compute SSC for the whole batch
ssc_maps, meta = compute_ssc2d(
    batch_imgs.float(),        # [B,1,H,W]
    patch_radius=1,            # try 2 for 5x5 patches
    offsets=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)),
    gaussian_window=True,
    sigma=1.0
)
print(f"SSC maps: {ssc_maps.shape}  | pairs={len(meta['pairs'])} | window={meta['window_size']}x{meta['window_size']}")
print("Pairs used:", meta["pairs"])

# 2) Quick summary to see distributions per sample/channel
print("\nPer-sample SSC channel summary:")
ssc_summary(ssc_maps, batch_paths)

# 3) Visualize the first item: image + a few SSC channels
show_ssc_channels(batch_imgs[0], ssc_maps[0], n_show=4, title_prefix="[0] ")

# 4) Inspect one pixel numerically (choose a coordinate with structure, e.g.,  (y=128, x=128))
#    This prints the actual neighbor patches, SSDs, V, and SSC values for that pixel.
_ = inspect_pixel_ssc(batch_imgs[0], y=128, x=128, patch_radius=1,
                      offsets=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)),
                      gaussian_window=True, sigma=1.0)


# In[2]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# --------------------------------------------------
# 1.  Kidney data  (mean & std  0,20,40,100 CT)
# --------------------------------------------------
x  = np.array([0, 20, 40, 100])

mean_nonGIN = np.array([0.74, 0.813, 0.830, 0.857])
std_nonGIN  = np.array([0.0,  0.020, 0.017, 0.023])

mean_DSBN   = np.array([0.74, 0.847, 0.823, 0.810])
std_DSBN    = np.array([0.0,  0.023, 0.040, 0.081])

mean_GIN    = np.array([0.74, 0.853, 0.873, 0.873])
std_GIN     = np.array([0.0,  0.012, 0.012, 0.012])

mean_FMAug  = np.array([0.74, 0.783, 0.787, 0.733])
std_FMAug   = np.array([0.0,  0.076, 0.045, 0.046])

mean_raffe  = np.array([0.74, 0.717, 0.757, 0.710])
std_raffe   = np.array([0.0,  0.055, 0.025, 0.095])

# --------------------------------------------------
# 2.  Build figure
# --------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(8, 6))
mpl.rcParams['font.size'] = 13

def ribbon(ax, x, m, s, colour, marker, lbl):
    ax.fill_between(x, m - s, m + s, color=colour, alpha=0.18, lw=0)   # 0-100 ribbon
    ax.plot(x, m, color=colour, linewidth=2.2)                         # dark line 0-100
    mask = x >= 20
    ax.plot(x[mask], m[mask], color=colour, marker=marker,
            markersize=7, label=lbl)                                   # markers 20-100

# plot all models
ribbon(ax, x, mean_nonGIN, std_nonGIN, '#1f77b4', 'o', 'non-GIN')
ribbon(ax, x, mean_DSBN,   std_DSBN,   '#ff7f0e', 's', 'DSBN')
ribbon(ax, x, mean_GIN,    std_GIN,    '#2ca02c', '^', 'GIN')
ribbon(ax, x, mean_FMAug,  std_FMAug,  '#d62728', 'd', 'FMAug')
ribbon(ax, x, mean_raffe,  std_raffe,  '#9467bd', 'v', 'raffeSDG')

# --- MRI-only baseline ---
ax.axhline(0.74, color='k', linestyle='--', linewidth=1.5, alpha=0.7, label='MRI-only')

# --------------------------------------------------
# 3.  Axis cosmetics
# --------------------------------------------------
ax.set_xticks([0, 20, 40, 100])
ax.set_xticklabels(['0', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)'])
ax.set_ylabel('3D Dice score  (Kidney)', fontsize=14)
ax.set_xlabel('Number of CT cases', fontsize=14)
ax.set_ylim(0.55, 0.95)
ax.legend(frameon=False, loc='lower right')
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('Kidney_AMOS.png', dpi=400)
plt.show()


# In[5]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# --------------------------------------------------
# 1.  Spleen data  (mean & std  0,20,40,100 CT)
# --------------------------------------------------
x  = np.array([0, 20, 40, 100])

mean_nonGIN = np.array([0.66, 0.740, 0.717, 0.680])
std_nonGIN  = np.array([0.0,  0.020, 0.045, 0.055])

mean_DSBN   = np.array([0.66, 0.713, 0.777, 0.727])
std_DSBN    = np.array([0.0,  0.025, 0.050, 0.090])

mean_GIN    = np.array([0.66, 0.687, 0.740, 0.747])
std_GIN     = np.array([0.0,  0.006, 0.000, 0.006])

mean_FMAug  = np.array([0.66, 0.540, 0.630, 0.727])
std_FMAug   = np.array([0.0,  0.255, 0.145, 0.055])

mean_raffe  = np.array([0.66, 0.633, 0.600, 0.713])
std_raffe   = np.array([0.0,  0.050, 0.010, 0.085])

# --------------------------------------------------
# 2.  Build figure
# --------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(8, 6))
mpl.rcParams['font.size'] = 13

def ribbon(ax, x, m, s, colour, marker, lbl):
    ax.fill_between(x, m - s, m + s, color=colour, alpha=0.18, lw=0)   # 0-100 ribbon
    ax.plot(x, m, color=colour, linewidth=2.2)                         # dark line 0-100
    mask = x >= 20
    ax.plot(x[mask], m[mask], color=colour, marker=marker,
            markersize=7, label=lbl)                                   # markers 20-100

# plot all models
ribbon(ax, x, mean_nonGIN, std_nonGIN, '#1f77b4', 'o', 'non-GIN')
ribbon(ax, x, mean_DSBN,   std_DSBN,   '#ff7f0e', 's', 'DSBN')
ribbon(ax, x, mean_GIN,    std_GIN,    '#2ca02c', '^', 'GIN')
ribbon(ax, x, mean_FMAug,  std_FMAug,  '#d62728', 'd', 'FMAug')
ribbon(ax, x, mean_raffe,  std_raffe,  '#9467bd', 'v', 'raffeSDG')

# --- MRI-only baseline ---
ax.axhline(0.66, color='k', linestyle='--', linewidth=1.5, alpha=0.7, label='MRI-only')

# --------------------------------------------------
# 3.  Axis cosmetics  (legend → upper right)
# --------------------------------------------------
ax.set_xticks([0, 20, 40, 100])
ax.set_xticklabels(['0', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)'])
ax.set_ylabel('3D Dice score  (Spleen)', fontsize=14)
ax.set_xlabel('Number of CT cases', fontsize=14)
ax.set_ylim(0.50, 0.85)
ax.legend(frameon=False, loc='upper right')
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('Spleen_AMOS.png', dpi=400)
plt.show()


# In[20]:


import numpy as np
import matplotlib.pyplot as plt

# ---------- MRI-test data (GIN+DSBN removed) ----------
local_lbl   = ['MRI-only', 'CT-only']
local_val   = [0.12, 0.25]
local_col   = ['#d62728', '#ff7f0e']

central_lbl = ['non-GIN', 'DSBN', 'GIN', 'raffeSDG', 'FMAug']   # ← removed GIN+DSBN
central_val = [0.61, 0.14, 0.6564, 0.51, 0.084]
central_col = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#d62728']

fl_lbl      = ['non-GIN', 'DSBN', 'GIN']
fl_val      = [0.23, 0.002, 0.6567]
fl_col      = ['#1f77b4', '#ff7f0e', '#2ca02c']

# ---------- build grouped x-positions ----------
gap = 2.0
x_local   = np.arange(len(local_val))
x_central = x_local[-1] + 1 + gap + np.arange(len(central_val))
x_fl      = x_central[-1] + 1 + gap + np.arange(len(fl_val))
all_x     = np.concatenate([x_local, x_central, x_fl])
all_val   = local_val + central_val + fl_val
all_col   = local_col + central_col + fl_col
all_lbl   = local_lbl + central_lbl + fl_lbl

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(9.5, 4.5))
bars = ax.bar(all_x, all_val, color=all_col, alpha=0.9, edgecolor='k', lw=0.5)

# value on top
for b, v in zip(bars, all_val):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
            f'{v:.3f}', ha='center', va='bottom', fontsize=9)

# group labels
ax.text(np.mean(x_local),   -0.10, 'Local',    ha='center', fontsize=11, weight='bold', transform=ax.transData)
ax.text(np.mean(x_central), -0.10, 'Central',  ha='center', fontsize=11, weight='bold', transform=ax.transData)
ax.text(np.mean(x_fl),      -0.10, 'FL',       ha='center', fontsize=11, weight='bold', transform=ax.transData)

# cosmetics
ax.set_ylim(0, 0.75)
ax.set_title('Pancreas – AMOS MRI Test Set', fontsize=13, weight='bold')
ax.set_ylabel('3D Dice Score', fontsize=12)
ax.set_xticks(all_x)
ax.set_xticklabels(all_lbl, fontsize=10)
ax.grid(axis='y', alpha=0.25, ls='-')
ax.set_axisbelow(True)
plt.tight_layout()
#plt.savefig('Pancreas_MRI_Test_spaced_noGIN+DSBN.png', dpi=500)
plt.show()


# In[21]:


import numpy as np
import matplotlib.pyplot as plt

# ---------- CT-test data (GIN+DSBN removed) ----------
local_val   = [0.0, 0.64]
central_val = [0.61, 0.4158, 0.6804, 0.51, 0.004]   # order: non-GIN, DSBN, GIN, raffeSDG, FMAug
fl_val      = [0.62, 0.6, 0.6909]

all_val   = local_val + central_val + fl_val

# ---------- figure ----------
fig, ax = plt.subplots(figsize=(9.5, 4.5))
bars = ax.bar(all_x, all_val, color=all_col, alpha=0.9, edgecolor='k', lw=0.5)

# value on top
for b, v in zip(bars, all_val):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
            f'{v:.3f}', ha='center', va='bottom', fontsize=9)

# group labels
ax.text(np.mean(x_local),   -0.10, 'Local',    ha='center', fontsize=11, weight='bold', transform=ax.transData)
ax.text(np.mean(x_central), -0.10, 'Central',  ha='center', fontsize=11, weight='bold', transform=ax.transData)
ax.text(np.mean(x_fl),      -0.10, 'FL',       ha='center', fontsize=11, weight='bold', transform=ax.transData)

# cosmetics
ax.set_ylim(0, 0.75)
ax.set_title('Pancreas – AMOS CT Test Set', fontsize=13, weight='bold')
ax.set_ylabel('3D Dice Score', fontsize=12)
ax.set_xticks(all_x)
ax.set_xticklabels(all_lbl, fontsize=10)
ax.grid(axis='y', alpha=0.25, ls='-')
ax.set_axisbelow(True)
plt.tight_layout()
#plt.savefig('Pancreas_CT_Test_spaced_noGIN+DSBN.png', dpi=500)
plt.show()


# In[5]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  NEW DATA  (taken straight from your table)
# ---------------------------------------------------------
# Local block
local_mri = [0.12, 0.25]          # MRI-only, CT-only
local_ct  = [0.00, 0.64]

# Central block
central_lbl = ['non-GIN', 'GIN', 'GIN+MI', 'DSBN', 'raffeSDG', 'FMAug']
central_mri = [0.61, 0.6564, 0.59, 0.14, 0.51, 0.084]
central_ct  = [0.61, 0.6804, 0.65, 0.4158, 0.51, 0.004]

# FL block
fl_lbl = ['non-GIN', 'DSBN', 'GIN']
fl_mri = [0.23, 0.002, 0.6567]
fl_ct  = [0.62, 0.60, 0.6909]

# ---------------------------------------------------------
#  BAR POSITIONING  (identical to your original)
# ---------------------------------------------------------
gap = 2.0

def build_x(val_list):
    return np.arange(len(val_list))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS  (same 6-element cycle you used before)
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd',
               '#ff7f0e', '#9467bd', '#d62728']   # order matches central_lbl
col_fl      = ['#1f77b4', '#ff7f0e', '#2ca02c']

# ---------------------------------------------------------
#  PLOTTING FUNCTION  (one call per modality)
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    # ---------- flat lists ----------
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10)

    # group labels once, centred, with small downward gap
    y_lab = -0.08   # gap under the x-axis
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    # cosmetics
    ax.set_ylim(0, 0.75)
    ax.set_title(f'Pancreas – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()



# ---------------------------------------------------------
#  DRAW BOTH PLOTS
# ---------------------------------------------------------
# ---------- bottom of the script ----------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[9]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  SPLEEN – NEW TABLE
# ---------------------------------------------------------
# Local block
local_mri = [0.77, 0.65]          # MRI-only, CT-only
local_ct  = [0.0372, 0.88]

# Central block
central_lbl = ['non-GIN', 'GIN', 'GIN+MI', 'DSBN', 'FMAug', 'raffeSDG']
central_mri = [0.88, 0.89, 0.89, 0.11, 0.64, 0.56]
central_ct  = [0.90, 0.91, 0.90, 0.0229, 0.58, 0.80]

# FL block
fl_lbl = ['non-GIN', 'DSBN', 'GIN']
fl_mri = [0.7537, 0.0233, 0.8824]
fl_ct  = [0.8636, 0.76, 0.89]

# ---------------------------------------------------------
#  BAR POSITIONING  (identical to pancreas)
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS  (same 6-colour cycle)
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd',
               '#ff7f0e', '#d62728', '#9467bd']   # order matches central_lbl
col_fl      = ['#1f77b4', '#ff7f0e', '#2ca02c']

# ---------------------------------------------------------
#  PLOTTING ROUTINE  (re-used)
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10)

    # group labels once, centred, with small downward gap
    y_lab = -0.15
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)   # spleen dice can go higher
    ax.set_title(f'Spleen – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[10]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  GALLBLADDER – NEW TABLE
# ---------------------------------------------------------
# Local block
local_mri = [0.32, 0.076]          # MRI-only, CT-only
local_ct  = [0.01, 0.51]

# Central block
central_lbl = ['non-GIN', 'DSBN', 'GIN', 'GIN+MI', 'FmAug', 'raffeSDG']
central_mri = [0.02, 0.076, 0.59, 0.56, 0.34, 0.33]
central_ct  = [0.47, 0.56, 0.61, 0.63, 0.027, 0.58]

# FL block
fl_lbl = ['non-GIN', 'DSBN', 'GIN']
fl_mri = [0.0861, 0.0, 0.5532]
fl_ct  = [0.4486, 0.54, 0.6]

# ---------------------------------------------------------
#  BAR POSITIONING  (identical to pancreas / spleen)
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS  (same 6-colour cycle)
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#ff7f0e', '#2ca02c',
               '#9467bd', '#d62728', '#9467bd']   # order matches central_lbl
col_fl      = ['#1f77b4', '#ff7f0e', '#2ca02c']

# ---------------------------------------------------------
#  PLOTTING ROUTINE  (re-used)
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10)

    # group labels once, centred, with gap
    y_lab = -0.15
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 0.7)
    ax.set_title(f'Gallbladder – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (no save)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[11]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  KIDNEYS – NEW TABLE
# ---------------------------------------------------------
# Local block
local_mri = [0.89, 0.77]          # MRI-only, CT-only
local_ct  = [0.044, 0.87]

# Central block
central_lbl = ['non-GIN', 'GIN', 'GIN+MI', 'DSBN', 'raffeSDG', 'FMAug']
central_mri = [0.89, 0.91, 0.91, 0.74, 0.75, 0.65]
central_ct  = [0.88, 0.90, 0.89, 0.83, 0.74, 0.13]

# FL block
fl_lbl = ['non-GIN', 'DSBN', 'GIN']
fl_mri = [0.7569, 0.0117, 0.8972]
fl_ct  = [0.8764, 0.90, 0.9037]

# ---------------------------------------------------------
#  BAR POSITIONING  (identical to previous organs)
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS  (same 6-colour cycle)
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd',
               '#ff7f0e', '#9467bd', '#d62728']   # order matches central_lbl
col_fl      = ['#1f77b4', '#ff7f0e', '#2ca02c']

# ---------------------------------------------------------
#  PLOTTING ROUTINE  (re-used)
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10)

    # group labels once, centred, with gap
    y_lab = -0.15
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)
    ax.set_title(f'Kidneys – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (no save)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[12]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  LIVER – NEW TABLE
# ---------------------------------------------------------
# Local block
local_mri = [0.85, 0.39]          # MRI-only, CT-only
local_ct  = [0.26, 0.89]

# Central block
central_lbl = ['non-GIN', 'GIN', 'GIN-MI', 'DSBN', 'raffeSDG', 'FMAug']
central_mri = [0.9157, 0.9187, 0.92, 0.78, 0.88, 0.78]
central_ct  = [0.91, 0.93, 0.93, 0.92, 0.83, 0.81]

# FL block
fl_lbl = ['non-GIN', 'DSBN', 'GIN']
fl_mri = [0.7645, 0.1395, 0.853]
fl_ct  = [0.8551, 0.8781, 0.934]

# ---------------------------------------------------------
#  BAR POSITIONING  (identical to previous organs)
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS  (same 6-colour cycle)
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd',
               '#ff7f0e', '#9467bd', '#d62728']   # order matches central_lbl
col_fl      = ['#1f77b4', '#ff7f0e', '#2ca02c']

# ---------------------------------------------------------
#  PLOTTING ROUTINE  (re-used)
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10)

    # group labels once, centred, with gap
    y_lab = -0.15
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)
    ax.set_title(f'Liver – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (no save)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[ ]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# --------------------------------------------------
# 1.  Pancreas data  (mean & std  0,20,40,100 CT)
# --------------------------------------------------
x = np.array([0, 20, 40, 100])

# ---------- MRI-only baseline ----------
MRI_ONLY = 0.073          # <-- put the true value here if different

# ---------- helpers to build mean / std ----------
def build_stats(r1, r2, r3):
    """Round1→x=20, Round2→x=40, Round3→x100.  x=0 duplicates MRI_ONLY."""
    return np.array([MRI_ONLY, r1, r2, r3])

# non-GIN
mean_nonGIN = build_stats(0.22, 0.29, 0.29)
std_nonGIN  = np.zeros(4)   # no std provided → set to 0

# DSBN
mean_DSBN = build_stats(0.20, 0.15, 0.061)
std_DSBN  = np.zeros(4)

# GIN
mean_GIN = build_stats(0.30, 0.34, 0.46)
std_GIN  = np.zeros(4)

# FMAug
mean_FMAug = build_stats(0.006, 0.091, 0.038)
std_FMAug  = np.zeros(4)

# raffeSDG
mean_raffe = build_stats(0.16, 0.14, 0.086)
std_raffe  = np.zeros(4)

# ---------- FL versions ----------
mean_nonGIN_FL = build_stats(0.22, 0.25, 0.03)
std_nonGIN_FL  = np.zeros(4)

mean_DSBN_FL = build_stats(0.0089, 0.000, 0.0002)   # best of the 3 rounds
std_DSBN_FL  = np.zeros(4)

mean_GIN_FL = build_stats(0.29, 0.36, 0.43)
std_GIN_FL  = np.zeros(4)

mean_FMAug_FL = build_stats(0.0024, 0.005, 0.14)
std_FMAug_FL  = np.zeros(4)

mean_raffe_FL = build_stats(0.1511, 0.1351, 0.1394)
std_raffe_FL  = np.zeros(4)

# --------------------------------------------------
# 2.  Build figure
# --------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(8, 6))
mpl.rcParams['font.size'] = 13

def ribbon(ax, x, m, s, colour, marker, lbl, linestyle='-', markerface=None):
    """Ribbon plot: shaded ±std, dark line, markers for x≥20."""
    ax.fill_between(x, m - s, m + s, color=colour, alpha=0.18, lw=0)
    ax.plot(x, m, color=colour, linewidth=2.2, linestyle=linestyle)

    mask = x >= 20
    if markerface is None:
        markerface = colour
    ax.plot(x[mask], m[mask], color=colour, marker=marker,
            markersize=7, markerfacecolor=markerface, label=lbl)

# --- plot original methods (solid) ---
ribbon(ax, x, mean_nonGIN, std_nonGIN, '#1f77b4', 'o', 'non-GIN')
ribbon(ax, x, mean_DSBN,   std_DSBN,   '#ff7f0e', 's', 'DSBN')
ribbon(ax, x, mean_GIN,    std_GIN,    '#2ca02c', '^', 'GIN')
ribbon(ax, x, mean_FMAug,  std_FMAug,  '#d62728', 'd', 'FMAug')
ribbon(ax, x, mean_raffe,  std_raffe,  '#9467bd', 'v', 'raffeSDG')

# --- plot FL versions (dotted line, white-filled marker) ---
ribbon(ax, x, mean_nonGIN_FL, std_nonGIN_FL, '#1f77b4', 'o',
       'non-GIN-FL', linestyle=':', markerface='white')
ribbon(ax, x, mean_DSBN_FL,   std_DSBN_FL,   '#ff7f0e', 's',
       'DSBN-FL',   linestyle=':', markerface='white')
ribbon(ax, x, mean_GIN_FL,    std_GIN_FL,    '#2ca02c', '^',
       'GIN-FL',    linestyle=':', markerface='white')
ribbon(ax, x, mean_FMAug_FL,  std_FMAug_FL,  '#d62728', 'd',
       'FMAug-FL',  linestyle=':', markerface='white')
ribbon(ax, x, mean_raffe_FL,  std_raffe_FL,  '#9467bd', 'v',
       'raffeSDG-FL',linestyle=':', markerface='white')

# --- MRI-only baseline ---
ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.5,
           alpha=0.7, label='MRI-only')

# --------------------------------------------------
# 3.  Axis cosmetics
# --------------------------------------------------
ax.set_xticks([0, 20, 40, 100])
ax.set_xticklabels(['0', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)'])
ax.set_ylabel('3D Dice score  (Pancreas)', fontsize=14)
ax.set_xlabel('Number of CT cases', fontsize=14)
ax.set_ylim(0.0, 0.5)          # adjust if your numbers are higher
ax.legend(frameon=False, loc='lower right', ncol=2, fontsize=11)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig('Pancreas_AMOS.png', dpi=400)
plt.show()


# In[14]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# --------------------------------------------------
# 1.  Pancreas data  (0, 20, 40, 100 CT)
# --------------------------------------------------
x = np.array([0, 20, 40, 100])
MRI_ONLY = 0.21   # baseline

# ---------- helpers ----------
def build_stats(r1, r2, r3):
    """Return mean & std across the three runs for [20,40,100]; x=0 set to MRI_ONLY."""
    means = np.array([MRI_ONLY, r1, r2, r3])
    # std across the 3 rounds – if you have the raw 3 numbers per point, replace here
    # we fake a small std for demo; put your real 3-run std instead
    stds  = np.array([0.0, 0.02, 0.02, 0.02])
    return means, stds

mean_nonGIN, std_nonGIN = build_stats(0.22, 0.29, 0.29)
mean_DSBN,  std_DSBN   = build_stats(0.20, 0.15, 0.061)
mean_GIN,   std_GIN    = build_stats(0.30, 0.34, 0.46)
mean_FMAug, std_FMAug  = build_stats(0.006, 0.091, 0.038)
mean_raffe, std_raffe  = build_stats(0.16, 0.14, 0.086)

mean_nonGIN_FL, std_nonGIN_FL = build_stats(0.22, 0.25, 0.03)
mean_DSBN_FL,   std_DSBN_FL   = build_stats(0.0089, 0.000, 0.0002)
mean_GIN_FL,    std_GIN_FL    = build_stats(0.29, 0.36, 0.43)
mean_FMAug_FL,  std_FMAug_FL  = build_stats(0.0024, 0.005, 0.14)
mean_raffe_FL,  std_raffe_FL  = build_stats(0.1511, 0.1351, 0.1394)

# --------------------------------------------------
# 2.  Figure
# --------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(8, 6))
mpl.rcParams['font.size'] = 13

def ribbon(ax, x, m, s, colour, marker, lbl, linestyle='-', markerface=None):
    """Shaded ribbon + error-bar caps at markers."""
    # light shadow
    ax.fill_between(x, m - s, m + s, color=colour, alpha=0.25, lw=0)
    # main line
    ax.plot(x, m, color=colour, linewidth=2.2, linestyle=linestyle)

    # markers with error bars (x≥20)
    mask = x >= 20
    ax.errorbar(x[mask], m[mask], yerr=s[mask],
                fmt=marker, color=colour, markersize=7,
                markerfacecolor=markerface if markerface else colour,
                markeredgecolor=colour, capsize=3, elinewidth=1.5,
                label=lbl)

# --- solid originals ---
ribbon(ax, x, mean_nonGIN, std_nonGIN, '#1f77b4', 'o', 'non-GIN')
ribbon(ax, x, mean_DSBN,   std_DSBN,   '#ff7f0e', 's', 'DSBN')
ribbon(ax, x, mean_GIN,    std_GIN,    '#2ca02c', '^', 'GIN')
ribbon(ax, x, mean_FMAug,  std_FMAug,  '#d62728', 'd', 'FMAug')
ribbon(ax, x, mean_raffe,  std_raffe,  '#9467bd', 'v', 'raffeSDG')

# --- dotted FL twins ---
ribbon(ax, x, mean_nonGIN_FL, std_nonGIN_FL, '#1f77b4', 'o',
       'non-GIN-FL', linestyle=':', markerface='white')
ribbon(ax, x, mean_DSBN_FL,   std_DSBN_FL,   '#ff7f0e', 's',
       'DSBN-FL',   linestyle=':', markerface='white')
ribbon(ax, x, mean_GIN_FL,    std_GIN_FL,    '#2ca02c', '^',
       'GIN-FL',    linestyle=':', markerface='white')
ribbon(ax, x, mean_FMAug_FL,  std_FMAug_FL,  '#d62728', 'd',
       'FMAug-FL',  linestyle=':', markerface='white')
ribbon(ax, x, mean_raffe_FL,  std_raffe_FL,  '#9467bd', 'v',
       'raffeSDG-FL',linestyle=':', markerface='white')

# --- MRI-only baseline ---
ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.5,
           alpha=0.7, label='MRI-only')

# --------------------------------------------------
# 3.  Cosmetics
# --------------------------------------------------
ax.set_xticks([0, 20, 40, 100])
ax.set_xticklabels(['0', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)'])
ax.set_ylabel('3D Dice score  (Pancreas)', fontsize=14)
ax.set_xlabel('Number of CT cases', fontsize=14)
ax.set_ylim(-0.02, 0.52)
ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=11)
ax.grid(alpha=0.25)

plt.tight_layout()
#plt.savefig('Pancreas_AMOS.png', dpi=400)
plt.show()


# In[20]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# x now starts at 0
x = np.array([0, 20, 40, 100])
MRI_ONLY = 0.74

# --- your existing dictionaries (unchanged) ---
kidneys_central = {
    "non-GIN":   [[0.83, 0.82, 0.79], [0.81, 0.84, 0.84], [0.83, 0.87, 0.87]],
    "DSBN":      [[0.82, 0.86, 0.86], [0.87, 0.79, 0.81], [0.83, 0.87, 0.73]],
    "GIN":       [[0.86, 0.86, 0.84], [0.88, 0.86, 0.88], [0.88, 0.86, 0.88]],
    "FMAug":     [[0.85, 0.70, 0.80], [0.75, 0.84, 0.77], [0.76, 0.68, 0.76]],
    "raffeSDG":  [[0.70, 0.67, 0.78], [0.78, 0.76, 0.73], [0.61, 0.82, 0.70]],
}

kidneys_fl = {
    "non-GIN":   [[0.83,   0.7791, 0.8118], [0.7944, 0.7282, 0.7141], [0.7503, 0.6624, 0.7041]],
    "DSBN":      [[0.85,   0.82,   0.83  ], [0.89,   0.78,   0.83  ], [0.76,   0.63,   0.74  ]],
    "GIN":       [[0.8428, 0.8332, 0.8522], [0.851,  0.8671, 0.8557], [0.8047, 0.8509, 0.8425]],
    "FMAug":     [[0.7492, 0.6582, 0.7869], [0.1779, 0.1192, 0.33  ], [0.1038, 0.1673, 0.6806]],
    "raffeSDG":  [[0.7254, 0.6242, 0.5358], [0.0714, 0.0163, 0.2751], [0.0052, 0.2045, 0.264 ]],
}

palette = {
    "non-GIN":   "#1f77b4",
    "DSBN":      "#ff7f0e",
    "GIN":       "#2ca02c",
    "FMAug":     "#d62728",
    "raffeSDG":  "#9467bd",
}
markers = {"non-GIN":"o", "DSBN":"s", "GIN":"^", "FMAug":"d", "raffeSDG":"v"}

def mean_std_with_baseline(triplets_by_x, baseline):
    """
    triplets_by_x: list of 3 elements (for 20,40,100), each is [r1,r2,r3]
    returns mean/std arrays aligned to x=[0,20,40,100] with baseline at x=0.
    """
    arr = np.array(triplets_by_x, dtype=float)  # (3 points, 3 rounds)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)

    m = np.insert(m, 0, baseline)  # prepend x=0 mean
    s = np.insert(s, 0, 0.0)       # no std for baseline
    return m, s

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
fig.subplots_adjust(left=0.08, right=0.84, bottom=0.16, top=0.88, wspace=0.30)

def plot_panel(ax, data, title, linestyle, hollow_markers):
    # baseline reference line
    ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.3, alpha=0.7)

    for name, trips in data.items():
        m, s = mean_std_with_baseline(trips, MRI_ONLY)
        ax.errorbar(
            x, m, yerr=s,
            linestyle=linestyle, linewidth=2.2,
            marker=markers[name], markersize=7,
            color=palette[name],
            markerfacecolor=('white' if hollow_markers else palette[name]),
            markeredgecolor=palette[name],
            capsize=3, elinewidth=1.4,
            label=name
        )

    ax.set_title(title, pad=8)
    ax.set_xticks([0, 20, 40, 100])
    ax.set_xticklabels(['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)'])
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)

plot_panel(axs[0], kidneys_central, 'Kidneys — Centralized (mean ± std)', '-', False)
plot_panel(axs[1], kidneys_fl,      'Kidneys — FL (mean ± std)',         ':', True)

# zoomed vs wide (tune if you want)
axs[0].set_ylim(0.60, 0.90)
axs[1].set_ylim(0.00, 0.95)

axs[0].set_ylabel('3D Dice score (Test MRI)')
axs[1].set_ylabel('3D Dice score (Test MRI)')

axs[0].legend(frameon=False, loc='lower left', ncol=2, fontsize=11)
axs[1].legend(frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=11)

fig.supxlabel('Number of CT cases', y=0.05)
plt.show()


# In[26]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# -----------------------------
# Kidneys — Test MRI
# -----------------------------
x_labels = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
pos = np.arange(len(x_labels))        # [0, 1, 2, 3] equally spaced
pos_train = pos[1:]                  # [1, 2, 3]
MRI_ONLY = 0.74

kidneys_central = {
    "non-GIN":   [[0.83, 0.82, 0.79], [0.81, 0.84, 0.84], [0.83, 0.87, 0.87]],
    "DSBN":      [[0.82, 0.86, 0.86], [0.87, 0.79, 0.81], [0.83, 0.87, 0.73]],
    "GIN":       [[0.86, 0.86, 0.84], [0.88, 0.86, 0.88], [0.88, 0.86, 0.88]],
    "FMAug":     [[0.85, 0.70, 0.80], [0.75, 0.84, 0.77], [0.76, 0.68, 0.76]],
    "raffeSDG":  [[0.70, 0.67, 0.78], [0.78, 0.76, 0.73], [0.61, 0.82, 0.70]],
}

kidneys_fl = {
    "non-GIN":   [[0.83,   0.7791, 0.8118], [0.7944, 0.7282, 0.7141], [0.7503, 0.6624, 0.7041]],
    "DSBN":      [[0.85,   0.82,   0.83  ], [0.89,   0.78,   0.83  ], [0.76,   0.63,   0.74  ]],
    "GIN":       [[0.8428, 0.8332, 0.8522], [0.851,  0.8671, 0.8557], [0.8047, 0.8509, 0.8425]],
    "FMAug":     [[0.7492, 0.6582, 0.7869], [0.1779, 0.1192, 0.33  ], [0.1038, 0.1673, 0.6806]],
    "raffeSDG":  [[0.7254, 0.6242, 0.5358], [0.0714, 0.0163, 0.2751], [0.0052, 0.2045, 0.264 ]],
}

palette = {
    "non-GIN":   "#1f77b4",
    "DSBN":      "#ff7f0e",
    "GIN":       "#2ca02c",
    "FMAug":     "#d62728",
    "raffeSDG":  "#9467bd",
}
markers = {"non-GIN":"o", "DSBN":"s", "GIN":"^", "FMAug":"d", "raffeSDG":"v"}

def mean_std(triplets_by_x):
    arr = np.array(triplets_by_x, dtype=float)  # (3 points, 3 rounds)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)                 # sample std
    return m, s

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=False)

# Extra top/bottom padding to avoid title/xlabel collisions
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.30)

def plot_panel(ax, data, title, linestyle, hollow_markers):
    # baseline line + baseline point
    baseline_line = ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    baseline_pt, = ax.plot([pos[0]], [MRI_ONLY], marker='o', color='k', markersize=6)

    handles = [baseline_pt]
    labels = [f'MRI-only ({MRI_ONLY:.2f})']

    for name, trips in data.items():
        m, s = mean_std(trips)                    # for 20/40/100
        m_full = np.concatenate([[MRI_ONLY], m])  # line starts at baseline

        line, = ax.plot(pos, m_full,
                        color=palette[name], linewidth=2.2, linestyle=linestyle)

        eb = ax.errorbar(
            pos_train, m, yerr=s,
            fmt=markers[name], linestyle='none',
            color=palette[name], markersize=7,
            markerfacecolor=('white' if hollow_markers else palette[name]),
            markeredgecolor=palette[name],
            capsize=3, elinewidth=1.4
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)  # more title padding
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels)
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)

    return handles, labels

# Plot both panels
h0, l0 = plot_panel(axs[0], kidneys_central, 'Kidneys — Centralized (mean ± std)', '-', False)
h1, l1 = plot_panel(axs[1], kidneys_fl,      'Kidneys — FL (mean ± std)',         ':', True)

# Axis limits
axs[0].set_ylim(0.68, 0.90)
axs[1].set_ylim(0.00, 0.95)

axs[0].set_ylabel('3D Dice score (Test MRI)')
axs[1].set_ylabel('3D Dice score (Test MRI)')

# -----------------------------
# One combined legend (outside, on the right)
# Keep names once; also indicate style meaning.
# -----------------------------
# Use unique labels (they are the same set for both panels)
seen = set()
handles, labels = [], []
for h, lab in zip(h0, l0):
    if lab not in seen:
        handles.append(h)
        labels.append(lab)
        seen.add(lab)

# Add two style explainer dummy lines (Centralized solid, FL dotted)
solid_proxy, = axs[0].plot([], [], color='k', linestyle='-', linewidth=2.2)
dot_proxy,   = axs[0].plot([], [], color='k', linestyle=':', linewidth=2.2)
handles += [solid_proxy, dot_proxy]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False, loc='upper left',
           bbox_to_anchor=(0.84, 0.88), fontsize=11)

# Single global x-label with extra separation from ticks
fig.supxlabel('Number of CT cases', y=0.02)

plt.show()
# plt.savefig('Kidneys_TestMRI_Central_vs_FL_one_legend.png', dpi=400, bbox_inches='tight')


# In[28]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# -----------------------------
# Gallbladder (GB) — Test MRI
# Same style as your latest kidneys figure:
# - lines start at baseline (x=0) using MRI_ONLY
# - evenly spaced x positions for more visual spacing
# - one combined legend outside (right)
# -----------------------------
x_labels = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
pos = np.arange(len(x_labels))        # [0,1,2,3]
pos_train = pos[1:]                  # [1,2,3]

MRI_ONLY = 0.16  # <-- set your real GB MRI-only baseline here (e.g., 0.74). Using 0.0 as placeholder.

gb_central = {
    "non-GIN":   [[0.20, 0.24, 0.20],   [0.23, 0.25, 0.15],   [0.28, 0.30, 0.21]],
    "DSBN":      [[0.084, 0.22, 0.44],  [0.0442, 0.0, 0.1259],[0.2316, 0.19, 0.15]],
    "GIN":       [[0.30, 0.36, 0.31],   [0.33, 0.40, 0.36],   [0.45, 0.44, 0.44]],
    "FMAug":     [[0.43, 0.0, 0.0],     [0.015, 0.12, 0.0],   [0.011, 0.03, 0.09]],
    "raffeSDG":  [[0.45, 0.17, 0.43],   [0.34, 0.25, 0.22],   [0.24, 0.47, 0.019]],
}

gb_fl = {
    "non-GIN":   [[0.2063, 0.2066, 0.2847], [0.3314, 0.2971, 0.2699], [0.2303, 0.0834, 0.2860]],
    "DSBN":      [[0.10,   0.18,   0.19  ], [0.095,  0.0935, 0.1037], [0.2417, 0.1057, 0.1316]],
    "GIN":       [[0.2510, 0.3245, 0.3361], [0.3777, 0.3620, 0.3947], [0.3776, 0.3888, 0.4442]],
    "FMAug":     [[0.0223, 0.33,   0.0136], [0.1309, 0.0799, 0.1857], [0.1395, 0.1380, 0.2688]],
    "raffeSDG":  [[0.2217, 0.1881, 0.2369], [0.1433, 0.1929, 0.1709], [0.1509, 0.0082, 0.0237]],
}

palette = {
    "non-GIN":   "#1f77b4",
    "DSBN":      "#ff7f0e",
    "GIN":       "#2ca02c",
    "FMAug":     "#d62728",
    "raffeSDG":  "#9467bd",
}
markers = {"non-GIN":"o", "DSBN":"s", "GIN":"^", "FMAug":"d", "raffeSDG":"v"}

def mean_std(triplets_by_x):
    arr = np.array(triplets_by_x, dtype=float)  # (3 x-points, 3 rounds)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)                 # sample std
    return m, s

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=False)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.30)

def plot_panel(ax, data, title, linestyle, hollow_markers):
    # Baseline line + point
    ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    baseline_pt, = ax.plot([pos[0]], [MRI_ONLY], marker='o', color='k', markersize=6)

    handles = [baseline_pt]
    labels = [f'MRI-only ({MRI_ONLY:.2f})']

    for name, trips in data.items():
        m, s = mean_std(trips)
        m_full = np.concatenate([[MRI_ONLY], m])  # line starts at baseline

        ax.plot(pos, m_full, color=palette[name], linewidth=2.2, linestyle=linestyle)

        eb = ax.errorbar(
            pos_train, m, yerr=s,
            fmt=markers[name], linestyle='none',
            color=palette[name], markersize=7,
            markerfacecolor=('white' if hollow_markers else palette[name]),
            markeredgecolor=palette[name],
            capsize=3, elinewidth=1.4,
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels)
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)
    return handles, labels

h0, l0 = plot_panel(axs[0], gb_central, 'Gallbladder — Centralized (mean ± std)', '-', False)
h1, l1 = plot_panel(axs[1], gb_fl,      'Gallbladder — FL (mean ± std)',         ':', True)

axs[0].set_ylabel('3D Dice score (Test MRI)')
axs[1].set_ylabel('3D Dice score (Test MRI)')

# Y limits: GB is low; keep readable but not too tight
axs[0].set_ylim(-0.02, 0.55)
axs[1].set_ylim(-0.02, 0.55)

# One combined legend outside (right)
seen = set()
handles, labels = [], []
for h, lab in zip(h0, l0):
    if lab not in seen:
        handles.append(h)
        labels.append(lab)
        seen.add(lab)

# Style explainer
solid_proxy, = axs[0].plot([], [], color='k', linestyle='-', linewidth=2.2)
dot_proxy,   = axs[0].plot([], [], color='k', linestyle=':', linewidth=2.2)
handles += [solid_proxy, dot_proxy]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False, loc='upper left',
           bbox_to_anchor=(0.84, 0.88), fontsize=11)

fig.supxlabel('Number of CT cases', y=0.02)
plt.show()

# plt.savefig('GB_TestMRI_Central_vs_FL.png', dpi=400, bbox_inches='tight')


# In[19]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# -----------------------------
# Gallbladder (GB) — Test MRI
# -----------------------------
MRI_ONLY = 0.16 
# Centralized (1:1, 1:2, 1:5 data)
gb_central = {
    "Without-Aug":   [[0.20, 0.24, 0.20],   [0.23, 0.25, 0.15],   [0.28, 0.30, 0.21]],
    "DSBN":      [[0.084, 0.22, 0.44],  [0.0442, 0.0, 0.1259],[0.2316, 0.19, 0.15]],
    "GIN":       [[0.30, 0.36, 0.31],   [0.33, 0.40, 0.36],   [0.45, 0.44, 0.44]],
    "FMAug":     [[0.43, 0.0, 0.0],     [0.015, 0.12, 0.0],   [0.011, 0.03, 0.09]],
    "raffeSDG":  [[0.45, 0.17, 0.43],   [0.34, 0.25, 0.22],   [0.24, 0.47, 0.019]],
    "ProgRanConv": [[0.3501, 0.2437, 0.2444], [0.2058, 0.171, 0.2384], [0.2705, 0.2148, 0.2658]],
    "GIN + Smooth": [[0.2451, 0.279, 0.2032], [0.2495, 0.3637, 0.3391], [0.3797, 0.3307, 0.3311]],
}

# Federated Learning (FL)
gb_fl = {
    "Without-Aug":   [[0.2063, 0.2066, 0.2847], [0.3314, 0.2971, 0.2699], [0.2303, 0.0834, 0.2860]],
    "DSBN":      [[0.10,   0.18,   0.19  ], [0.095,  0.0935, 0.1037], [0.2417, 0.1057, 0.1316]],
    "GIN":       [[0.2510, 0.3245, 0.3361], [0.3777, 0.3620, 0.3947], [0.3776, 0.3888, 0.4442]],
    "FMAug":     [[0.0223, 0.33,   0.0136], [0.1309, 0.0799, 0.1857], [0.1395, 0.1380, 0.2688]],
    "raffeSDG":  [[0.2217, 0.1881, 0.2369], [0.1433, 0.1929, 0.1709], [0.1509, 0.0082, 0.0237]],
    "ProgRanConv": [[0.2474, 0.2212, 0.2121], [0.2542, 0.2639, 0.288], [0.3132, 0.3327, 0.3459]],
    "GIN + Smooth": [[0.1887, 0.2211, 0.1666], [0.1447, 0.1898, 0.1675], [0.1878, 0.293, 0.2383]],
}

palette = {
    "Without-Aug":   "#1f77b4",
    "DSBN":      "#ff7f0e",
    "GIN":       "#2ca02c",
    "FMAug":     "#d62728",
    "raffeSDG":  "#9467bd",
    "ProgRanConv": "#8c564b",
    "GIN + Smooth": "#e377c2",
}

markers = {"Without-Aug":"o", "DSBN":"s", "GIN":"^", "FMAug":"d", "raffeSDG":"v", "ProgRanConv":"p", "GIN + Smooth":"X"}

# Function to calculate mean and std
def mean_std(triplets_by_x):
    arr = np.array(triplets_by_x, dtype=float)  # (3 x-points, 3 rounds)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)                 # sample std
    return m, s

# Plotting setup
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=False)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.30)

x_labels = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
pos = np.arange(len(x_labels))        # [0,1,2,3]
pos_train = pos[1:]                  # [1,2,3]

# Plot Panel Function
def plot_panel(ax, data, title, linestyle, hollow_markers):
    # Baseline line + point
    ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    baseline_pt, = ax.plot([pos[0]], [MRI_ONLY], marker='o', color='k', markersize=6)

    handles = [baseline_pt]
    labels = [f'MRI-only ({MRI_ONLY:.2f})']  # Update MRI_ONLY here

    for name, trips in data.items():
        m, s = mean_std(trips)
        m_full = np.concatenate([[MRI_ONLY], m])  # line starts at baseline

        ax.plot(pos, m_full, color=palette[name], linewidth=2.2, linestyle=linestyle)

        eb = ax.errorbar(
            pos_train, m, yerr=s,
            fmt=markers[name], linestyle='none',
            color=palette[name], markersize=7,
            markerfacecolor=('white' if hollow_markers else palette[name]),
            markeredgecolor=palette[name],
            capsize=3, elinewidth=1.4,
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels)
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)
    return handles, labels

h0, l0 = plot_panel(axs[0], gb_central, 'Gallbladder — Centralized (mean ± std)', '-', False)
h1, l1 = plot_panel(axs[1], gb_fl,      'Gallbladder — FL (mean ± std)',         ':', True)

axs[0].set_ylabel('3D Dice score (Test MRI)')
axs[1].set_ylabel('3D Dice score (Test MRI)')

# Y limits: GB is low; keep readable but not too tight
axs[0].set_ylim(-0.02, 0.55)
axs[1].set_ylim(-0.02, 0.55)

# One combined legend outside (right)
seen = set()
handles, labels = [], []
for h, lab in zip(h0, l0):
    if lab not in seen:
        handles.append(h)
        labels.append(lab)
        seen.add(lab)

# Style explainer
solid_proxy, = axs[0].plot([], [], color='k', linestyle='-', linewidth=2.2)
dot_proxy,   = axs[0].plot([], [], color='k', linestyle=':', linewidth=2.2)
handles += [solid_proxy, dot_proxy]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False, loc='upper left',
           bbox_to_anchor=(0.84, 0.88), fontsize=11)

fig.supxlabel('Number of CT cases', y=0.02)
plt.show()

# plt.savefig('GB_TestMRI_Central_vs_FL.png', dpi=400, bbox_inches='tight') 


# In[8]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# -----------------------------
# Gallbladder (GB) — Test MRI (GIN + Smooth REMOVED)
# -----------------------------
MRI_ONLY = 0.16 

# Centralized (1:1, 1:2, 1:5 data) - GIN + Smooth removed
gb_central = {
    "Without-Aug":   [[0.20, 0.24, 0.20],   [0.23, 0.25, 0.15],   [0.28, 0.30, 0.21]],
    "DSBN":          [[0.084, 0.22, 0.44],  [0.0442, 0.0, 0.1259],[0.2316, 0.19, 0.15]],
    "GIN":           [[0.30, 0.36, 0.31],   [0.33, 0.40, 0.36],   [0.45, 0.44, 0.44]],
    "FMAug":         [[0.43, 0.0, 0.0],     [0.015, 0.12, 0.0],   [0.011, 0.03, 0.09]],
    "raffeSDG":      [[0.45, 0.17, 0.43],   [0.34, 0.25, 0.22],   [0.24, 0.47, 0.019]],
    "ProgRanConv":   [[0.3501, 0.2437, 0.2444], [0.2058, 0.171, 0.2384], [0.2705, 0.2148, 0.2658]],
}

# Federated Learning (FL) - GIN + Smooth removed
gb_fl = {
    "Without-Aug":   [[0.2063, 0.2066, 0.2847], [0.3314, 0.2971, 0.2699], [0.2303, 0.0834, 0.2860]],
    "DSBN":          [[0.10,   0.18,   0.19  ], [0.095,  0.0935, 0.1037], [0.2417, 0.1057, 0.1316]],
    "GIN":           [[0.2510, 0.3245, 0.3361], [0.3777, 0.3620, 0.3947], [0.3776, 0.3888, 0.4442]],
    "FMAug":         [[0.0223, 0.33,   0.0136], [0.1309, 0.0799, 0.1857], [0.1395, 0.1380, 0.2688]],
    "raffeSDG":      [[0.2217, 0.1881, 0.2369], [0.1433, 0.1929, 0.1709], [0.1509, 0.0082, 0.0237]],
    "ProgRanConv":   [[0.2474, 0.2212, 0.2121], [0.2542, 0.2639, 0.288], [0.3132, 0.3327, 0.3459]],
}

palette = {
    "Without-Aug":   "#1f77b4",
    "DSBN":          "#ff7f0e",
    "GIN":           "#2ca02c",
    "FMAug":         "#d62728",
    "raffeSDG":      "#9467bd",
    "ProgRanConv":   "#8c564b",
}

markers = {
    "Without-Aug": "o", 
    "DSBN": "s", 
    "GIN": "^", 
    "FMAug": "d", 
    "raffeSDG": "v", 
    "ProgRanConv": "p"
}

# Function to calculate mean and std
def mean_std(triplets_by_x):
    arr = np.array(triplets_by_x, dtype=float)  # (3 x-points, 3 rounds)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)                 # sample std
    return m, s

# Plotting setup
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=False)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.30)

x_labels = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
pos = np.arange(len(x_labels))        # [0,1,2,3]
pos_train = pos[1:]                  # [1,2,3]

# Plot Panel Function
def plot_panel(ax, data, title, linestyle, hollow_markers):
    # Baseline line + point
    ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    baseline_pt, = ax.plot([pos[0]], [MRI_ONLY], marker='o', color='k', markersize=6)

    handles = [baseline_pt]
    labels = [f'MRI-only ({MRI_ONLY:.2f})']

    for name, trips in data.items():
        m, s = mean_std(trips)
        m_full = np.concatenate([[MRI_ONLY], m])  # line starts at baseline

        ax.plot(pos, m_full, color=palette[name], linewidth=2.2, linestyle=linestyle)

        eb = ax.errorbar(
            pos_train, m, yerr=s,
            fmt=markers[name], linestyle='none',
            color=palette[name], markersize=7,
            markerfacecolor=('white' if hollow_markers else palette[name]),
            markeredgecolor=palette[name],
            capsize=3, elinewidth=1.4,
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels)
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)
    return handles, labels

h0, l0 = plot_panel(axs[0], gb_central, 'Gallbladder — Centralized (mean ± std)', '-', False)
h1, l1 = plot_panel(axs[1], gb_fl,      'Gallbladder — FL (mean ± std)',         ':', True)

axs[0].set_ylabel('3D Dice score (Test MRI)')
axs[1].set_ylabel('3D Dice score (Test MRI)')

# Y limits: GB is low; keep readable but not too tight
axs[0].set_ylim(-0.02, 0.55)
axs[1].set_ylim(-0.02, 0.55)

# One combined legend outside (right)
seen = set()
handles, labels = [], []
for h, lab in zip(h0, l0):
    if lab not in seen:
        handles.append(h)
        labels.append(lab)
        seen.add(lab)

# Style explainer
solid_proxy, = axs[0].plot([], [], color='k', linestyle='-', linewidth=2.2)
dot_proxy,   = axs[0].plot([], [], color='k', linestyle=':', linewidth=2.2)
handles += [solid_proxy, dot_proxy]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False, loc='upper left',
           bbox_to_anchor=(0.84, 0.88), fontsize=11)

fig.supxlabel('Number of CT cases', y=0.02)
plt.show()

# plt.savefig('GB_TestMRI_Central_vs_FL.png', dpi=400, bbox_inches='tight')


# In[26]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# -----------------------------
# Kidneys (Kidneys) — Test MRI
# -----------------------------
MRI_ONLY = 0.74
# Centralized (1:1, 1:2, 1:5 data)
kidney_central = {
    "Without-Aug":   [[0.83, 0.82, 0.79],   [0.81, 0.84, 0.84],   [0.83, 0.87, 0.87]],
    "DSBN":      [[0.82, 0.86, 0.86],  [0.87, 0.79, 0.81], [0.83, 0.87, 0.73]],
    "GIN":       [[0.86, 0.86, 0.84],   [0.88, 0.86, 0.88],   [0.88, 0.86, 0.88]],
    "FMAug":     [[0.85, 0.7, 0.8],     [0.75, 0.84, 0.77],   [0.76, 0.68, 0.76]],
    "raffeSDG":  [[0.7, 0.67, 0.78],    [0.78, 0.76, 0.73],   [0.61, 0.82, 0.7]],
    "ProgRandConv": [[0.691, 0.676, 0.6892], [0.779, 0.7631, 0.8085], [0.8068, 0.7496, 0.7597]],
    "GIN + Smooth": [[0.7578, 0.799, 0.7564], [0.7697, 0.8211, 0.8286], [0.8062, 0.8297, 0.7078]],
}

# Federated Learning (FL)
kidney_fl = {
    "Without-Aug":   [[0.83, 0.7791, 0.8118], [0.7944, 0.7282, 0.7141], [0.7503, 0.6624, 0.7041]],
    "DSBN":      [[0.85, 0.82, 0.83],    [0.89, 0.78, 0.83],    [0.76, 0.63, 0.74]],
    "GIN":       [[0.8428, 0.8332, 0.8522], [0.851, 0.8671, 0.8557], [0.8047, 0.8509, 0.8425]],
    "FMAug":     [[0.7492, 0.6582, 0.7869], [0.1779, 0.1192, 0.33], [0.1038, 0.1673, 0.6806]],
    "raffeSDG":  [[0.7254, 0.6242, 0.5358], [0.0714, 0.0163, 0.2751], [0.0052, 0.2045, 0.264]],
    "ProgRandConv": [[0.8054, 0.7252, 0.7783], [0.7915, 0.6942, 0.7334], [0.7935, 0.7809, 0.7274]],
    "GIN + Smooth": [[0.6262, 0.6267, 0.5947], [0.605, 0.646, 0.6069], [0.6712, 0.7428, 0.7252]],
}

# Color palette for different models
palette = {
    "Without-Aug":   "#1f77b4",
    "DSBN":      "#ff7f0e",
    "GIN":       "#2ca02c",
    "FMAug":     "#d62728",
    "raffeSDG":  "#9467bd",
    "ProgRandConv": "#8c564b",
    "GIN + Smooth": "#e377c2",
}

# Marker styles for different models
markers = {"Without-Aug":"o", "DSBN":"s", "GIN":"^", "FMAug":"d", "raffeSDG":"v", "ProgRandConv":"p", "GIN + Smooth":"X"}

# Function to calculate mean and standard deviation for the data
def mean_std(triplets_by_x):
    arr = np.array(triplets_by_x, dtype=float)  # (3 x-points, 3 rounds)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)                 # sample std
    return m, s

# Plotting setup
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=False)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.30)

x_labels = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
pos = np.arange(len(x_labels))        # [0,1,2,3]
pos_train = pos[1:]                  # [1,2,3]

# Plot Panel Function
def plot_panel(ax, data, title, linestyle, hollow_markers):
    # Baseline line + point
    ax.axhline(MRI_ONLY, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    baseline_pt, = ax.plot([pos[0]], [MRI_ONLY], marker='o', color='k', markersize=6)

    handles = [baseline_pt]
    labels = [f'MRI-only ({MRI_ONLY:.2f})']  # Update MRI_ONLY here

    for name, trips in data.items():
        m, s = mean_std(trips)
        m_full = np.concatenate([[MRI_ONLY], m])  # line starts at baseline

        ax.plot(pos, m_full, color=palette[name], linewidth=2.2, linestyle=linestyle)

        eb = ax.errorbar(
            pos_train, m, yerr=s,
            fmt=markers[name], linestyle='none',
            color=palette[name], markersize=7,
            markerfacecolor=('white' if hollow_markers else palette[name]),
            markeredgecolor=palette[name],
            capsize=3, elinewidth=1.4,
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(x_labels)
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)

    # Set y-axis limits according to the kidneys data range dynamically
    all_data = [triplet for trips in data.values() for triplet in trips]
    min_val, max_val = np.min(all_data), np.max(all_data)
    ax.set_ylim(min(0.0, min_val - 0.05), max(0.6, max_val + 0.05))  # Set appropriate margin

    return handles, labels

# Plot the panels for Centralized and FL models
h0, l0 = plot_panel(axs[0], kidney_central, 'Kidneys — Centralized (mean ± std)', '-', False)
h1, l1 = plot_panel(axs[1], kidney_fl,      'Kidneys — FL (mean ± std)',         ':', True)

# Set Y-axis label
axs[0].set_ylabel('3D Dice score (Test MRI)')
axs[1].set_ylabel('3D Dice score (Test MRI)')

# One combined legend outside (right)
seen = set()
handles, labels = [], []
for h, lab in zip(h0, l0):
    if lab not in seen:
        handles.append(h)
        labels.append(lab)
        seen.add(lab)

# Style explainer
solid_proxy, = axs[0].plot([], [], color='k', linestyle='-', linewidth=2.2)
dot_proxy,   = axs[0].plot([], [], color='k', linestyle=':', linewidth=2.2)
handles += [solid_proxy, dot_proxy]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False, loc='upper left',
           bbox_to_anchor=(0.84, 0.88), fontsize=11)

fig.supxlabel('Number of CT cases', y=0.02)

# Show the plot
plt.show()

# Uncomment the next line to save the plot if needed:
# plt.savefig


# In[33]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =============================================================================
# Kidneys — Test MRI (GIN + Smooth REMOVED)
# =============================================================================

ORGAN_NAME = "Kidneys"
MRI_ONLY = 0.74

# -----------------------------
# Centralized results
# -----------------------------
kidney_central = {
    "Without-Aug": [[0.83, 0.82, 0.79], [0.81, 0.84, 0.84], [0.83, 0.87, 0.87]],
    "DSBN": [[0.82, 0.86, 0.86], [0.87, 0.79, 0.81], [0.83, 0.87, 0.73]],
    "GIN": [[0.86, 0.86, 0.84], [0.88, 0.86, 0.88], [0.88, 0.86, 0.88]],
    "FMAug": [[0.85, 0.70, 0.80], [0.75, 0.84, 0.77], [0.76, 0.68, 0.76]],
    "raffeSDG": [[0.70, 0.67, 0.78], [0.78, 0.76, 0.73], [0.61, 0.82, 0.70]],
    "ProgRandConv": [
        [0.691, 0.676, 0.6892],
        [0.779, 0.7631, 0.8085],
        [0.8068, 0.7496, 0.7597],
    ],
}

# -----------------------------
# Federated Learning results
# -----------------------------
kidney_fl = {
    "Without-Aug": [[0.83, 0.7791, 0.8118], [0.7944, 0.7282, 0.7141], [0.7503, 0.6624, 0.7041]],
    "DSBN": [[0.85, 0.82, 0.83], [0.89, 0.78, 0.83], [0.76, 0.63, 0.74]],
    "GIN": [[0.8428, 0.8332, 0.8522], [0.851, 0.8671, 0.8557], [0.8047, 0.8509, 0.8425]],
    "FMAug": [[0.7492, 0.6582, 0.7869], [0.1779, 0.1192, 0.33], [0.1038, 0.1673, 0.6806]],
    "raffeSDG": [[0.7254, 0.6242, 0.5358], [0.0714, 0.0163, 0.2751], [0.0052, 0.2045, 0.264]],
    "ProgRandConv": [[0.8054, 0.7252, 0.7783], [0.7915, 0.6942, 0.7334], [0.7935, 0.7809, 0.7274]],
}

# =============================================================================
# CONFIGURATION
# =============================================================================

PALETTE = {
    "Without-Aug": "#1f77b4",
    "DSBN": "#ff7f0e",
    "GIN": "#2ca02c",
    "FMAug": "#d62728",
    "raffeSDG": "#9467bd",
    "ProgRandConv": "#8c564b",
}

MARKERS = {
    "Without-Aug": "o",
    "DSBN": "s",
    "GIN": "^",
    "FMAug": "d",
    "raffeSDG": "v",
    "ProgRandConv": "p",
}

X_LABELS = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
Y_TICKS = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

# =============================================================================
# HELPERS
# =============================================================================

def mean_std(triplets):
    arr = np.array(triplets, dtype=float)
    return arr.mean(axis=1), arr.std(axis=1, ddof=1)

def transform_y(y):
    if y <= 0.30:
        return y / 0.30
    elif y <= 0.60:
        return 1 + (y - 0.30) / 0.30
    else:
        return 2 + (y - 0.60) / 0.05

def compute_visual_yrange(data_dicts, baseline):
    vals = [baseline]
    for data in data_dicts:
        for trips in data.values():
            vals.extend(np.array(trips).flatten())
    ymin = transform_y(min(vals)) - 0.15
    ymax = transform_y(max(vals)) + 0.15
    return ymin, ymax

def plot_panel(ax, data, title, linestyle, hollow, yrange):

    pos = np.arange(len(X_LABELS))
    pos_train = pos[1:]

    base_v = transform_y(MRI_ONLY)
    ax.axhline(base_v, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    base_pt, = ax.plot([pos[0]], [base_v], 'ko', markersize=6)

    handles = [base_pt]
    labels = [f"MRI-only ({MRI_ONLY:.2f})"]

    for name, trips in data.items():
        m, s = mean_std(trips)
        mv = [transform_y(v) for v in m]
        mv_full = [base_v] + mv

        lo = [transform_y(m[i]) - transform_y(max(0.0, m[i] - s[i])) for i in range(3)]
        hi = [transform_y(min(0.95, m[i] + s[i])) - transform_y(m[i]) for i in range(3)]

        ax.plot(pos, mv_full, color=PALETTE[name], linestyle=linestyle, linewidth=2.2)

        eb = ax.errorbar(
            pos_train, mv, yerr=[lo, hi],
            fmt=MARKERS[name], color=PALETTE[name],
            markerfacecolor='white' if hollow else PALETTE[name],
            markeredgecolor=PALETTE[name],
            markersize=7, capsize=3, elinewidth=1.4
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(X_LABELS)
    ax.set_ylim(*yrange)

    valid_ticks = [y for y in Y_TICKS if yrange[0] <= transform_y(y) <= yrange[1]]
    ax.set_yticks([transform_y(y) for y in valid_ticks])
    ax.set_yticklabels([f"{y:.2f}" for y in valid_ticks])

    ax.grid(alpha=0.25)
    return handles, labels

# =============================================================================
# MAIN
# =============================================================================

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

yrange = compute_visual_yrange([kidney_central, kidney_fl], MRI_ONLY)

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.15)

h0, l0 = plot_panel(axs[0], kidney_central, "Kidneys — Centralized (mean ± std)", "-", False, yrange)
h1, l1 = plot_panel(axs[1], kidney_fl,      "Kidneys — FL (mean ± std)",         ":", True,  yrange)

axs[0].set_ylabel("3D Dice score (Test MRI)")
fig.supxlabel("Number of CT cases", y=0.02)

handles, labels = [], []
for h, l in zip(h0 + h1, l0 + l1):
    if l not in labels:
        handles.append(h)
        labels.append(l)

solid, = axs[0].plot([], [], 'k-', linewidth=2.2)
dotted, = axs[0].plot([], [], 'k:', linewidth=2.2)
handles += [solid, dotted]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False,
           bbox_to_anchor=(0.84, 0.88), loc='upper left', fontsize=11)

plt.show()


# In[32]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =============================================================================
# Liver — Test MRI (GIN + Smooth REMOVED)
# =============================================================================

ORGAN_NAME = "Liver"
MRI_ONLY = 0.8511

# Centralized results
# Format: [[ratio 1:1], [ratio 1:2], [ratio 1:5]]
# Each ratio has 3 experimental runs [Round1, Round2, Round3]

liver_central = {
    "Without-Aug":     [[0.83, 0.86, 0.86],       [0.87, 0.84, 0.85],       [0.9, 0.88, 0.89]],
    "DSBN":            [[0.88, 0.9, 0.88],        [0.9, 0.91, 0.87],        [0.92, 0.88, 0.91]],
    "GIN":            [[0.84, 0.84, 0.85],       [0.84, 0.85, 0.85],       [0.87, 0.83, 0.87]],
    "FMAug":          [[0.76, 0.78, 0.71],       [0.85, 0.66, 0.83],       [0.41, 0.44, 0.73]],
    "raffeSDG":        [[0.77, 0.37, 0.88],       [0.69, 0.6, 0.88],        [0.66, 0.81, 0.74]],
    "ProgRandConv":   [[0.7332, 0.7, 0.7828],    [0.7701, 0.75, 0.7609],   [0.8202, 0.731, 0.7081]],
}

# Federated Learning (FL) results
liver_fl = {
    "Without-Aug":    [[0.84, 0.85, 0.85],       [0.83, 0.85, 0.86],       [0.7, 0.67, 0.8]],
    "DSBN":           [[0.86, 0.89, 0.89],       [0.89, 0.71, 0.83],       [0.87, 0.46, 0.7]],
    "GIN":            [[0.86, 0.84, 0.84],       [0.77, 0.84, 0.81],       [0.76, 0.78, 0.77]],
    "FMAug":           [[0.69, 0.64, 0.7],        [0.5132, 0.4644, 0.5769], [0.637, 0.5468, 0.6341]],
    "raffeSDG":       [[0.5, 0.75, 0.55],        [0.4766, 0.5037, 0.35],   [0.4864, 0.5353, 0.4179]],
    "ProgRandConv":   [[0.7623, 0.8421, 0.7526], [0.6005, 0.6161, 0.5976], [0.5122, 0.5601, 0.5353]],
}

# =============================================================================
# CONFIGURATION
# =============================================================================

# Color palette for methods
PALETTE = {
    "Without-Aug":     "#1f77b4",
    "DSBN":           "#ff7f0e",
    "GIN":            "#2ca02c",
    "FMAug":           "#d62728",
    "raffeSDG":       "#9467bd",
    "ProgRandConv":    "#8c564b",
}

# Marker styles for methods
MARKERS = {
    "Without-Aug":  "o", 
    "DSBN":  "s", 
    "GIN": "^", 
    "FMAug": "d", 
    "raffeSDG":  "v", 
    "ProgRandConv": "p"
}

# X-axis labels
X_LABELS = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']

# Y-axis configuration (non-linear)
Y_TICKS = [0.0, 0.3, 0.6, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
Y_POSITIONS = [0, 1, 2, 3, 4, 5, 6, 7, 8]


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def mean_std(triplets_by_x):
    """Calculate mean and standard deviation across experimental runs."""
    arr = np.array(triplets_by_x, dtype=float)  # (3 ratios, 3 runs)
    m = arr.mean(axis=1)
    s = arr.std(axis=1, ddof=1)  # sample std
    return m, s


def transform_y(y_val):
    """
    Non-linear y-axis transformation.  
    Compresses 0-0.6 range, expands 0.6-0.9 range for better visualization.
    """
    if y_val <= 0.3:
        return y_val / 0.3  # 0-0.3 maps to 0-1
    elif y_val <= 0.6:
        return 1 + (y_val - 0.3) / 0.3  # 0.3-0.6 maps to 1-2
    else: 
        return 2 + (y_val - 0.6) / 0.05  # 0.6-0.9 maps to 2-8


def plot_panel(ax, data, title, linestyle, hollow_markers, baseline):
    """
    Plot a single panel (Centralized or FL).

    Args:
        ax:  matplotlib axis
        data: dict of method results
        title: panel title
        linestyle: '-' for solid, ': ' for dotted
        hollow_markers: True for hollow, False for filled
        baseline: MRI-only baseline value

    Returns:
        handles, labels for legend
    """
    pos = np.arange(len(X_LABELS))  # [0, 1, 2, 3]
    pos_train = pos[1:]  # [1, 2, 3] - positions with CT data

    # Plot baseline
    baseline_visual = transform_y(baseline)
    ax.axhline(baseline_visual, color='k', linestyle='--', linewidth=1. 3, alpha=0.7)
    baseline_pt, = ax.plot([pos[0]], [baseline_visual], marker='o', color='k', markersize=6)

    handles = [baseline_pt]
    labels = [f'MRI-only ({baseline:. 2f})']

    # Plot each method
    for name, trips in data.items():
        m, s = mean_std(trips)

        # Transform mean values
        m_visual = [transform_y(val) for val in m]
        m_full_visual = [baseline_visual] + m_visual

        # Transform error bars
        s_lower = [transform_y(m[i]) - transform_y(max(0, m[i] - s[i])) for i in range(len(m))]
        s_upper = [transform_y(min(0. 95, m[i] + s[i])) - transform_y(m[i]) for i in range(len(m))]

        # Plot line
        ax.plot(pos, m_full_visual, color=PALETTE[name], linewidth=2.2, linestyle=linestyle)

        # Plot error bars
        eb = ax.errorbar(
            pos_train, m_visual, yerr=[s_lower, s_upper],
            fmt=MARKERS[name], linestyle='none',
            color=PALETTE[name], markersize=7,
            markerfacecolor=('white' if hollow_markers else PALETTE[name]),
            markeredgecolor=PALETTE[name],
            capsize=3, elinewidth=1.4,
        )

        handles.append(eb)
        labels.append(name)

    # Configure axis
    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(X_LABELS)
    ax.tick_params(axis='x', pad=6)
    ax.grid(alpha=0.25)
    ax.set_ylim(-0.2, 8.5)
    ax.set_yticks(Y_POSITIONS)
    ax.set_yticklabels([f'{y:.2f}' for y in Y_TICKS])

    return handles, labels


# =============================================================================
# MAIN:  Create plot for Liver (Centralized vs FL - two panels)
# =============================================================================

# Setup
plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

fig, axs = plt.subplots(1, 2, figsize=(13. 2, 5.0), sharey=True)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.15)

# Plot both panels
h0, l0 = plot_panel(axs[0], liver_central, f'{ORGAN_NAME} — Centralized (mean ± std)', '-', False, MRI_ONLY)
h1, l1 = plot_panel(axs[1], liver_fl, f'{ORGAN_NAME} — FL (mean ± std)', ':', True, MRI_ONLY)

# Y-axis label
axs[0].set_ylabel('3D Dice score (Test MRI)')

# Combined legend
seen = set()
handles, labels = [], []
for h, lab in zip(h0, l0):
    if lab not in seen:
        handles.append(h)
        labels.append(lab)
        seen.add(lab)

# Style explainer
solid_proxy, = axs[0].plot([], [], color='k', linestyle='-', linewidth=2. 2)
dot_proxy, = axs[0].plot([], [], color='k', linestyle=':', linewidth=2.2)
handles += [solid_proxy, dot_proxy]
labels += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False, loc='upper left',
           bbox_to_anchor=(0.84, 0.88), fontsize=11)

fig.supxlabel('Number of CT cases', y=0.02)

plt.show()

# Uncomment to save: 
# plt.savefig('Liver_TestMRI_Central_vs_FL.png', dpi=400, bbox_inches='tight')


# In[31]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =============================================================================
# Liver — Test MRI (GIN + Smooth REMOVED)
# =============================================================================

ORGAN_NAME = "Liver"
MRI_ONLY = 0.8511

# -----------------------------
# Centralized results
# -----------------------------
liver_central = {
    "Without-Aug":   [[0.83, 0.86, 0.86], [0.87, 0.84, 0.85], [0.90, 0.88, 0.89]],
    "DSBN":          [[0.88, 0.90, 0.88], [0.90, 0.91, 0.87], [0.92, 0.88, 0.91]],
    "GIN":           [[0.84, 0.84, 0.85], [0.84, 0.85, 0.85], [0.87, 0.83, 0.87]],
    "FMAug":         [[0.76, 0.78, 0.71], [0.85, 0.66, 0.83], [0.41, 0.44, 0.73]],
    "raffeSDG":      [[0.77, 0.37, 0.88], [0.69, 0.60, 0.88], [0.66, 0.81, 0.74]],
    "ProgRandConv":  [
        [0.7332, 0.70, 0.7828],
        [0.7701, 0.75, 0.7609],
        [0.8202, 0.731, 0.7081],
    ],
}

# -----------------------------
# Federated Learning results
# -----------------------------
liver_fl = {
    "Without-Aug":   [[0.84, 0.85, 0.85], [0.83, 0.85, 0.86], [0.70, 0.67, 0.80]],
    "DSBN":          [[0.86, 0.89, 0.89], [0.89, 0.71, 0.83], [0.87, 0.46, 0.70]],
    "GIN":           [[0.86, 0.84, 0.84], [0.77, 0.84, 0.81], [0.76, 0.78, 0.77]],
    "FMAug":         [[0.69, 0.64, 0.70], [0.5132, 0.4644, 0.5769], [0.637, 0.5468, 0.6341]],
    "raffeSDG":      [[0.50, 0.75, 0.55], [0.4766, 0.5037, 0.35], [0.4864, 0.5353, 0.4179]],
    "ProgRandConv":  [
        [0.7623, 0.8421, 0.7526],
        [0.6005, 0.6161, 0.5976],
        [0.5122, 0.5601, 0.5353],
    ],
}

# =============================================================================
# CONFIGURATION
# =============================================================================

PALETTE = {
    "Without-Aug": "#1f77b4",
    "DSBN": "#ff7f0e",
    "GIN": "#2ca02c",
    "FMAug": "#d62728",
    "raffeSDG": "#9467bd",
    "ProgRandConv": "#8c564b",
}

MARKERS = {
    "Without-Aug": "o",
    "DSBN": "s",
    "GIN": "^",
    "FMAug": "d",
    "raffeSDG": "v",
    "ProgRandConv": "p",
}

X_LABELS = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
Y_TICKS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

# =============================================================================
# HELPERS
# =============================================================================

def mean_std(triplets):
    arr = np.array(triplets, dtype=float)
    return arr.mean(axis=1), arr.std(axis=1, ddof=1)

def transform_y(y):
    if y <= 0.30:
        return y / 0.30
    elif y <= 0.60:
        return 1 + (y - 0.30) / 0.30
    else:
        return 2 + (y - 0.60) / 0.05

def compute_visual_yrange(data_dicts, baseline):
    vals = [baseline]
    for data in data_dicts:
        for trips in data.values():
            vals.extend(np.array(trips).flatten())
    ymin = transform_y(min(vals)) - 0.15
    ymax = transform_y(max(vals)) + 0.15
    return ymin, ymax

def plot_panel(ax, data, title, linestyle, hollow, yrange):

    pos = np.arange(len(X_LABELS))
    pos_train = pos[1:]

    base_v = transform_y(MRI_ONLY)
    ax.axhline(base_v, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    base_pt, = ax.plot([pos[0]], [base_v], 'ko', markersize=6)

    handles = [base_pt]
    labels = [f"MRI-only ({MRI_ONLY:.2f})"]

    for name, trips in data.items():
        m, s = mean_std(trips)
        mv = [transform_y(v) for v in m]
        mv_full = [base_v] + mv

        lo = [transform_y(m[i]) - transform_y(max(0.0, m[i] - s[i])) for i in range(3)]
        hi = [transform_y(min(0.95, m[i] + s[i])) - transform_y(m[i]) for i in range(3)]

        ax.plot(pos, mv_full, color=PALETTE[name], linestyle=linestyle, linewidth=2.2)

        eb = ax.errorbar(
            pos_train, mv, yerr=[lo, hi],
            fmt=MARKERS[name], color=PALETTE[name],
            markerfacecolor='white' if hollow else PALETTE[name],
            markeredgecolor=PALETTE[name],
            markersize=7, capsize=3, elinewidth=1.4
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(X_LABELS)
    ax.set_ylim(*yrange)

    valid_ticks = [y for y in Y_TICKS if yrange[0] <= transform_y(y) <= yrange[1]]
    ax.set_yticks([transform_y(y) for y in valid_ticks])
    ax.set_yticklabels([f"{y:.2f}" for y in valid_ticks])

    ax.grid(alpha=0.25)
    return handles, labels

# =============================================================================
# MAIN
# =============================================================================

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

yrange = compute_visual_yrange([liver_central, liver_fl], MRI_ONLY)

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.15)

h0, l0 = plot_panel(axs[0], liver_central, "Liver — Centralized (mean ± std)", "-", False, yrange)
h1, l1 = plot_panel(axs[1], liver_fl,      "Liver — FL (mean ± std)",         ":", True,  yrange)

axs[0].set_ylabel("3D Dice score (Test MRI)")
fig.supxlabel("Number of CT cases", y=0.02)

handles, labels = [], []
for h, l in zip(h0 + h1, l0 + l1):
    if l not in labels:
        handles.append(h)
        labels.append(l)

solid, = axs[0].plot([], [], 'k-', linewidth=2.2)
dotted, = axs[0].plot([], [], 'k:', linewidth=2.2)
handles += [solid, dotted]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False,
           bbox_to_anchor=(0.84, 0.88), loc='upper left', fontsize=11)

plt.show()


# In[28]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =============================================================================
# Pancreas — Test MRI
# =============================================================================

ORGAN_NAME = "Pancreas"
MRI_ONLY = 0.073

# -----------------------------
# Centralized results
# -----------------------------
panc_central = {
    "non-GIN": [
        [0.21, 0.13, 0.22],
        [0.28, 0.25, 0.29],
        [0.13, 0.24, 0.29],
    ],
    "DSBN": [
        [0.20, 0.12, 0.19],
        [0.05, 0.11, 0.15],
        [0.15, 0.22, 0.061],
    ],
    "GIN": [
        [0.30, 0.29, 0.28],
        [0.28, 0.37, 0.34],
        [0.43, 0.45, 0.46],
    ],
    "FMAug": [
        [0.001, 0.0, 0.006],
        [0.0, 0.0, 0.091],
        [0.031, 0.011, 0.038],
    ],
    "raffeSDG": [
        [0.16, 0.008, 0.14],
        [0.02, 0.12, 0.0],
        [0.15, 0.11, 0.086],
    ],
    "ProgRandConv": [
        [0.141, 0.1596, 0.2642],
        [0.1927, 0.1398, 0.26],
        [0.1026, 0.3217, 0.2276],
    ],
}

# -----------------------------
# Federated Learning results
# -----------------------------
panc_fl = {
    "non-GIN": [
        [0.22, 0.22, 0.13],
        [0.20, 0.12, 0.25],
        [0.08, 0.16, 0.03],
    ],
    "DSBN": [
        [0.0368, 0.017, 0.0089],
        [0.0567, 0.0, 0.0],
        [0.074, 0.019, 0.0002],
    ],
    "GIN": [
        [0.33, 0.31, 0.29],
        [0.35, 0.32, 0.36],
        [0.41, 0.47, 0.43],
    ],
    "FMAug": [
        [0.0, 0.02, 0.0024],
        [0.0, 0.0003, 0.005],
        [0.0113, 0.1108, 0.1399],
    ],
    "raffeSDG": [
        [0.0583, 0.27, 0.1511],
        [0.1163, 0.1816, 0.1351],
        [0.0126, 0.0785, 0.1394],
    ],
    "ProgRandConv": [
        [0.2439, 0.3133, 0.3269],
        [0.1233, 0.2055, 0.2191],
        [0.1846, 0.1917, 0.1351],
    ],
}

# =============================================================================
# CONFIGURATION
# =============================================================================

PALETTE = {
    "non-GIN": "#1f77b4",
    "DSBN": "#ff7f0e",
    "GIN": "#2ca02c",
    "FMAug": "#d62728",
    "raffeSDG": "#9467bd",
    "ProgRandConv": "#8c564b",
}

MARKERS = {
    "non-GIN": "o",
    "DSBN": "s",
    "GIN": "^",
    "FMAug": "d",
    "raffeSDG": "v",
    "ProgRandConv": "p",
}

X_LABELS = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']
Y_TICKS = [0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]

# =============================================================================
# HELPERS
# =============================================================================

def mean_std(triplets):
    arr = np.array(triplets, dtype=float)
    return arr.mean(axis=1), arr.std(axis=1, ddof=1)

def transform_y(y):
    if y <= 0.10:
        return y / 0.10
    elif y <= 0.30:
        return 1 + (y - 0.10) / 0.20
    else:
        return 2 + (y - 0.30) / 0.10

def compute_visual_yrange(data_dicts, baseline):
    vals = [baseline]
    for data in data_dicts:
        for trips in data.values():
            vals.extend(np.array(trips).flatten())
    ymin = transform_y(min(vals)) - 0.15
    ymax = transform_y(max(vals)) + 0.15
    return ymin, ymax

def plot_panel(ax, data, title, linestyle, hollow, yrange):

    pos = np.arange(len(X_LABELS))
    pos_train = pos[1:]

    base_v = transform_y(MRI_ONLY)
    ax.axhline(base_v, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    base_pt, = ax.plot([pos[0]], [base_v], 'ko', markersize=6)

    handles = [base_pt]
    labels = [f"MRI-only ({MRI_ONLY:.3f})"]

    for name, trips in data.items():
        m, s = mean_std(trips)

        mv = [transform_y(v) for v in m]
        mv_full = [base_v] + mv

        lo = [transform_y(m[i]) - transform_y(max(0.0, m[i] - s[i])) for i in range(3)]
        hi = [transform_y(min(0.6, m[i] + s[i])) - transform_y(m[i]) for i in range(3)]

        ax.plot(pos, mv_full, color=PALETTE[name], linestyle=linestyle, linewidth=2.2)

        eb = ax.errorbar(
            pos_train, mv, yerr=[lo, hi],
            fmt=MARKERS[name], color=PALETTE[name],
            markerfacecolor='white' if hollow else PALETTE[name],
            markeredgecolor=PALETTE[name],
            markersize=7, capsize=3, elinewidth=1.4
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(X_LABELS)
    ax.set_ylim(*yrange)

    valid_ticks = [y for y in Y_TICKS if yrange[0] <= transform_y(y) <= yrange[1]]
    ax.set_yticks([transform_y(y) for y in valid_ticks])
    ax.set_yticklabels([f"{y:.2f}" for y in valid_ticks])

    ax.grid(alpha=0.25)
    return handles, labels

# =============================================================================
# MAIN
# =============================================================================

plt.style.use('seaborn-v0_8-whitegrid')
mpl.rcParams['font.size'] = 13

yrange = compute_visual_yrange([panc_central, panc_fl], MRI_ONLY)

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.15)

h0, l0 = plot_panel(axs[0], panc_central, "Pancreas — Centralized (mean ± std)", "-", False, yrange)
h1, l1 = plot_panel(axs[1], panc_fl,      "Pancreas — FL (mean ± std)",         ":", True,  yrange)

axs[0].set_ylabel("3D Dice score (Test MRI)")
fig.supxlabel("Number of CT cases", y=0.02)

handles, labels = [], []
for h, l in zip(h0 + h1, l0 + l1):
    if l not in labels:
        handles.append(h)
        labels.append(l)

solid, = axs[0].plot([], [], 'k-', linewidth=2.2)
dotted, = axs[0].plot([], [], 'k:', linewidth=2.2)
handles += [solid, dotted]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False,
           bbox_to_anchor=(0.84, 0.88), loc='upper left', fontsize=11)

plt.show()


# In[27]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =============================================================================
# Spleen — Test MRI
# =============================================================================

ORGAN_NAME = "Spleen"
MRI_ONLY = 0.66

# -----------------------------
# Centralized results
# -----------------------------
spleen_central = {
    "non-GIN": [
        [0.72, 0.76, 0.74],
        [0.67, 0.72, 0.76],
        [0.63, 0.74, 0.67],
    ],
    "DSBN": [
        [0.73, 0.73, 0.68],
        [0.82, 0.73, 0.78],
        [0.82, 0.72, 0.64],
    ],
    "GIN": [
        [0.69, 0.68, 0.69],
        [0.74, 0.74, 0.74],
        [0.75, 0.75, 0.74],
    ],
    "FMAug": [
        [0.76, 0.25, 0.61],
        [0.51, 0.58, 0.80],
        [0.80, 0.69, 0.69],
    ],
    "raffeSDG": [
        [0.70, 0.60, 0.60],
        [0.60, 0.61, 0.59],
        [0.65, 0.67, 0.82],
    ],
    "ProgRanConv": [
        [0.4572, 0.5864, 0.6068],
        [0.6123, 0.6155, 0.6449],
        [0.4946, 0.4906, 0.6066],
    ],
}

# -----------------------------
# FL results
# -----------------------------
spleen_fl = {
    "non-GIN": [
        [0.7227, 0.7549, 0.7575],
        [0.5330, 0.6989, 0.6850],
        [0.5360, 0.5340, 0.3578],
    ],
    "DSBN": [
        [0.66, 0.68, 0.71],
        [0.79, 0.71, 0.70],
        [0.36, 0.53, 0.44],
    ],
    "GIN": [
        [0.6910, 0.6784, 0.6801],
        [0.7312, 0.7449, 0.7397],
        [0.7590, 0.7830, 0.7777],
    ],
    "FMAug": [
        [0.6267, 0.5902, 0.5239],
        [0.5508, 0.3905, 0.3983],
        [0.3083, 0.3036, 0.3921],
    ],
    "raffeSDG": [
        [0.5084, 0.5438, 0.5760],
        [0.6725, 0.5948, 0.6910],
        [0.2110, 0.6277, 0.3448],
    ],
    "ProgRanConv": [
        [0.5560, 0.5638, 0.5982],
        [0.5624, 0.6162, 0.5235],
        [0.5367, 0.5105, 0.4569],
    ],
}

# =============================================================================
# CONFIGURATION
# =============================================================================

PALETTE = {
    "non-GIN": "#1f77b4",
    "DSBN": "#ff7f0e",
    "GIN": "#2ca02c",
    "FMAug": "#d62728",
    "raffeSDG": "#9467bd",
    "ProgRanConv": "#8c564b",
}

MARKERS = {
    "non-GIN": "o",
    "DSBN": "s",
    "GIN": "^",
    "FMAug": "d",
    "raffeSDG": "v",
    "ProgRanConv": "p",
}

X_LABELS = ['0\n(MRI-only)', '20\n(1:1)', '40\n(1:2)', '100\n(1:5)']

Y_TICKS = [0.40, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]

# =============================================================================
# HELPERS
# =============================================================================

def mean_std(triplets):
    arr = np.array(triplets, dtype=float)
    return arr.mean(axis=1), arr.std(axis=1, ddof=1)

def transform_y(y):
    if y <= 0.50:
        return y / 0.50
    elif y <= 0.70:
        return 1 + (y - 0.50) / 0.20
    else:
        return 2 + (y - 0.70) / 0.05

def compute_visual_yrange(data_dicts, baseline):
    vals = [baseline]
    for data in data_dicts:
        for trips in data.values():
            vals.extend(np.array(trips).flatten())
    ymin = transform_y(min(vals)) - 0.15
    ymax = transform_y(max(vals)) + 0.15
    return ymin, ymax

def plot_panel(ax, data, title, linestyle, hollow, yrange):

    pos = np.arange(len(X_LABELS))
    pos_train = pos[1:]

    base_v = transform_y(MRI_ONLY)
    ax.axhline(base_v, color='k', linestyle='--', linewidth=1.3, alpha=0.7)
    base_pt, = ax.plot([pos[0]], [base_v], 'ko', markersize=6)

    handles = [base_pt]
    labels = [f"MRI-only ({MRI_ONLY:.2f})"]

    for name, trips in data.items():
        m, s = mean_std(trips)
        mv = [transform_y(v) for v in m]
        mv_full = [base_v] + mv

        lo = [transform_y(m[i]) - transform_y(max(0.0, m[i] - s[i])) for i in range(3)]
        hi = [transform_y(min(0.9, m[i] + s[i])) - transform_y(m[i]) for i in range(3)]

        ax.plot(pos, mv_full, color=PALETTE[name], linestyle=linestyle, linewidth=2.2)

        eb = ax.errorbar(
            pos_train, mv, yerr=[lo, hi],
            fmt=MARKERS[name], color=PALETTE[name],
            markerfacecolor='white' if hollow else PALETTE[name],
            markeredgecolor=PALETTE[name],
            markersize=7, capsize=3, elinewidth=1.4
        )

        handles.append(eb)
        labels.append(name)

    ax.set_title(title, pad=12)
    ax.set_xticks(pos)
    ax.set_xticklabels(X_LABELS)
    ax.set_ylim(*yrange)

    valid_ticks = [y for y in Y_TICKS if yrange[0] <= transform_y(y) <= yrange[1]]
    ax.set_yticks([transform_y(y) for y in valid_ticks])
    ax.set_yticklabels([f"{y:.2f}" for y in valid_ticks])

    ax.grid(alpha=0.25)
    return handles, labels

# =============================================================================
# MAIN
# =============================================================================

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams["font.size"] = 13

yrange = compute_visual_yrange([spleen_central, spleen_fl], MRI_ONLY)

fig, axs = plt.subplots(1, 2, figsize=(13.2, 5.0), sharey=True)
fig.subplots_adjust(left=0.08, right=0.82, bottom=0.20, top=0.88, wspace=0.15)

h0, l0 = plot_panel(axs[0], spleen_central, "Spleen — Centralized (mean ± std)", "-", False, yrange)
h1, l1 = plot_panel(axs[1], spleen_fl,      "Spleen — FL (mean ± std)",         ":", True,  yrange)

axs[0].set_ylabel("3D Dice score (Test MRI)")
fig.supxlabel("Number of CT cases", y=0.02)

handles, labels = [], []
for h, l in zip(h0 + h1, l0 + l1):
    if l not in labels:
        handles.append(h)
        labels.append(l)

solid, = axs[0].plot([], [], 'k-', linewidth=2.2)
dotted, = axs[0].plot([], [], 'k:', linewidth=2.2)
handles += [solid, dotted]
labels  += ['Centralized = solid', 'FL = dotted']

fig.legend(handles, labels, frameon=False,
           bbox_to_anchor=(0.84, 0.88), loc='upper left', fontsize=11)

plt.show()


# In[15]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  GALLBLADDER (GB) – UPDATED DATA
# ---------------------------------------------------------
# Local block
local_mri = [0.32, 0.01]          # MRI-only, CT-only
local_ct  = [0.076, 0.51]

# Central block (CT+MRI combinations)
central_lbl = ['Without-Aug', 'DSBN', 'GIN', 'GIN + Smoothing', 'Prog-RanConV', 'FmAug', 'raffeSDG']
central_mri = [0.02, 0.076, 0.5934, 0.6311, 0.4064, 0.34, 0.33]
central_ct  = [0.47, 0.56, 0.6124, 0.65, 0.5521, 0.027, 0.58]

# FL block (Federated Learning combinations) - now matching the Central block's order
fl_lbl = ['Without-Aug', 'DSBN', 'GIN', 'GIN + Smoothing', 'Prog-RanConV', 'FmAug', 'raffeSDG']
fl_mri = [0.0861, 0.0, 0.5532, 0.3276, 0.4227, 0.1568, 0.1007]  # reordered to match central_mri order
fl_ct  = [0.4486, 0.54, 0.6, 0.6513, 0.5989, 0.0164, 0.4964]  # reordered to match central_ct order

# ---------------------------------------------------------
#  BAR POSITIONING  (same logic as before)
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS  (same 6-colour cycle, adjusted for new dataset)
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', "#d354cd", '#d62728', "#c8ca4a"]  # order matches central_lbl
col_fl      = ['#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#d354cd', '#d62728', '#c8ca4a']  # FL colors follow central order for consistency

# ---------------------------------------------------------
#  PLOTTING ROUTINE  (re-used)
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar (rotate x-tick labels for better readability)
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10, rotation=45, ha='right')

    # group labels once, centered, with gap, placed below the x-axis labels
    y_lab = -0.5  # Adjusted vertical positioning
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)
    ax.set_title(f'Gallbladder – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (MRI and CT)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[5]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  GALLBLADDER (GB) – UPDATED DATA (GIN + Smoothing REMOVED)
# ---------------------------------------------------------
# Local block
local_mri = [0.32, 0.01]          # MRI-only, CT-only
local_ct  = [0.076, 0.51]

# Central block (CT+MRI combinations) - GIN + Smoothing removed
central_lbl = ['Without-Aug', 'DSBN', 'GIN', 'Prog-RanConV', 'FmAug', 'raffeSDG']
central_mri = [0.02, 0.076, 0.5934, 0.4064, 0.34, 0.33]
central_ct  = [0.47, 0.56, 0.6124, 0.5521, 0.027, 0.58]

# FL block (Federated Learning combinations) - GIN + Smoothing removed
fl_lbl = ['Without-Aug', 'DSBN', 'GIN', 'Prog-RanConV', 'FmAug', 'raffeSDG']
fl_mri = [0.0861, 0.0, 0.5532, 0.4227, 0.1568, 0.1007]
fl_ct  = [0.4486, 0.54, 0.6, 0.5989, 0.0164, 0.4964]

# ---------------------------------------------------------
#  BAR POSITIONING
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd', '#d354cd', '#d62728', '#c8ca4a']
col_fl      = ['#1f77b4', '#2ca02c', '#9467bd', '#d354cd', '#d62728', '#c8ca4a']

# ---------------------------------------------------------
#  PLOTTING ROUTINE
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10, rotation=45, ha='right')

    # group labels centered below x-axis labels
    y_lab = -0.5
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)
    ax.set_title(f'Gallbladder – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (MRI and CT)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[6]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  KIDNEYS – DATA
# ---------------------------------------------------------
# Local block
local_mri = [0.89, 0.77]          # MRI-only, CT-only
local_ct  = [0.044, 0.87]

# Central block (CT+MRI combinations)
central_lbl = ['Without-Aug', 'DSBN', 'GIN', 'Prog-RanConV', 'FmAug', 'raffeSDG']
central_mri = [0.89, 0.74, 0.9112, 0.861, 0.65, 0.75]
central_ct  = [0.88, 0.83, 0.9016, 0.8698, 0.13, 0.74]

# FL block (Federated Learning combinations)
fl_lbl = ['Without-Aug', 'DSBN', 'GIN', 'Prog-RanConV', 'FmAug', 'raffeSDG']
fl_mri = [0.7569, 0.0117, 0.8972, 0.8506, 0.0523, 0.1248]
fl_ct  = [0.8764, 0.9, 0.9037, 0.8597, 0.0184, 0.6284]

# ---------------------------------------------------------
#  BAR POSITIONING
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd', '#d354cd', '#d62728', '#c8ca4a']
col_fl      = ['#1f77b4', '#2ca02c', '#9467bd', '#d354cd', '#d62728', '#c8ca4a']

# ---------------------------------------------------------
#  PLOTTING ROUTINE
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10, rotation=45, ha='right')

    # group labels centered below x-axis labels
    y_lab = -0.5
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)
    ax.set_title(f'Kidneys – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (MRI and CT)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[7]:


import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
#  LIVER – DATA (GIN + Smoothing REMOVED)
# ---------------------------------------------------------
# Local block
local_mri = [0.8511, 0.3909]      # MRI-only, CT-only
local_ct  = [0.2632, 0.8967]

# Central block (CT+MRI combinations) - GIN + Smoothing removed
central_lbl = ['Without-Aug', 'DSBN', 'GIN', 'Prog-RanConV', 'FmAug', 'raffeSDG']
central_mri = [0.9157, 0.7811, 0.9187, 0.7061, 0.7807, 0.883]
central_ct  = [0.9132, 0.9205, 0.9301, 0.9055, 0.8181, 0.8332]

# FL block (Federated Learning combinations)
fl_lbl = ['Without-Aug', 'DSBN', 'GIN', 'Prog-RanConV', 'FmAug', 'raffeSDG']
fl_mri = [0.7645, 0.1395, 0.853, 0.7059, 0.7162, 0.6324]
fl_ct  = [0.8551, 0.8781, 0.934, 0.9221, 0.8288, 0.891]

# ---------------------------------------------------------
#  BAR POSITIONING
# ---------------------------------------------------------
gap = 2.0
def build_x(val): return np.arange(len(val))

x_local   = build_x(local_mri)
x_central = x_local[-1] + 1 + gap + build_x(central_mri)
x_fl      = x_central[-1] + 1 + gap + build_x(fl_mri)

# ---------------------------------------------------------
#  COLOURS
# ---------------------------------------------------------
col_local   = ['#d62728', '#ff7f0e']
col_central = ['#1f77b4', '#2ca02c', '#9467bd', '#d354cd', '#d62728', '#c8ca4a']
col_fl      = ['#1f77b4', '#2ca02c', '#9467bd', '#d354cd', '#d62728', '#c8ca4a']

# ---------------------------------------------------------
#  PLOTTING ROUTINE
# ---------------------------------------------------------
def plot_one(mri_or_ct, local_val, central_val, fl_val, title_suffix):
    all_x   = np.concatenate([x_local, x_central, x_fl])
    all_val = local_val + central_val + fl_val
    all_col = col_local + col_central + col_fl
    model_lbl = ['MRI-only', 'CT-only'] + central_lbl + fl_lbl

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(all_x, all_val, color=all_col,
                  alpha=0.9, edgecolor='k', lw=0.5)

    # values on top
    for b, v in zip(bars, all_val):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # model names under every bar
    ax.set_xticks(all_x)
    ax.set_xticklabels(model_lbl, fontsize=10, rotation=45, ha='right')

    # group labels centered below x-axis labels
    y_lab = -0.5
    ax.text(np.mean(x_local),   y_lab, 'Local',   ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_central), y_lab, 'Central', ha='center', fontsize=11, weight='bold', transform=ax.transData)
    ax.text(np.mean(x_fl),      y_lab, 'FL',      ha='center', fontsize=11, weight='bold', transform=ax.transData)

    ax.set_ylim(0, 1.0)
    ax.set_title(f'Liver – AMOS {title_suffix} Test Set', fontsize=13, weight='bold')
    ax.set_ylabel('3D Dice Score', fontsize=12)
    ax.grid(axis='y', alpha=0.25, ls='-')
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
#  DRAW BOTH PLOTS  (MRI and CT)
# ---------------------------------------------------------
plot_one('MRI', local_mri, central_mri, fl_mri, 'MRI')
plot_one('CT',  local_ct,  central_ct,  fl_ct,  'CT')


# In[42]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

plt.style.use("seaborn-v0_8-whitegrid")
mpl.rcParams["font.size"] = 12

# =============================================================================
# DATA (WHS)
# =============================================================================

# ---- 3D ----
mri_only_3d = 0.6161

central_3d = [0.7246, 0.6367, 0.7340]   # CT+MRI, GIN, ProgRand
fl_3d      = [0.6503, 0.5309, 0.6733]

# ---- 2D ----
mri_only_2d = 0.5705

central_2d = [0.6537, 0.6778, 0.7024]
fl_2d      = [0.5637, 0.6297, 0.6605]

method_labels = ["CT+MRI", "GIN", "ProgRand"]

# =============================================================================
# PLOTTING FUNCTION
# =============================================================================

def plot_separated(ax, title, mri_only, central, fl):

    # Positions
    x_local = np.array([0])
    x_central = np.arange(3) + 2
    x_fl = np.arange(3) + 6
    width = 0.6

    # MRI-only (local)
    ax.bar(x_local, [mri_only], width,
           color="#7f8c8d", edgecolor="black", label="MRI-only (Local)")
    ax.text(x_local[0], mri_only + 0.005, f"{mri_only:.3f}",
            ha="center", va="bottom", fontsize=9)

    # Centralized
    bars_c = ax.bar(x_central, central, width,
                     color="#2ecc71", edgecolor="black", label="Centralized")
    for x, v in zip(x_central, central):
        ax.text(x, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    # FL
    bars_f = ax.bar(x_fl, fl, width,
                     color="#e74c3c", edgecolor="black", label="Federated (FL)")
    for x, v in zip(x_fl, fl):
        ax.text(x, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    # Axis formatting
    ax.set_xticks(np.concatenate([x_local, x_central, x_fl]))
    ax.set_xticklabels(
        ["MRI-only"] +
        [f"C-{m}" for m in method_labels] +
        [f"FL-{m}" for m in method_labels],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("Dice Score")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0.5, 0.78)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

# =============================================================================
# MAIN FIGURE
# =============================================================================

fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
fig.suptitle("WHS: Centralized vs Federated Learning (Separated Groups)",
             fontsize=14, fontweight="bold")

plot_separated(
    axs[0],
    "3D Volumetric Segmentation",
    mri_only_3d,
    central_3d,
    fl_3d,
)

plot_separated(
    axs[1],
    "2D Slice-wise Segmentation",
    mri_only_2d,
    central_2d,
    fl_2d,
)

plt.tight_layout()
plt.subplots_adjust(top=0.88)
plt.show()


# In[8]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =========================================================
# Utilities
# =========================================================
def mean_std(x):
    a = np.array(x)
    return a.mean(axis=1), a.std(axis=1, ddof=1)

def collect_values(mri_only, central, fl):
    vals = [mri_only]
    for d in (central, fl):
        for v in d.values():
            vals.extend(np.array(v).flatten())
    return np.array(vals)

def dynamic_ylim(values, pad=0.05):
    return max(0, values.min() - pad), min(1.0, values.max() + pad)

# =========================================================
# X axis
# =========================================================
x_all = np.array([0, 20, 40, 100])

# =========================================================
# Methods
# =========================================================
METHODS = ["No-Aug", "DSBN", "GIN", "FMAug", "RaffeSDG", "ProgRandConv","RC-UNet"]
COLORS = dict(zip(METHODS, plt.cm.tab10.colors))

# =========================================================
# MRI-only baselines
# =========================================================
MRI_ONLY = {
    "Spleen": 0.66,
    "Pancreas": 0.073,
    "Liver": 0.85,
    "Kidneys": 0.74,
    "Gallbladder": 0.16,
}

# =========================================================
# ---------------- DATA ----------------
# (unchanged, validated)
# =========================================================
# --- Spleen ---
spleen_central = {
    "No-Aug": [[0.72,0.76,0.74],[0.67,0.72,0.76],[0.63,0.74,0.67]],
    "DSBN": [[0.73,0.73,0.68],[0.82,0.73,0.78],[0.82,0.72,0.64]],
    "GIN": [[0.69,0.68,0.69],[0.74,0.74,0.74],[0.75,0.75,0.74]],
    "FMAug": [[0.76,0.25,0.61],[0.51,0.58,0.80],[0.80,0.69,0.69]],
    "RaffeSDG": [[0.70,0.60,0.60],[0.60,0.61,0.59],[0.65,0.67,0.82]],
    "ProgRandConv": [[0.4572,0.5864,0.6068],[0.6123,0.6155,0.6449],[0.4946,0.4906,0.6066]],
    "RC-UNet": [[0.4947, 0.7062, 0.6367],[0.7062, 0.6594, 0.6733], [0.7750, 0.7249, 0.7149]],
}
spleen_fl = {
    "No-Aug": [[0.7227,0.7549,0.7575],[0.5330,0.6989,0.6850],[0.5360,0.5340,0.3578]],
    "DSBN": [[0.66,0.68,0.71],[0.79,0.71,0.70],[0.36,0.53,0.44]],
    "GIN": [[0.6910,0.6784,0.6801],[0.7312,0.7449,0.7397],[0.7590,0.7830,0.7777]],
    "FMAug": [[0.6267,0.5902,0.5239],[0.5508,0.3905,0.3983],[0.3083,0.3036,0.3921]],
    "RaffeSDG": [[0.5084,0.5438,0.5760],[0.6725,0.5948,0.6910],[0.2110,0.6277,0.3448]],
    "ProgRandConv": [[0.5560,0.5638,0.5982],[0.5624,0.6162,0.5235],[0.5367,0.5105,0.4569]],
    "RC-UNet": [[0.7059, 0.6996, 0.7007],
            [0.6351, 0.6090, 0.5671],
            [0.3803, 0.3764, 0.3929]],
}

# --- Pancreas ---
panc_central = {
    "No-Aug": [[0.21,0.13,0.22],[0.28,0.25,0.29],[0.13,0.24,0.29]],
    "DSBN": [[0.20,0.12,0.19],[0.05,0.11,0.15],[0.15,0.22,0.061]],
    "GIN": [[0.30,0.29,0.28],[0.28,0.37,0.34],[0.43,0.45,0.46]],
    "FMAug": [[0.001,0.0,0.006],[0.0,0.0,0.091],[0.031,0.011,0.038]],
    "RaffeSDG": [[0.16,0.008,0.14],[0.02,0.12,0.0],[0.15,0.11,0.086]],
    "ProgRandConv": [[0.141,0.1596,0.2642],[0.1927,0.1398,0.26],[0.1026,0.3217,0.2276]],
    "RC-UNet": [[0.0192, 0.1382, 0.1185],
            [0.1584, 0.0345, 0.0692],
            [0.1048, 0.0877, 0.1635]],
}
panc_fl = {
    "No-Aug": [[0.22,0.22,0.13],[0.20,0.12,0.25],[0.08,0.16,0.03]],
    "DSBN": [[0.0368,0.017,0.0089],[0.0567,0.0,0.0],[0.074,0.019,0.0002]],
    "GIN": [[0.33,0.31,0.29],[0.35,0.32,0.36],[0.41,0.47,0.43]],
    "FMAug": [[0.0,0.02,0.0024],[0.0,0.0003,0.005],[0.0113,0.1108,0.1399]],
    "RaffeSDG": [[0.0583,0.27,0.1511],[0.1163,0.1816,0.1351],[0.0126,0.0785,0.1394]],
    "ProgRandConv": [[0.2439,0.3133,0.3269],[0.1233,0.2055,0.2191],[0.1846,0.1917,0.1351]],
    "RC-UNet": [[0.1963, 0.2143, 0.1054],
            [0.1106, 0.2324, 0.1295],
            [0.1268, 0.0153, 0.0327]],
}

# --- Liver ---
liver_central = {
    "No-Aug": [[0.83,0.86,0.86],[0.87,0.84,0.85],[0.90,0.88,0.89]],
    "DSBN": [[0.88,0.90,0.88],[0.90,0.91,0.87],[0.92,0.88,0.91]],
    "GIN": [[0.84,0.84,0.85],[0.84,0.85,0.85],[0.87,0.83,0.87]],
    "FMAug": [[0.76,0.78,0.71],[0.85,0.66,0.83],[0.41,0.44,0.73]],
    "RaffeSDG": [[0.77,0.37,0.88],[0.69,0.60,0.88],[0.66,0.81,0.74]],
    "ProgRandConv": [[0.7332,0.70,0.7828],[0.7701,0.75,0.7609],[0.8202,0.731,0.7081]],
    "RC-UNet": [[0.8266, 0.7829, 0.8246],
            [0.8255, 0.7824, 0.8282],
            [0.8254, 0.8628, 0.8406]],
}
liver_fl = {
    "No-Aug": [[0.84,0.85,0.85],[0.83,0.85,0.86],[0.70,0.67,0.80]],
    "DSBN": [[0.86,0.89,0.89],[0.89,0.71,0.83],[0.87,0.46,0.70]],
    "GIN": [[0.86,0.84,0.84],[0.77,0.84,0.81],[0.76,0.78,0.77]],
    "FMAug": [[0.69,0.64,0.70],[0.5132,0.4644,0.5769],[0.637,0.5468,0.6341]],
    "RaffeSDG": [[0.50,0.75,0.55],[0.4766,0.5037,0.35],[0.4864,0.5353,0.4179]],
    "ProgRandConv": [[0.7623,0.8421,0.7526],[0.6005,0.6161,0.5976],[0.5122,0.5601,0.5353]],
    "RC-UNet": [[0.7125, 0.8399, 0.7658],
            [0.7199, 0.7249, 0.7225],
            [0.5057, 0.4845, 0.3806]],
}

# --- Kidneys ---
kidney_central = {
    "No-Aug": [[0.83,0.82,0.79],[0.81,0.84,0.84],[0.83,0.87,0.87]],
    "DSBN": [[0.82,0.86,0.86],[0.87,0.79,0.81],[0.83,0.87,0.73]],
    "GIN": [[0.86,0.86,0.84],[0.88,0.86,0.88],[0.88,0.86,0.88]],
    "FMAug": [[0.85,0.70,0.80],[0.75,0.84,0.77],[0.76,0.68,0.76]],
    "RaffeSDG": [[0.70,0.67,0.78],[0.78,0.76,0.73],[0.61,0.82,0.70]],
    "ProgRandConv": [[0.691,0.676,0.6892],[0.779,0.7631,0.8085],[0.8068,0.7496,0.7597]],
    "RC-UNet": [[0.7244, 0.6595, 0.7682],
            [0.7743, 0.7606, 0.7673],
            [0.7663, 0.8159, 0.7751]],
}
kidney_fl = {
    "No-Aug": [[0.83,0.7791,0.8118],[0.7944,0.7282,0.7141],[0.7503,0.6624,0.7041]],
    "DSBN": [[0.85,0.82,0.83],[0.89,0.78,0.83],[0.76,0.63,0.74]],
    "GIN": [[0.8428,0.8332,0.8522],[0.851,0.8671,0.8557],[0.8047,0.8509,0.8425]],
    "FMAug": [[0.7492,0.6582,0.7869],[0.1779,0.1192,0.33],[0.1038,0.1673,0.6806]],
    "RaffeSDG": [[0.7254,0.6242,0.5358],[0.0714,0.0163,0.2751],[0.0052,0.2045,0.264]],
    "ProgRandConv": [[0.8054,0.7252,0.7783],[0.7915,0.6942,0.7334],[0.7935,0.7809,0.7274]],
    "RC-UNet": [[0.7902, 0.7498, 0.7678],
            [0.6894, 0.6916, 0.6245],
            [0.3707, 0.5323, 0.4728]],
}

# --- Gallbladder ---
gb_central = {
    "No-Aug": [[0.20,0.24,0.20],[0.23,0.25,0.15],[0.28,0.30,0.21]],
    "DSBN": [[0.084,0.22,0.44],[0.0442,0.0,0.1259],[0.2316,0.19,0.15]],
    "GIN": [[0.30,0.36,0.31],[0.33,0.40,0.36],[0.45,0.44,0.44]],
    "FMAug": [[0.43,0.0,0.0],[0.015,0.12,0.0],[0.011,0.03,0.09]],
    "RaffeSDG": [[0.45,0.17,0.43],[0.34,0.25,0.22],[0.24,0.47,0.019]],
    "ProgRandConv": [[0.3501,0.2437,0.2444],[0.2058,0.171,0.2384],[0.2705,0.2148,0.2658]],
    "RC-UNet": [[0.2200, 0.2160, 0.2428],
            [0.2293, 0.1785, 0.2554],
            [0.2892, 0.2908, 0.2882]],
}
gb_fl = {
    "No-Aug": [[0.2063,0.2066,0.2847],[0.3314,0.2971,0.2699],[0.2303,0.0834,0.2860]],
    "DSBN": [[0.10,0.18,0.19],[0.095,0.0935,0.1037],[0.2417,0.1057,0.1316]],
    "GIN": [[0.2510,0.3245,0.3361],[0.3777,0.3620,0.3947],[0.3776,0.3888,0.4442]],
    "FMAug": [[0.0223,0.33,0.0136],[0.1309,0.0799,0.1857],[0.1395,0.1380,0.2688]],
    "RaffeSDG": [[0.2217,0.1881,0.2369],[0.1433,0.1929,0.1709],[0.1509,0.0082,0.0237]],
    "ProgRandConv": [[0.2474,0.2212,0.2121],[0.2542,0.2639,0.288],[0.3132,0.3327,0.3459]],
    "RC-UNet": [[0.2657, 0.2592, 0.2173],
            [0.2179, 0.1238, 0.1164],
            [0.0261, 0.0615, 0.0447]],
}

ORGANS = [
    ("Spleen", spleen_central, spleen_fl),
    ("Pancreas", panc_central, panc_fl),
    ("Liver", liver_central, liver_fl),
    ("Kidneys", kidney_central, kidney_fl),
    ("Gallbladder", gb_central, gb_fl),
]


# In[7]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =========================================================
# PDF-safe (IEEE)
# =========================================================
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.size"] = 11   # ⬅️ increased global font size

# =========================================================
# Utilities
# =========================================================
def mean_std(x):
    a = np.array(x)
    return a.mean(axis=1), a.std(axis=1, ddof=1)

def dynamic_ylim(values, pad=0.04):
    return max(0, values.min() - pad), min(1.0, values.max() + pad)

# =========================================================
# Kidney piecewise compression (unchanged)
# =========================================================
def kidney_transform(y):
    if y <= 0.65:
        return (y - 0.2) / (0.65 - 0.2) * 0.8
    else:
        return 0.8 + (y - 0.65) / (0.9 - 0.65) * 1.2

# =========================================================
# X axis
# =========================================================
x_all = np.array([0, 20, 40, 100])

# =========================================================
# Methods (UNCHANGED order)
# =========================================================
METHODS = ["No-Aug", "DSBN", "GIN", "FMAug", "RaffeSDG", "ProgRandConv"]

# =========================================================
# Colors (FROZEN — unchanged)
# =========================================================
COLORS = {
    "No-Aug":        plt.cm.tab10.colors[0],
    "DSBN":          plt.cm.tab10.colors[1],
    "GIN":           plt.cm.tab10.colors[2],
    "FMAug":         plt.cm.tab10.colors[3],
    "RaffeSDG":      plt.cm.tab10.colors[4],
    "ProgRandConv":  plt.cm.tab10.colors[5],
}

# =========================================================
# MRI-only baselines
# =========================================================
MRI_ONLY = {
    "Spleen": 0.66,
    "Pancreas": 0.073,
    "Liver": 0.8511,
    "Kidneys": 0.74,
    "Gallbladder": 0.16,
}

# =========================================================
# Organs (data already defined)
# =========================================================
ORGANS = [
    ("Spleen", spleen_central, spleen_fl),
    ("Pancreas", panc_central, panc_fl),
    ("Liver", liver_central, liver_fl),
    ("Kidneys", kidney_central, kidney_fl),
    ("Gallbladder", gb_central, gb_fl),
]

# =========================================================
# Plot
# =========================================================
plt.style.use("seaborn-v0_8-whitegrid")

fig, axs = plt.subplots(2, 5, figsize=(18, 5.6), sharex=True)

# Improve tick readability (ONLY visual)
for ax in axs.flat:
    ax.tick_params(axis="both", which="major", labelsize=10)

for col, (name, cent, fl) in enumerate(ORGANS):

    base = MRI_ONLY[name]

    # ---------------- Y limits ----------------
    if name == "Kidneys":
        ylims_c = (kidney_transform(0.65), kidney_transform(0.90))
        ylims_f = (kidney_transform(0.10), kidney_transform(0.90))
        yticks_raw = [0.65, 0.75, 0.85]
        yticks = [kidney_transform(y) for y in yticks_raw]
        yticklabels = [f"{y:.2f}" for y in yticks_raw]
        base_plot = kidney_transform(base)
    else:
        vals_c, vals_f = [], []
        for v in cent.values():
            vals_c.extend(np.array(v).flatten())
        for v in fl.values():
            vals_f.extend(np.array(v).flatten())

        ylims_c = dynamic_ylim(np.array(vals_c))
        ylims_f = dynamic_ylim(np.array(vals_f))

        if name in ["Spleen", "Liver"]:
            ylims_c = (max(ylims_c[0], 0.40), ylims_c[1])

        yticks = yticklabels = None
        base_plot = base

    # ---------------- CENTRALIZED ----------------
    ax = axs[0, col]
    ax.set_ylim(*ylims_c)

    if yticks:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    for m in METHODS:
        mc, sc = mean_std(cent[m])
        y = [base] + list(mc)
        lo = np.concatenate([[base], mc - sc])
        hi = np.concatenate([[base], mc + sc])

        if name == "Kidneys":
            y  = [kidney_transform(v) for v in y]
            lo = [kidney_transform(v) for v in lo]
            hi = [kidney_transform(v) for v in hi]

        ax.plot(x_all, y, color=COLORS[m], linewidth=2.2)
        ax.fill_between(x_all, lo, hi, color=COLORS[m], alpha=0.07)

    ax.axhline(base_plot, color="k", linestyle="--", linewidth=2.8)
    ax.scatter(0, base_plot, color="k", s=30)
    ax.set_title(name, fontsize=12, pad=6)   # ⬅️ larger title
    ax.grid(alpha=0.25)

    # ---------------- FEDERATED ----------------
    ax = axs[1, col]
    ax.set_ylim(*ylims_f)

    if yticks:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    for m in METHODS:
        mf, sf = mean_std(fl[m])
        y = [base] + list(mf)
        lo = np.concatenate([[base], mf - sf])
        hi = np.concatenate([[base], mf + sf])

        if name == "Kidneys":
            y  = [kidney_transform(v) for v in y]
            lo = [kidney_transform(v) for v in lo]
            hi = [kidney_transform(v) for v in hi]

        ax.plot(x_all, y, color=COLORS[m], linewidth=2.2)
        ax.fill_between(x_all, lo, hi, color=COLORS[m], alpha=0.09)

    ax.axhline(base_plot, color="k", linestyle="--", linewidth=2.8)
    ax.scatter(0, base_plot, color="k", s=30)
    ax.grid(alpha=0.25)

    ax.set_xticks(x_all)
    ax.set_xticklabels(["0", "20", "40", "100"])

# =========================================================
# Labels
# =========================================================
axs[0, 0].set_ylabel("Centralized\n3D Dice score (Test MRI)", fontsize=11)
axs[1, 0].set_ylabel("Federated\n3D Dice score (Test MRI)", fontsize=11)
fig.supxlabel("Number of CT cases", y=0.14, fontsize=11)

# =========================================================
# Legend (unchanged logic, clearer text)
# =========================================================
handles, labels = [], []

handles.append(plt.Line2D([], [], color="k", linestyle="--", linewidth=2.8))
labels.append("MRI-only")

for m in METHODS:
    if m != "GIN":
        h, = plt.plot([], [], color=COLORS[m], linewidth=2.2)
        handles.append(h)
        labels.append(m)

h, = plt.plot([], [], color=COLORS["GIN"], linewidth=2.2)
handles.append(h)
labels.append("GIN (Ours)")

fig.legend(
    handles, labels,
    loc="lower center",
    ncol=7,
    frameon=False,
    fontsize=10,      # ⬅️ clearer legend
    bbox_to_anchor=(0.5, 0.08)
)

# =========================================================
# Layout + Export
# =========================================================
plt.tight_layout(rect=[0, 0.12, 1, 1])

fig.savefig(
    "Fig_Centralized_vs_FL_Final_IEEE.pdf",
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.02
)

plt.show()


# In[10]:


import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# =========================================================
# PDF-safe (IEEE)
# =========================================================
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.size"] = 11

# =========================================================
# Utilities
# =========================================================
def mean_std(x):
    a = np.array(x)
    return a.mean(axis=1), a.std(axis=1, ddof=1)

def dynamic_ylim(values, pad=0.04):
    return max(0, values.min() - pad), min(1.0, values.max() + pad)

# =========================================================
# Kidney piecewise compression
# =========================================================
def kidney_transform(y):
    if y <= 0.65:
        return (y - 0.2) / (0.65 - 0.2) * 0.8
    else:
        return 0.8 + (y - 0.65) / (0.9 - 0.65) * 1.2

# =========================================================
# X axis
# =========================================================
x_all = np.array([0, 20, 40, 100])

# =========================================================
# Methods (ADDED RC-UNet)
# =========================================================
METHODS = ["No-Aug", "DSBN", "GIN", "FMAug", "RaffeSDG", "ProgRandConv", "RC-UNet"]

# =========================================================
# Colors (ADDED RC-UNet color)
# =========================================================
COLORS = {
    "No-Aug":        plt.cm.tab10.colors[0],
    "DSBN":          plt.cm.tab10.colors[1],
    "GIN":           plt.cm.tab10.colors[2],
    "FMAug":         plt.cm.tab10.colors[3],
    "RaffeSDG":      plt.cm.tab10.colors[4],
    "ProgRandConv":  plt.cm.tab10.colors[5],
    "RC-UNet":       plt.cm.tab10.colors[6],  # New color for RC-UNet
}

# =========================================================
# MRI-only baselines
# =========================================================
MRI_ONLY = {
    "Spleen": 0.66,
    "Pancreas": 0.073,
    "Liver": 0.8511,
    "Kidneys": 0.74,
    "Gallbladder": 0.16,
}


# =========================================================
# Organs
# =========================================================
ORGANS = [
    ("Spleen", spleen_central, spleen_fl),
    ("Pancreas", panc_central, panc_fl),
    ("Liver", liver_central, liver_fl),
    ("Kidneys", kidney_central, kidney_fl),
    ("Gallbladder", gb_central, gb_fl),
]

# =========================================================
# Plot (REST OF CODE UNCHANGED)
# =========================================================
plt.style.use("seaborn-v0_8-whitegrid")

fig, axs = plt.subplots(2, 5, figsize=(18, 5.6), sharex=True)

for ax in axs.flat:
    ax.tick_params(axis="both", which="major", labelsize=10)

for col, (name, cent, fl) in enumerate(ORGANS):

    base = MRI_ONLY[name]

    # Y limits
    if name == "Kidneys":
        ylims_c = (kidney_transform(0.65), kidney_transform(0.90))
        ylims_f = (kidney_transform(0.10), kidney_transform(0.90))
        yticks_raw = [0.65, 0.75, 0.85]
        yticks = [kidney_transform(y) for y in yticks_raw]
        yticklabels = [f"{y:.2f}" for y in yticks_raw]
        base_plot = kidney_transform(base)
    else:
        vals_c, vals_f = [], []
        for v in cent.values():
            vals_c.extend(np.array(v).flatten())
        for v in fl.values():
            vals_f.extend(np.array(v).flatten())

        ylims_c = dynamic_ylim(np.array(vals_c))
        ylims_f = dynamic_ylim(np.array(vals_f))

        if name in ["Spleen", "Liver"]:
            ylims_c = (max(ylims_c[0], 0.40), ylims_c[1])

        yticks = yticklabels = None
        base_plot = base

    # CENTRALIZED
    ax = axs[0, col]
    ax.set_ylim(*ylims_c)

    if yticks:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    for m in METHODS:
        mc, sc = mean_std(cent[m])
        y = [base] + list(mc)
        lo = np.concatenate([[base], mc - sc])
        hi = np.concatenate([[base], mc + sc])

        if name == "Kidneys":
            y  = [kidney_transform(v) for v in y]
            lo = [kidney_transform(v) for v in lo]
            hi = [kidney_transform(v) for v in hi]

        ax.plot(x_all, y, color=COLORS[m], linewidth=2.2)
        ax.fill_between(x_all, lo, hi, color=COLORS[m], alpha=0.07)

    ax.axhline(base_plot, color="k", linestyle="--", linewidth=2.8)
    ax.scatter(0, base_plot, color="k", s=30)
    ax.set_title(name, fontsize=12, pad=6)
    ax.grid(alpha=0.25)

    # FEDERATED
    ax = axs[1, col]
    ax.set_ylim(*ylims_f)

    if yticks:
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)

    for m in METHODS:
        mf, sf = mean_std(fl[m])
        y = [base] + list(mf)
        lo = np.concatenate([[base], mf - sf])
        hi = np.concatenate([[base], mf + sf])

        if name == "Kidneys":
            y  = [kidney_transform(v) for v in y]
            lo = [kidney_transform(v) for v in lo]
            hi = [kidney_transform(v) for v in hi]

        ax.plot(x_all, y, color=COLORS[m], linewidth=2.2)
        ax.fill_between(x_all, lo, hi, color=COLORS[m], alpha=0.09)

    ax.axhline(base_plot, color="k", linestyle="--", linewidth=2.8)
    ax.scatter(0, base_plot, color="k", s=30)
    ax.grid(alpha=0.25)

    ax.set_xticks(x_all)
    ax.set_xticklabels(["0", "20", "40", "100"])

# Labels
axs[0, 0].set_ylabel("Centralized\n3D Dice score (Test MRI)", fontsize=11)
axs[1, 0].set_ylabel("Federated\n3D Dice score (Test MRI)", fontsize=11)
fig.supxlabel("Number of CT cases", y=0.14, fontsize=11)

# Legend (UPDATED to include RC-UNet)
handles, labels = [], []

handles.append(plt.Line2D([], [], color="k", linestyle="--", linewidth=2.8))
labels.append("MRI-only")

for m in METHODS:
    if m not in ["GIN", "RC-UNet"]:
        h, = plt.plot([], [], color=COLORS[m], linewidth=2.2)
        handles.append(h)
        labels.append(m)

h, = plt.plot([], [], color=COLORS["RC-UNet"], linewidth=2.2)
handles.append(h)
labels.append("RC-UNet")

h, = plt.plot([], [], color=COLORS["GIN"], linewidth=2.2)
handles.append(h)
labels.append("GIN")

fig.legend(
    handles, labels,
    loc="lower center",
    ncol=8,  # Changed from 7 to 8
    frameon=False,
    fontsize=10,
    bbox_to_anchor=(0.5, 0.08)
)

# Layout + Export
plt.tight_layout(rect=[0, 0.12, 1, 1])

fig.savefig(
    "Fig_Centralized_vs_FL_Final_IEEE.pdf",
    format="pdf",
    bbox_inches="tight",
    pad_inches=0.02
)

plt.show()

