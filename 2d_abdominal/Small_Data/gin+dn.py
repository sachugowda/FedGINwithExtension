#!/usr/bin/env python3
import os
import random
from itertools import zip_longest
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler

import wandb

# ========================= W&B ========================= #
wandb.init(
    project="gb_dynamic_small",
    name="1:1-GIN-DualNorm-IBN-separate-mod-fixed2",
    config={
        "epochs": 100,
        "batch_size": 8,         # per modality loader
        "learning_rate": 5e-4,
        "weight_decay": 1e-4,
        "pos_weight": 5.0,       # stronger positive pressure
        "bn_warmup_steps": 200,
        "bn_warmup_bs": 32,
        "mri_warmup_steps": 100,
        "mri_warmup_bs": 32,
        "min_organ_per_batch": 3
    }
)

# ========================= Reproducibility ========================= #
np.random.seed(123)
random.seed(123)
torch.manual_seed(123)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ========================= Collate (define early) ========================= #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ========================= Dataset ========================= #
class CTMaskDataset(Dataset):
    """
    Expects .npy dicts: {'image','mask'} and filenames starting with 'CT' or 'MRI'.
    modality_filter: None | "CT" | "MRI"
    verbose: print dataset stats if True
    """
    def __init__(self, folder_path, modality_filter=None, verbose=True):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]

        self.mri_slices, self.ct_slices = [], []
        self.mri_organ_slices, self.mri_non_organ_slices = [], []
        self.ct_organ_slices, self.ct_non_organ_slices = [], []

        for idx, file_path in enumerate(self.file_paths):
            data = np.load(file_path, allow_pickle=True)
            if isinstance(data, np.ndarray) and data.shape == ():
                data = data.item()
            if not isinstance(data, dict):
                raise ValueError(f"Bad file format: {file_path}")
            mask = data['mask']
            filename = os.path.basename(file_path)
            if filename.startswith("MRI"):
                self.mri_slices.append(idx)
                (self.mri_organ_slices if np.any(mask) else self.mri_non_organ_slices).append(idx)
            elif filename.startswith("CT"):
                self.ct_slices.append(idx)
                (self.ct_organ_slices if np.any(mask) else self.ct_non_organ_slices).append(idx)
            else:
                raise ValueError(f"Unknown modality in file: {filename}")

        if modality_filter == "CT":
            self.visible_indices = self.ct_slices
        elif modality_filter == "MRI":
            self.visible_indices = self.mri_slices
        else:
            self.visible_indices = list(range(len(self.file_paths)))

        if verbose:
            def percent(n, total): return 100.0 * n / total if total > 0 else 0.0
            print(f"Dataset loaded from: {folder_path}\nTotal slices: {len(self.file_paths)}\n")
            print(f"--- Modality Statistics ---")
            print(f"Total CT slices: {len(self.ct_slices)} ({percent(len(self.ct_slices), len(self.file_paths)):.2f}%)")
            print(f"  CT Organ: {len(self.ct_organ_slices)} ({percent(len(self.ct_organ_slices), len(self.ct_slices)):.2f}%)")
            print(f"  CT Non-Organ: {len(self.ct_non_organ_slices)} ({percent(len(self.ct_non_organ_slices), len(self.ct_slices)):.2f}%)")
            print(f"Total MRI slices: {len(self.mri_slices)} ({percent(len(self.mri_slices), len(self.file_paths)):.2f}%)")
            print(f"  MRI Organ: {len(self.mri_organ_slices)} ({percent(len(self.mri_organ_slices), len(self.mri_slices)):.2f}%)")
            print(f"  MRI Non-Organ: {len(self.mri_non_organ_slices)} ({percent(len(self.mri_non_organ_slices), len(self.mri_slices)):.2f}%)")
            print("---------------------------\n")

    def __len__(self):
        return len(self.visible_indices)

    def __getitem__(self, i):
        idx = self.visible_indices[i]  # local -> global
        data = np.load(self.file_paths[idx], allow_pickle=True)
        if isinstance(data, np.ndarray) and data.shape == ():
            data = data.item()
        img_tensor = torch.tensor(data['image'].astype(np.float32)).unsqueeze(0)
        mask_tensor = torch.tensor(data['mask'].astype(np.float32)).unsqueeze(0)
        return img_tensor, mask_tensor, self.file_paths[idx]

# ========================= Modality-Balanced Sampler ========================= #
class ModalityBalancedSampler(Sampler):
    """
    Yields indices in the dataset's local index space [0..len(visible_indices)-1].
    Ensures at least min_organ slices per batch (if available).
    """
    def __init__(self, dataset: CTMaskDataset, batch_size: int, modality: str, min_organ: int = 3):
        assert modality in ["CT", "MRI"]
        self.ds = dataset
        self.bs = batch_size
        self.min_organ = min_organ

        # map global -> local (visible_indices defines local view)
        g2l = {g: i for i, g in enumerate(self.ds.visible_indices)}
        if modality == "CT":
            organ_global = self.ds.ct_organ_slices
            bg_global    = self.ds.ct_non_organ_slices
        else:
            organ_global = self.ds.mri_organ_slices
            bg_global    = self.ds.mri_non_organ_slices

        self.organ_pool = [g2l[g] for g in organ_global if g in g2l]
        self.bg_pool    = [g2l[g] for g in bg_global    if g in g2l]

        random.shuffle(self.organ_pool)
        random.shuffle(self.bg_pool)

        total_local = len(self.organ_pool) + len(self.bg_pool)
        self.len = max(1, total_local // max(1, self.bs))

    def _draw(self, pool, k):
        out = []
        while k > 0 and pool:
            take = min(k, len(pool))
            out.extend(pool[:take])
            del pool[:take]
            k -= take
        return out

    def __iter__(self):
        organ = self.organ_pool[:]
        bg    = self.bg_pool[:]
        random.shuffle(organ); random.shuffle(bg)
        for _ in range(self.len):
            need_org = min(self.min_organ, self.bs)
            batch = self._draw(organ, need_org)
            need_bg = self.bs - len(batch)
            if need_bg > 0:
                batch += self._draw(bg, need_bg)
            short = self.bs - len(batch)
            if short > 0:
                filler = organ if len(organ) >= len(bg) else bg
                batch += self._draw(filler, short)
            if not batch:
                break
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.len

# ========================= DualNorm with IBN-a ========================= #
class DualNorm2d_IBN(nn.Module):
    """
    CT → BN(all channels). MRI → IBN-a (split BN/IN across channels).
    We'll freeze CT BN after warm-ups, keep MRI BN trainable.
    """
    def __init__(self, num_features, bn_momentum=0.01, ibn_ratio=0.5):
        super().__init__()
        c_bn = int(round(num_features * ibn_ratio))
        c_in = num_features - c_bn
        self.c_bn, self.c_in = c_bn, c_in
        self.bn_ct  = nn.BatchNorm2d(num_features, momentum=bn_momentum, track_running_stats=True)
        self.bn_mri = nn.BatchNorm2d(c_bn, momentum=bn_momentum, track_running_stats=True) if c_bn > 0 else None
        self.in_mri = nn.InstanceNorm2d(c_in, affine=True, eps=1e-5) if c_in > 0 else None

    @torch.no_grad()
    def _bn_eval_only(self, x, bn):
        return F.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, training=False, momentum=0.0, eps=bn.eps)

    def forward(self, x, norm_mode):
        out = torch.empty_like(x)
        ct_mask  = (norm_mode == 0)
        mri_mask = (norm_mode == 1)

        if ct_mask.any():
            x_ct = x[ct_mask]
            if self.training and x_ct.shape[0] >= 2:
                out_ct = self.bn_ct(x_ct)
            else:
                out_ct = self._bn_eval_only(x_ct, self.bn_ct)
            out[ct_mask] = out_ct

        if mri_mask.any():
            x_mri = x[mri_mask]
            if self.c_bn > 0 and self.c_in > 0:
                x_bn, x_in = torch.split(x_mri, [self.c_bn, self.c_in], dim=1)
                if self.training and x_bn.shape[0] >= 2:
                    x_bn = self.bn_mri(x_bn)
                else:
                    x_bn = self._bn_eval_only(x_bn, self.bn_mri)
                x_in = self.in_mri(x_in)
                out[mri_mask] = torch.cat([x_bn, x_in], dim=1)
            elif self.c_in == 0:
                if self.training and x_mri.shape[0] >= 2:
                    out[mri_mask] = self.bn_mri(x_mri)
                else:
                    out[mri_mask] = self._bn_eval_only(x_mri, self.bn_mri)
            else:
                out[mri_mask] = self.in_mri(x_mri)
        return out

class DoubleConvDualNorm(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = DualNorm2d_IBN(out_channels, ibn_ratio=0.5)
        self.act1  = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = DualNorm2d_IBN(out_channels, ibn_ratio=0.5)
        self.act2  = nn.LeakyReLU(0.2, inplace=True)
        self.drop  = nn.Dropout(0.1)  # softer for recall
    def forward(self, x, norm_mode):
        x = self.conv1(x); x = self.norm1(x, norm_mode); x = self.act1(x)
        x = self.conv2(x); x = self.norm2(x, norm_mode); x = self.act2(x)
        x = self.drop(x)
        return x

class UNet_DualNorm(nn.Module):
    def __init__(self, input_channels=1, n_classes=1):
        super().__init__()
        self.enc1_conv = DoubleConvDualNorm(input_channels, 32); self.enc1_pool = nn.MaxPool2d(2)
        self.enc2_conv = DoubleConvDualNorm(32, 64);            self.enc2_pool = nn.MaxPool2d(2)
        self.enc3_conv = DoubleConvDualNorm(64, 128);           self.enc3_pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConvDualNorm(128, 256)
        self.upconv3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.dec3 = DoubleConvDualNorm(256, 128)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 2, stride=2);  self.dec2 = DoubleConvDualNorm(128, 64)
        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2);   self.dec1 = DoubleConvDualNorm(64, 32)
        self.out_layer = nn.Conv2d(32, n_classes, 1)
        self.apply(self._init_weights)
    def forward(self, x, norm_mode):
        e1 = self.enc1_conv(x, norm_mode); p1 = self.enc1_pool(e1)
        e2 = self.enc2_conv(p1, norm_mode); p2 = self.enc2_pool(e2)
        e3 = self.enc3_conv(p2, norm_mode); p3 = self.enc3_pool(e3)
        bn = self.bottleneck(p3, norm_mode)
        d3 = self.upconv3(bn); d3 = F.interpolate(d3, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([d3, e3], dim=1); d3 = self.dec3(d3, norm_mode)
        d2 = self.upconv2(d3); d2 = F.interpolate(d2, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([d2, e2], dim=1); d2 = self.dec2(d2, norm_mode)
        d1 = self.upconv1(d2); d1 = F.interpolate(d1, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([d1, e1], dim=1); d1 = self.dec1(d1, norm_mode)
        out = self.out_layer(d1)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None: nn.init.zeros_(m.bias)

# ========================= GIN ========================= #
class GradlessGCReplayNonlinBlock(nn.Module):
    def __init__(self, out_channel=32, in_channel=1, scale_pool=[1,3], layer_id=0, use_act=True, requires_grad=False, device='cpu', **kwargs):
        super().__init__()
        self.in_channel = in_channel; self.out_channel = out_channel
        self.scale_pool = scale_pool; self.layer_id = layer_id
        self.use_act = use_act; self.requires_grad = requires_grad; self.device = device
        assert requires_grad is False
    def forward(self, x_in):
        x_in = x_in.to(self.device, dtype=x_in.dtype)
        nb, nc, nx, ny = x_in.shape
        if nc != self.in_channel: raise ValueError(f"Expected {self.in_channel} channels, got {nc}")
        k = self.scale_pool[torch.randint(high=len(self.scale_pool), size=(1,), device=self.device).item()]
        ker = torch.randn([self.out_channel, self.in_channel, k, k], requires_grad=self.requires_grad, device=self.device, dtype=x_in.dtype)
        shift = torch.randn([self.out_channel, 1, 1], requires_grad=self.requires_grad, device=self.device, dtype=x_in.dtype)
        x = F.conv2d(x_in, ker, stride=1, padding=k//2) + shift
        if self.use_act: x = F.leaky_relu(x)
        return x.view(nb, self.out_channel, nx, ny)

class GINGroupConv(nn.Module):
    def __init__(self, out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1,3], n_layer=4, out_norm='frob', use_custom_block=True, device='cpu'):
        super().__init__()
        self.out_channel = out_channel; self.device = device; self.out_norm = out_norm
        blk = GradlessGCReplayNonlinBlock
        self.layers = nn.ModuleList([blk(out_channel=interm_channel, in_channel=in_channel, scale_pool=scale_pool, layer_id=0, device=device)])
        for i in range(n_layer-2):
            self.layers.append(blk(out_channel=interm_channel, in_channel=interm_channel, scale_pool=scale_pool, layer_id=i+1, device=device))
        self.layers.append(blk(out_channel=out_channel, in_channel=interm_channel, scale_pool=scale_pool, layer_id=n_layer-1, use_act=False, device=device))
    def forward(self, x_in):
        x_in = x_in.to(self.device)
        nb, nc, nx, ny = x_in.shape
        x = self.layers[0](x_in)
        for blk in self.layers[1:]:
            x = blk(x)
        alphas = torch.rand(nb, device=self.device).view(-1,1,1,1)
        mixed = torch.lerp(x_in, x, alphas)
        if self.out_norm == 'frob':
            _in_frob  = torch.norm(x_in.view(nb, nc, -1), dim=(-1,-2), p='fro').view(nb,1,1,1)
            _self_frb = torch.norm(mixed.view(nb, self.out_channel, -1), dim=(-1,-2), p='fro').view(nb,1,1,1)
            mixed = mixed * (1.0 / (_self_frb + 1e-5)) * _in_frob
        return mixed

def apply_gin(x, device):
    gin = GINGroupConv(out_channel=1, in_channel=1, interm_channel=2, scale_pool=[1,3], n_layer=4, out_norm='frob', use_custom_block=True, device=device).to(device)
    return gin(x.to(device))

# ========================= Loss & Metrics ========================= #
class CombinedLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=5.0):
        super().__init__()
        self.alpha = alpha; self.gamma = gamma; self.focal_weight = focal_weight
        self.register_buffer('pos_weight', torch.tensor([pos_weight], dtype=torch.float32))
    def forward(self, y_pred, y_true):
        bce = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction='none', pos_weight=self.pos_weight.to(y_pred.device))
        pt = torch.exp(-bce)
        focal = (self.focal_weight * (1 - pt)**self.gamma * bce).mean()
        p = torch.sigmoid(y_pred)
        inter = (p*y_true).sum(dim=(1,2,3))
        union = p.sum(dim=(1,2,3)) + y_true.sum(dim=(1,2,3))
        dice = 1 - (2.*inter + 1e-5)/(union + 1e-5)
        return self.alpha * focal + (1 - self.alpha) * dice.mean()

def dice_coefficient_2d(pred, true, smooth=1e-6):
    pred = (torch.sigmoid(pred) > 0.5).float()
    inter = (pred*true).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + true.sum(dim=(1,2,3))
    return ((2.*inter + smooth)/(union + smooth)).mean().item()

# ========================= Validation with threshold sweep ========================= #
def compute_3d_dice(model, val_loader, device, dataset_name="Validation", norm_mode_val=0, thr=None):
    """
    If thr is None, sweep thresholds and report the best Dice (and chosen thr).
    Also prints non-empty prediction rate at 0.5 and average prob for sanity.
    Returns (best_dice, chosen_thr).
    """
    model.eval()
    vols = defaultdict(lambda: {"s":{}, "g":{}})
    pos_counts = 0
    vox_counts = 0
    prob_sum = 0.0
    n_batches = 0
    with torch.no_grad():
        for x,y,fnames in val_loader:
            x,y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            nm = torch.full((x.shape[0],), norm_mode_val, dtype=torch.long, device=device)
            logits = model(x, nm)
            probs = torch.sigmoid(logits).cpu().numpy()
            ys = y.cpu().numpy()
            prob_sum += float(probs.mean()); n_batches += 1
            vox_counts += probs.size
            pos_counts += int((probs > 0.5).sum())
            for j in range(x.size(0)):
                base = os.path.basename(fnames[j])
                parts = base.split('_')
                pid = parts[1] if len(parts) > 2 else parts[0]
                sid = int(parts[-1].replace('.npy',''))
                vols[pid]["s"][sid] = probs[j,0]    # keep as prob; threshold later
                vols[pid]["g"][sid] = ys[j,0]

    def dice3d_at_threshold(t):
        ds=[]
        for pid,d in vols.items():
            sids=sorted(d["s"].keys())
            if not sids: continue
            pv=np.stack([(d["s"][k] > t).astype(np.float32) for k in sids],0)
            gv=np.stack([d["g"][k].astype(np.float32) for k in sids],0)
            inter = (pv*gv).sum()
            union = pv.sum() + gv.sum()
            ds.append((2*inter + 1e-6)/(union + 1e-6))
        return float(np.mean(ds)) if ds else float("nan")

    if thr is None:
        candidates = [0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60]
        scores = [(t, dice3d_at_threshold(t)) for t in candidates]
        thr, best = max(scores, key=lambda z: z[1] if not np.isnan(z[1]) else -1)
    else:
        best = dice3d_at_threshold(thr)

    nonempty_rate = pos_counts / max(1, vox_counts)
    avg_prob = prob_sum / max(1, n_batches)
    print(f"\n--- {dataset_name} 3D Dice ---")
    print(f"Average {dataset_name} 3D Dice: {best:.4f} (thr={thr:.2f})")
    print(f"{dataset_name} sanity: nonempty_rate@0.5={nonempty_rate:.6f}, avg_prob={avg_prob:.6f}")
    return best, thr

# ========================= BN Warm-ups + Freeze CT BN only ========================= #
def bn_warmup_ct(model, dataset, device, steps=200, batch_size=32):
    model.train()
    ct_idx = dataset.ct_organ_slices + dataset.ct_non_organ_slices
    if len(ct_idx) == 0:
        print("BN warm-up CT skipped (no CT slices)."); return
    cap = min(len(ct_idx), steps*batch_size)
    subset = torch.utils.data.Subset(dataset, ct_idx[:cap])
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate, num_workers=2, pin_memory=True)
    with torch.no_grad():
        cnt = 0
        for x,_,_ in loader:
            x = x.to(device, non_blocking=True)
            x_aug = apply_gin(x, device=device)
            nm = torch.zeros(x.shape[0], dtype=torch.long, device=device)  # CT→BN
            _ = model(x_aug, nm)
            cnt += 1
            if cnt >= steps: break
    print(f"BN warm-up CT: ~{min(cnt*batch_size, cap)} CT slices.")

def bn_warmup_mri(model, dataset, device, steps=100, batch_size=32):
    model.train()
    mri_idx = dataset.mri_organ_slices + dataset.mri_non_organ_slices
    if len(mri_idx) == 0:
        print("BN warm-up MRI skipped (no MRI slices)."); return
    cap = min(len(mri_idx), steps*batch_size)
    subset = torch.utils.data.Subset(dataset, mri_idx[:cap])
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate, num_workers=2, pin_memory=True)
    with torch.no_grad():
        cnt = 0
        for x,_,_ in loader:
            x = x.to(device, non_blocking=True)
            x_aug = apply_gin(x, device=device)
            nm = torch.ones(x.shape[0], dtype=torch.long, device=device)  # MRI path (IBN)
            _ = model(x_aug, nm)
            cnt += 1
            if cnt >= steps: break
    print(f"BN warm-up MRI: ~{min(cnt*batch_size, cap)} MRI slices.")

def freeze_ct_bn_only(module):
    # Freeze BN used on CT path inside IBN; keep MRI BN learnable
    if isinstance(module, DualNorm2d_IBN):
        module.bn_ct.eval()
        for p in module.bn_ct.parameters():
            p.requires_grad = False
        if module.bn_mri is not None:
            module.bn_mri.train()
            for p in module.bn_mri.parameters():
                p.requires_grad = True

# ========================= Training (separate CT/MRI loaders) ========================= #
def train_model(model, train_ct_loader, train_mri_loader, val_ct_loader, val_mri_loader, device, num_epochs=100):
    cfg = wandb.config
    opt = optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', patience=5, factor=0.5, min_lr=1e-5, verbose=True)
    loss_fn = CombinedLoss(pos_weight=cfg.pos_weight).to(device)
    scaler = GradScaler()

    best = 0.0
    ckpt_dir = "checkpoints_dualnorm/gb/separate_modality"
    os.makedirs(ckpt_dir, exist_ok=True)

    global_step = 0
    for epoch in range(num_epochs):
        model.train()
        tr_loss = 0.0; tr_dice = 0.0; nb_steps = 0

        # GIN schedule: MRI strong, CT softer
        p = epoch / max(1, num_epochs-1)
        alpha_max, alpha_min = 0.7, 0.25
        alpha_sched = alpha_max + (alpha_min - alpha_max)*p
        alpha_ct  = alpha_sched * 0.25   # softer CT
        alpha_mri = alpha_sched * 0.90   # slightly softer MRI than 1.0

        # Alternate CT/MRI batches
        for ct_batch, mri_batch in zip_longest(train_ct_loader, train_mri_loader):
            for batch, is_ct in ((ct_batch, True), (mri_batch, False)):
                if batch is None: continue
                x, y, paths = batch
                x = x.to(device, non_blocking=True)
                y = (y > 0).float().to(device, non_blocking=True)

                norm_mode = torch.zeros(x.shape[0], dtype=torch.long, device=device) if is_ct else torch.ones(x.shape[0], dtype=torch.long, device=device)

                with torch.no_grad():
                    gin_out = apply_gin(x, device=device)
                    alpha = alpha_ct if is_ct else alpha_mri
                    x_aug = torch.lerp(x, gin_out, alpha)

                opt.zero_grad(set_to_none=True)
                with autocast(device_type="cuda" if device.type=="cuda" else "cpu"):
                    logits = model(x_aug, norm_mode)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()

                tr_loss += loss.item()
                with torch.no_grad():
                    tr_dice += dice_coefficient_2d(logits, y)
                nb_steps += 1; global_step += 1

        tr_loss /= max(1, nb_steps); tr_dice /= max(1, nb_steps)

        # Validation with threshold sweep
        val_ct, thr_ct   = compute_3d_dice(model, val_ct_loader,  device, dataset_name="Validation CT",  norm_mode_val=0, thr=None)
        val_mri, thr_mri = compute_3d_dice(model, val_mri_loader, device, dataset_name="Validation MRI", norm_mode_val=1, thr=None)
        avg_val = (val_ct + val_mri) / 2.0

        sch.step(1.0 - avg_val)  # drive LR by (1 - Dice)

        wandb.log({
            "Train/Loss": tr_loss,
            "Train/Dice2D": tr_dice,
            "Val/CT_3D_Dice": val_ct,
            "Val/MRI_3D_Dice": val_mri,
            "Val/Avg_3D_Dice": avg_val,
            "Val/CT_thr": thr_ct,
            "Val/MRI_thr": thr_mri,
            "LR": opt.param_groups[0]['lr'],
            "alpha_sched": alpha_sched,
            "alpha_ct": alpha_ct,
            "alpha_mri": alpha_mri
        }, step=global_step)

        if avg_val > best:
            best = avg_val
            path = os.path.join(ckpt_dir, "best_model.pth")
            torch.save(model.state_dict(), path)
            wandb.save(path)
            print(f"✅ Best Model Saved (Avg Val Dice: {best:.4f})")

        print(f"\nEpoch {epoch+1}/{num_epochs} | Train Loss {tr_loss:.4f} | Train Dice2D {tr_dice:.4f} | "
              f"Val CT {val_ct:.4f} (thr={thr_ct:.2f}) | Val MRI {val_mri:.4f} (thr={thr_mri:.2f}) | "
              f"Avg {avg_val:.4f} | LR {opt.param_groups[0]['lr']:.2e}")

    final_path = os.path.join(ckpt_dir, "final_model.pth")
    torch.save(model.state_dict(), final_path)
    wandb.save(final_path)
    wandb.log({"Final/Train_Loss": tr_loss, "Final/Val_Avg_Dice": avg_val}, step=global_step)
    print("✅ Final Model Saved")
    wandb.finish()

# ========================= Paths & Loaders ========================= #
train_folder = "/mnt/scratch1/sachindu/Small_Data/gb/exp2_MRI_CT_1to1/train"
val_ct_folder = "/mnt/scratch1/sachindu/Small_Data/gb/exp2_MRI_CT_1to1/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Small_Data/gb/exp2_MRI_CT_1to1/val_mri"

# Print stats once on full train; silent on views
train_full = CTMaskDataset(train_folder, modality_filter=None, verbose=True)
train_ct   = CTMaskDataset(train_folder, modality_filter="CT",  verbose=False)
train_mri  = CTMaskDataset(train_folder, modality_filter="MRI", verbose=False)
val_ct_ds  = CTMaskDataset(val_ct_folder,  modality_filter="CT",  verbose=True)
val_mri_ds = CTMaskDataset(val_mri_folder, modality_filter="MRI", verbose=True)

batch_size = wandb.config.batch_size
min_org = wandb.config.min_organ_per_batch
ct_sampler  = ModalityBalancedSampler(train_ct,  batch_size=batch_size, modality="CT",  min_organ=min_org)
mri_sampler = ModalityBalancedSampler(train_mri, batch_size=batch_size, modality="MRI", min_organ=min_org)

train_ct_loader  = DataLoader(train_ct,  batch_sampler=ct_sampler,  collate_fn=custom_collate, num_workers=4, pin_memory=True)
train_mri_loader = DataLoader(train_mri, batch_sampler=mri_sampler, collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader    = DataLoader(val_ct_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=custom_collate)
val_mri_loader   = DataLoader(val_mri_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=custom_collate)

# ========================= Run ========================= #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet_DualNorm(input_channels=1, n_classes=1).to(device)
print("✅ Model on:", next(model.parameters()).device)

# 1) BN warm-ups (CT then MRI), then freeze CT BN only
bn_warmup_ct(model, train_full, device, steps=wandb.config.bn_warmup_steps, batch_size=wandb.config.bn_warmup_bs)
bn_warmup_mri(model, train_full, device, steps=wandb.config.mri_warmup_steps, batch_size=wandb.config.mri_warmup_bs)
model.apply(freeze_ct_bn_only)

# 2) Train with separate CT/MRI loaders
train_model(model, train_ct_loader, train_mri_loader, val_ct_loader, val_mri_loader, device, num_epochs=wandb.config.epochs)
