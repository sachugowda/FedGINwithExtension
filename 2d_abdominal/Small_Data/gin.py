#!/usr/bin/env python3
"""
MedSAM3 LoRA Fine-Tuning on .npy CT/MRI data
- 3D Dice validation (per-patient volumetric, matching your 2D-UNet pipeline)
- Focal + Dice combined loss (matching your 2D-UNet loss)
- bfloat16 base model + float32 LoRA params
- Balanced CT/MRI sampling, RAM cache, W&B, gradient accumulation
"""

import os
import sys
import random
import yaml
from pathlib import Path
from collections import Counter, defaultdict
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.amp import autocast, GradScaler
from PIL import Image
from tqdm import tqdm
import wandb
import psutil

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# ====================== Paths ====================== #

MEDSAM3_REPO   = "/mnt/scratch1/sachindu/MedSAM-LoRA-GIN-FL/MedSAM3"
CONFIG_PATH    = f"{MEDSAM3_REPO}/configs/full_lora_config.yaml"
LORA_CKPT_PATH = f"{MEDSAM3_REPO}/outputs/sam3_lora_full/best_lora_weights.pt"

TRAIN_DIR   = "/mnt/scratch1/sachindu/Data/Small/liver/exp2_MRI_CT_1to1/train"
VAL_CT_DIR  = "/mnt/scratch1/sachindu/Data/Small/liver/exp2_MRI_CT_1to1/val_ct"
VAL_MRI_DIR = "/mnt/scratch1/sachindu/Data/Small/liver/exp2_MRI_CT_1to1/val_mri"
OUTPUT_DIR  = f"{MEDSAM3_REPO}/outputs/medsam3_lora_liver"

# ====================== Hyperparameters ====================== #

TEXT_PROMPT                 = "liver"
BATCH_SIZE                  = 4
GRADIENT_ACCUMULATION_STEPS = 4      # effective batch = 4 × 4 = 16
NUM_EPOCHS                  = 20
LEARNING_RATE               = 5e-5
WEIGHT_DECAY                = 0.01
USE_AMP                     = True
GRAD_CLIP_NORM              = 1.0
NUM_WORKERS                 = 4
IMAGE_SIZE                  = 256

WANDB_PROJECT  = "medsam3_liver"
WANDB_RUN_NAME = "medsam3_lora_3ddice_liver"
SEED           = 42

# ====================== Reproducibility ====================== #

os.environ["PYTHONHASHSEED"] = str(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False


# ====================== Dataset ====================== #

class CTMaskDataset(Dataset):

    def __init__(self, folder_path: str, text_prompt: str = "liver",
                 augment: bool = False, cache_in_memory: bool = True):
        self.folder_path = folder_path
        self.text_prompt = text_prompt
        self.augment     = augment

        self.file_paths = sorted([
            os.path.join(folder_path, f)
            for f in os.listdir(folder_path) if f.endswith('.npy')
        ])

        # ── RAM cache ─────────────────────────────────────────────────────
        self._cache = {}
        if cache_in_memory:
            print(f"[Cache] Loading {len(self.file_paths)} files into RAM ...")
            for fp in self.file_paths:
                data = np.load(fp, allow_pickle=True).item()
                self._cache[fp] = {
                    'image': data['image'].astype(np.float32),
                    'mask':  data['mask'].astype(np.float32),
                }
            ram_gb = psutil.virtual_memory().used / 1e9
            print(f"[Cache] Done. RAM used: {ram_gb:.1f} GB")

        # ── Modality categorisation ────────────────────────────────────────
        self.mri_slices, self.ct_slices = [], []
        self.mri_organ_slices, self.mri_non_organ_slices = [], []
        self.ct_organ_slices,  self.ct_non_organ_slices  = [], []

        for idx, fp in enumerate(self.file_paths):
            mask      = (self._cache[fp]['mask'] if fp in self._cache
                         else np.load(fp, allow_pickle=True).item()['mask'])
            filename  = os.path.basename(fp)
            has_organ = bool(np.any(mask > 0))

            if filename.startswith("MRI"):
                self.mri_slices.append(idx)
                (self.mri_organ_slices if has_organ else self.mri_non_organ_slices).append(idx)
            elif filename.startswith("CT"):
                self.ct_slices.append(idx)
                (self.ct_organ_slices if has_organ else self.ct_non_organ_slices).append(idx)
            else:
                raise ValueError(f"Cannot determine modality from: {filename}")

        self._print_stats()

    def _print_stats(self):
        def pct(n, t): return 100.0 * n / t if t > 0 else 0.0
        N = len(self.file_paths)
        print(f"\n[Dataset] {self.folder_path} | Total: {N}")
        print(f"  CT : {len(self.ct_slices):5d} ({pct(len(self.ct_slices), N):.1f}%)"
              f"  organ={len(self.ct_organ_slices)}  bg={len(self.ct_non_organ_slices)}")
        print(f"  MRI: {len(self.mri_slices):5d} ({pct(len(self.mri_slices), N):.1f}%)"
              f"  organ={len(self.mri_organ_slices)}  bg={len(self.mri_non_organ_slices)}\n")

    def __len__(self):
        return len(self.file_paths)

    @staticmethod
    def _normalize(img: np.ndarray) -> np.ndarray:
        lo, hi = img.min(), img.max()
        return (img - lo) / (hi - lo + 1e-8)

    @staticmethod
    def _augment(img, mask):
        if random.random() > 0.5:
            img  = np.fliplr(img).copy();  mask = np.fliplr(mask).copy()
        if random.random() > 0.5:
            img  = np.flipud(img).copy();  mask = np.flipud(mask).copy()
        if random.random() > 0.5:
            k    = random.choice([1, 2, 3])
            img  = np.rot90(img, k).copy(); mask = np.rot90(mask, k).copy()
        if random.random() > 0.5:
            img  = np.clip(img * random.uniform(0.8, 1.2), 0, 1)
        return img, mask

    def __getitem__(self, idx):
        fp = self.file_paths[idx]

        if fp in self._cache:
            image = self._cache[fp]['image'].copy()
            mask  = self._cache[fp]['mask'].copy()
        else:
            data  = np.load(fp, allow_pickle=True).item()
            image = data['image'].astype(np.float32)
            mask  = data['mask'].astype(np.float32)

        image = self._normalize(image)
        mask  = (mask > 0.5).astype(np.float32)

        if self.augment:
            image, mask = self._augment(image, mask)

        img_uint8 = (image * 255).astype(np.uint8)
        image_pil = Image.fromarray(np.stack([img_uint8] * 3, axis=-1))

        return {
            'image':       image_pil,
            'mask':        torch.from_numpy(mask),   # (H, W)
            'text_prompt': self.text_prompt,
            'file_path':   fp,
        }


# ====================== Balanced Sampler ====================== #

class AdaptiveDrainSampler(Sampler):

    def __init__(self, dataset: CTMaskDataset, batch_size: int):
        self.dataset    = dataset
        self.batch_size = batch_size
        self.pools = {
            'CT_Organ':     dataset.ct_organ_slices[:],
            'CT_NonOrgan':  dataset.ct_non_organ_slices[:],
            'MRI_Organ':    dataset.mri_organ_slices[:],
            'MRI_NonOrgan': dataset.mri_non_organ_slices[:],
        }
        self.originals = {k: v[:] for k, v in self.pools.items()}
        self.length    = sum(len(v) for v in self.pools.values()) // batch_size
        for k in self.pools:
            random.shuffle(self.pools[k])

    def _draw(self, key: str, n: int):
        out = []
        while n > 0:
            if not self.pools[key]:
                self.pools[key] = self.originals[key][:]
                random.shuffle(self.pools[key])
            take = min(n, len(self.pools[key]))
            out.extend(self.pools[key][:take])
            self.pools[key] = self.pools[key][take:]
            n -= take
        return out

    def __iter__(self):
        for k in self.pools:
            random.shuffle(self.pools[k])

        keys    = list(self.pools.keys())
        weights = np.array([len(self.originals[k]) for k in keys], dtype=np.float64)
        weights /= weights.sum()

        for _ in range(self.length):
            counts = np.random.multinomial(self.batch_size, weights)
            batch  = []
            for k, c in zip(keys, counts):
                batch.extend(self._draw(k, int(c)))

            has_organ = any(
                i in self.dataset.ct_organ_slices or i in self.dataset.mri_organ_slices
                for i in batch
            )
            if not has_organ:
                batch.pop()
                pool = ('MRI_Organ'
                        if len(self.originals['MRI_Organ']) >= len(self.originals['CT_Organ'])
                        else 'CT_Organ')
                batch.extend(self._draw(pool, 1))

            has_mri_bg = any(i in self.dataset.mri_non_organ_slices for i in batch)
            if not has_mri_bg and self.originals['MRI_NonOrgan']:
                batch.pop()
                batch.extend(self._draw('MRI_NonOrgan', 1))

            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.length


# ====================== Collate ====================== #

def collate_fn(batch, processor):
    images  = [item['image']       for item in batch]
    masks   = torch.stack([item['mask'] for item in batch])  # (B, H, W)
    prompts = [item['text_prompt'] for item in batch]
    paths   = [item['file_path']   for item in batch]

    inputs = processor(
        images=images,
        text=prompts,
        return_tensors="pt",
    )
    return {'inputs': inputs, 'masks': masks, 'paths': paths}


# ====================== Loss (matching your 2D-UNet) ====================== #

class CombinedLoss(nn.Module):
    """Focal + Dice loss — identical to your 2D-UNet pipeline."""

    def __init__(self, alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0):
        super().__init__()
        self.alpha        = alpha
        self.gamma        = gamma
        self.focal_weight = focal_weight
        self.register_buffer('pos_weight', torch.tensor([pos_weight]))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        logits : (B, 1, H, W)  raw pre-sigmoid
        target : (B, H, W)     binary float
        """
        logits = logits.float()
        target = target.float()
        target_4d = target.unsqueeze(1)   # (B, 1, H, W)

        # Focal loss
        bce_elem = F.binary_cross_entropy_with_logits(
            logits, target_4d, reduction='none',
            pos_weight=self.pos_weight.to(logits.device)
        )
        pt          = torch.exp(-bce_elem)
        focal_loss  = (self.focal_weight * (1 - pt) ** self.gamma * bce_elem).mean()

        # Dice loss
        prob        = torch.sigmoid(logits)
        inter       = (prob * target_4d).sum(dim=(1, 2, 3))
        union       = prob.sum(dim=(1, 2, 3)) + target_4d.sum(dim=(1, 2, 3))
        dice_loss   = (1 - (2 * inter + 1e-5) / (union + 1e-5)).mean()

        return self.alpha * focal_loss + (1 - self.alpha) * dice_loss


# ====================== 2D Dice (train logging) ====================== #

@torch.no_grad()
def dice_2d(logits: torch.Tensor, target: torch.Tensor) -> float:
    logits = logits.float()
    prob   = torch.sigmoid(logits)
    pred   = (prob > 0.5).float()                          # (B, 1, H, W)
    target = target.float().unsqueeze(1)                   # (B, 1, H, W)
    inter  = (pred * target).sum(dim=(1, 2, 3))
    union  = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice   = (2 * inter + 1e-6) / (union + 1e-6)
    return dice.mean().item()


# ====================== 3D Dice (validation) ====================== #

def dice_3d_numpy(pred: np.ndarray, gt: np.ndarray, smooth=1e-6) -> float:
    """Volumetric dice on stacked numpy arrays."""
    pred = (pred > 0.5).astype(np.float32)
    gt   = (gt   > 0.5).astype(np.float32)
    inter = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt)
    return float((2 * inter + smooth) / (union + smooth))


def compute_3d_dice(model, loader, device, processor, dataset_name="Val"):
    """
    Stacks 2D slices per patient → computes volumetric 3D Dice.
    Filename format: {MODALITY}_{patientID}_{sliceNumber}.npy
    e.g.  CT_patient001_042.npy  or  MRI_patient003_017.npy
    """
    model.eval()

    # patient_id → {slice_idx: pred_array, gt_array}
    patient_preds = defaultdict(dict)   # patient_id → {slice_no: np array}
    patient_gts   = defaultdict(dict)

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"3D Dice [{dataset_name}]", leave=False):
            masks  = batch['masks'].to(device)    # (B, H, W)
            inputs = batch['inputs']
            paths  = batch['paths']

            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)

            logits = forward_pass(model, inputs, masks, device)  # (B,1,H,W)
            probs  = torch.sigmoid(logits.float()).squeeze(1)    # (B, H, W)

            for j in range(probs.size(0)):
                filename   = os.path.basename(paths[j])          # e.g. CT_0001_042.npy
                parts      = filename.replace('.npy', '').split('_')
                # parts[0]=modality, parts[1]=patientID, parts[-1]=slice
                patient_id  = parts[1]
                slice_no    = int(parts[-1])

                patient_preds[patient_id][slice_no] = probs[j].cpu().numpy()
                patient_gts[patient_id][slice_no]   = masks[j].cpu().numpy()

    # Compute per-patient 3D Dice
    per_patient_dice = {}
    for pid in patient_preds:
        sorted_slices = sorted(patient_preds[pid].keys())
        pred_vol = np.stack([patient_preds[pid][s] for s in sorted_slices], axis=0)
        gt_vol   = np.stack([patient_gts[pid][s]   for s in sorted_slices], axis=0)
        per_patient_dice[pid] = dice_3d_numpy(pred_vol, gt_vol)

    avg_dice = float(np.mean(list(per_patient_dice.values()))) if per_patient_dice else 0.0

    print(f"\n--- {dataset_name} 3D Dice ---")
    for pid, d in sorted(per_patient_dice.items()):
        print(f"  Patient {pid}: {d:.4f}")
    print(f"  Average: {avg_dice:.4f}\n")

    return avg_dice, per_patient_dice


# ====================== Model Loading ====================== #

def load_medsam3_model(device: torch.device):
    sys.path.insert(0, MEDSAM3_REPO)
    from lora_layers import (LoRAConfig, apply_lora_to_model,
                             load_lora_weights, get_lora_parameters)

    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    lora_cfg  = cfg["lora"]
    model_cfg = cfg["model"]

    print(f"[Config] rank={lora_cfg['rank']}  alpha={lora_cfg['alpha']}"
          f"  dropout={lora_cfg['dropout']}")

    from transformers import Sam3Model, Sam3Processor
    print(f"\n[Model] Loading {model_cfg['name']} in bfloat16 ...")
    processor = Sam3Processor.from_pretrained(model_cfg["name"])
    model     = Sam3Model.from_pretrained(
        model_cfg["name"], torch_dtype=torch.bfloat16
    )

    lora_config = LoRAConfig(
        rank           = lora_cfg["rank"],
        alpha          = lora_cfg["alpha"],
        dropout        = lora_cfg["dropout"],
        target_modules = lora_cfg["target_modules"],
        apply_to_vision_encoder   = lora_cfg.get("apply_to_vision_encoder",   True),
        apply_to_text_encoder     = lora_cfg.get("apply_to_text_encoder",     True),
        apply_to_geometry_encoder = lora_cfg.get("apply_to_geometry_encoder", True),
        apply_to_detr_encoder     = lora_cfg.get("apply_to_detr_encoder",     True),
        apply_to_detr_decoder     = lora_cfg.get("apply_to_detr_decoder",     True),
        apply_to_mask_decoder     = lora_cfg.get("apply_to_mask_decoder",     True),
    )
    model = apply_lora_to_model(model, lora_config)

    # LoRA params must be float32 for stable gradients
    for name, param in model.named_parameters():
        if '.lora.' in name:
            param.data = param.data.float()

    print(f"[Weights] Loading MedSAM3 LoRA from:\n  {LORA_CKPT_PATH}")
    load_lora_weights(model, LORA_CKPT_PATH)

    # Re-cast after loading (load may restore bf16)
    for name, param in model.named_parameters():
        if '.lora.' in name:
            param.data = param.data.float()
    print("[Weights] MedSAM3 LoRA weights loaded ✅")

    lora_ids = set(id(p) for p in get_lora_parameters(model))
    for param in model.parameters():
        param.requires_grad = (id(param) in lora_ids)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[LoRA] Trainable: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)\n")

    model.to(device)
    return model, processor


# ====================== Forward Pass ====================== #

def forward_pass(model, inputs: dict, masks: torch.Tensor, device: torch.device):
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            inputs[k] = v.to(device)

    outputs = model(**inputs)

    if isinstance(outputs, dict):
        if 'segmentation_logits' in outputs:
            logits = outputs['segmentation_logits']
        elif 'pred_masks' in outputs:
            logits = outputs['pred_masks']
        else:
            raise RuntimeError(f"Unknown output keys: {list(outputs.keys())}")
    else:
        if hasattr(outputs, 'segmentation_logits') and outputs.segmentation_logits is not None:
            logits = outputs.segmentation_logits
        elif hasattr(outputs, 'pred_masks') and outputs.pred_masks is not None:
            logits = outputs.pred_masks
        else:
            raise RuntimeError(
                f"No segmentation output found. Attrs: "
                f"{[a for a in dir(outputs) if not a.startswith('_')]}"
            )

    if logits.ndim == 5:
        logits = logits[:, 0, 0:1, :, :]
    elif logits.ndim == 4 and logits.shape[1] != 1:
        logits = logits[:, 0:1, :, :]

    H, W = masks.shape[-2], masks.shape[-1]
    if logits.shape[-2:] != (H, W):
        logits = F.interpolate(logits.float(), size=(H, W),
                               mode='bilinear', align_corners=False)
    return logits   # (B, 1, H, W)


# ====================== Train Epoch ====================== #

def train_epoch(model, loader, device, criterion, optimizer, scaler,
                accum_steps, desc="Train"):
    model.train()
    total_loss, total_dice, n = 0.0, 0.0, 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc=desc, leave=False)):
        masks  = batch['masks'].to(device)
        inputs = batch['inputs']

        with autocast('cuda', dtype=torch.bfloat16, enabled=USE_AMP):
            logits = forward_pass(model, inputs, masks, device)
            loss   = criterion(logits, masks) / accum_steps

        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step + 1) % accum_steps == 0:
            if scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    GRAD_CLIP_NORM
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    GRAD_CLIP_NORM
                )
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps
        total_dice += dice_2d(logits.detach(), masks)
        n += 1

        del logits, loss
        torch.cuda.empty_cache()

    return total_loss / max(n, 1), total_dice / max(n, 1)


# ====================== Checkpointing ====================== #

def save_checkpoint(model, path: Path, epoch: int, val_dice: float):
    lora_sd = {
        k: v.cpu().clone()
        for k, v in model.state_dict().items()
        if '.lora.' in k
    }
    torch.save({'epoch': epoch, 'val_dice': val_dice, 'lora_state_dict': lora_sd}, path)
    print(f"  ✅ Saved → {path}  (val_dice={val_dice:.4f}, keys={len(lora_sd)})")


# ====================== Main ====================== #

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        config={
            "epochs":          NUM_EPOCHS,
            "batch_size":      BATCH_SIZE,
            "accum_steps":     GRADIENT_ACCUMULATION_STEPS,
            "effective_batch": BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
            "lr":              LEARNING_RATE,
            "weight_decay":    WEIGHT_DECAY,
            "lora_rank":       cfg["lora"]["rank"],
            "lora_alpha":      cfg["lora"]["alpha"],
            "text_prompt":     TEXT_PROMPT,
            "init":            "MedSAM3_best_lora",
            "val_metric":      "3D_Dice_per_patient",
        }
    )

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Model
    model, processor = load_medsam3_model(device)

    # Datasets
    print("\n[Data] Loading datasets ...")
    train_ds   = CTMaskDataset(TRAIN_DIR,   TEXT_PROMPT, augment=True,  cache_in_memory=True)
    val_ct_ds  = CTMaskDataset(VAL_CT_DIR,  TEXT_PROMPT, augment=False, cache_in_memory=True)
    val_mri_ds = CTMaskDataset(VAL_MRI_DIR, TEXT_PROMPT, augment=False, cache_in_memory=True)

    _collate = partial(collate_fn, processor=processor)

    train_sampler  = AdaptiveDrainSampler(train_ds, BATCH_SIZE)
    train_loader   = DataLoader(train_ds,   batch_sampler=train_sampler,
                                collate_fn=_collate, num_workers=NUM_WORKERS,
                                pin_memory=True)
    val_ct_loader  = DataLoader(val_ct_ds,  batch_size=BATCH_SIZE, shuffle=False,
                                collate_fn=_collate, num_workers=NUM_WORKERS,
                                pin_memory=True)
    val_mri_loader = DataLoader(val_mri_ds, batch_size=BATCH_SIZE, shuffle=False,
                                collate_fn=_collate, num_workers=NUM_WORKERS,
                                pin_memory=True)

    print(f"[Data] Train={len(train_ds)} | Val CT={len(val_ct_ds)} | Val MRI={len(val_mri_ds)}")

    # Optimiser / loss / scaler
    criterion = CombinedLoss(alpha=0.5, gamma=2.0, focal_weight=0.25, pos_weight=3.0).to(device)
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999), eps=1e-8,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
    )
    scaler    = GradScaler('cuda') if USE_AMP else None
    best_dice = 0.0

    print(f"\n{'='*65}")
    print(f"  MedSAM3 LoRA | {NUM_EPOCHS} epochs | {TEXT_PROMPT} | 3D Dice Val")
    print(f"  Effective batch = {BATCH_SIZE} × {GRADIENT_ACCUMULATION_STEPS}"
          f" = {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"{'='*65}\n")

    for epoch in range(NUM_EPOCHS):

        # ── Train ────────────────────────────────────────────────────────
        tr_loss, tr_dice_2d = train_epoch(
            model, train_loader, device, criterion, optimizer, scaler,
            accum_steps=GRADIENT_ACCUMULATION_STEPS,
            desc=f"E{epoch+1:03d}/{NUM_EPOCHS} [Train]",
        )

        # ── 3D Dice Validation ────────────────────────────────────────────
        ct_dice_3d,  ct_per_patient  = compute_3d_dice(
            model, val_ct_loader,  device, processor, dataset_name="Val CT"
        )
        mri_dice_3d, mri_per_patient = compute_3d_dice(
            model, val_mri_loader, device, processor, dataset_name="Val MRI"
        )

        avg_dice_3d = (ct_dice_3d + mri_dice_3d) / 2
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        # ── Console ───────────────────────────────────────────────────────
        print(
            f"[E{epoch+1:03d}] "
            f"Train loss={tr_loss:.4f} 2D-dice={tr_dice_2d:.4f} | "
            f"CT 3D-dice={ct_dice_3d:.4f} | MRI 3D-dice={mri_dice_3d:.4f} | "
            f"Avg 3D-dice={avg_dice_3d:.4f} | lr={lr_now:.2e}"
        )

        # ── W&B ───────────────────────────────────────────────────────────
        log_dict = {
            "epoch":             epoch + 1,
            "lr":                lr_now,
            "train/loss":        tr_loss,
            "train/dice_2d":     tr_dice_2d,
            "val_ct/dice_3d":    ct_dice_3d,
            "val_mri/dice_3d":   mri_dice_3d,
            "val/avg_dice_3d":   avg_dice_3d,
        }
        # Log per-patient dice to W&B
        for pid, d in ct_per_patient.items():
            log_dict[f"val_ct_patients/{pid}"] = d
        for pid, d in mri_per_patient.items():
            log_dict[f"val_mri_patients/{pid}"] = d
        wandb.log(log_dict)

        # ── Save best ─────────────────────────────────────────────────────
        if avg_dice_3d > best_dice:
            best_dice = avg_dice_3d
            save_checkpoint(model, Path(OUTPUT_DIR) / "best_lora.pt",
                            epoch + 1, best_dice)

        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, Path(OUTPUT_DIR) / f"lora_epoch{epoch+1:03d}.pt",
                            epoch + 1, avg_dice_3d)

    print(f"\n{'='*65}")
    print(f"  Done. Best Val 3D Dice: {best_dice:.4f}")
    print(f"  Saved to: {OUTPUT_DIR}")
    print(f"{'='*65}\n")
    wandb.finish()


if __name__ == "__main__":
    main()
