# ------------------------- CONFIG: EDIT THESE PATHS -------------------------
MODEL_CKPT = "/mnt/scratch1/sachindu/AllData-Central/checkpoints/gb/gin/best_model.pth"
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