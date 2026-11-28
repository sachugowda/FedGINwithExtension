# ------------------------- CONFIG: EDIT THESE PATHS -------------------------
MODEL_CKPT = "/mnt/scratch1/sachindu/AllData-Central/checkpoints/gb/gin_ssc/best_model.pth"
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

# ========================= 1. SSC 2D Module (Feature Extractor) =========================
def filter1D_2d(img, weight, dim, padding_mode="replicate"):
    """ 1D filtering for 2D images (used for Gaussian smoothing) """
    B, C, H, W = img.shape
    N = weight.shape[0]
    padding = [0, 0, 0, 0]
    if dim == 0: padding[2] = N // 2; padding[3] = N // 2; view_shape = (1, 1, N, 1)
    elif dim == 1: padding[0] = N // 2; padding[1] = N // 2; view_shape = (1, 1, 1, N)
    return F.conv2d(F.pad(img.view(B * C, 1, H, W), padding, mode=padding_mode), weight.view(view_shape)).view(B, C, H, W)

def smooth_2d(img, sigma):
    """ Applies Gaussian smoothing to 2D image patches """
    device = img.device; sigma = torch.tensor([sigma], device=device)
    N = torch.ceil(sigma * 3.0 / 2.0).long().item() * 2 + 1
    weight = torch.exp(-torch.pow(torch.linspace(-(N // 2), N // 2, N, device=device), 2) / (2 * torch.pow(sigma, 2)))
    weight /= weight.sum()
    return filter1D_2d(filter1D_2d(img, weight, 0), weight, 1)

class SSC2D(nn.Module):
    def __init__(self, delta=1, sigma=1, randn_weighting=0.0):
        super().__init__()
        self.delta = delta; self.sigma = sigma; self.randn_weighting = randn_weighting
        self.out_channels = 4
        # Define 4-neighborhood kernels
        mshift1 = torch.zeros((4, 1, 3, 3)); mshift2 = torch.zeros((4, 1, 3, 3))
        idx_top, idx_right, idx_bottom, idx_left = 1, 5, 7, 3
        mshift1[0].view(-1)[idx_top] = 1; mshift2[0].view(-1)[idx_right] = 1
        mshift1[1].view(-1)[idx_right] = 1; mshift2[1].view(-1)[idx_bottom] = 1
        mshift1[2].view(-1)[idx_bottom] = 1; mshift2[2].view(-1)[idx_left] = 1
        mshift1[3].view(-1)[idx_left] = 1; mshift2[3].view(-1)[idx_top] = 1
        self.register_buffer('mshift1', mshift1); self.register_buffer('mshift2', mshift2)
        self.rpad = nn.ReplicationPad2d(delta)

    def forward(self, img):
        # Compute differences
        edge_selection = F.conv2d(self.rpad(img), self.mshift1, dilation=self.delta) - F.conv2d(self.rpad(img), self.mshift2, dilation=self.delta)
        # Smooth SSD
        ssd = smooth_2d(edge_selection**2, self.sigma)
        # Normalize
        mind = ssd - torch.min(ssd, 1, keepdim=True)[0]
        mind_var = torch.clamp(torch.mean(mind, 1, keepdim=True), mind.mean() * 0.001, mind.mean() * 1000)
        return torch.exp(-(mind / mind_var))

# ========================= 2. Inference Wrapper =========================
class InferenceModel(nn.Module):
    """
    Wraps the SSC Preprocessing and the UNet into one pipeline.
    Input: Raw 1-channel Image
    Output: Segmentation Mask
    """
    def __init__(self, ssc_module, unet_model):
        super().__init__()
        self.ssc = ssc_module
        self.unet = unet_model
        
    def forward(self, x):
        # 1. Raw Image -> Structural Features (1ch -> 4ch)
        x_struct = self.ssc(x)
        # 2. Structural Features -> Segmentation
        pred = self.unet(x_struct)
        return pred

# ========================= 3. UNet (Updated for 4 channels) =========================
class UNet(nn.Module):
    # NOTE: input_channels defaults to 4 for SSC
    def __init__(self, input_channels=4, n_classes=1):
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
        return nn.Sequential(self.double_conv(in_channels, out_channels), nn.MaxPool2d(kernel_size=2, stride=2))

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2), self.double_conv(out_channels * 2, out_channels))

    def forward(self, x):
        enc1 = self.enc1(x); enc2 = self.enc2(enc1); enc3 = self.enc3(enc2); bottleneck = self.bottleneck(enc3)
        dec3 = self.upconv3[1](torch.cat((F.interpolate(self.upconv3[0](bottleneck), size=enc3.shape[2:], mode="bilinear", align_corners=False), enc3), dim=1))
        dec2 = self.upconv2[1](torch.cat((F.interpolate(self.upconv2[0](dec3), size=enc2.shape[2:], mode="bilinear", align_corners=False), enc2), dim=1))
        dec1 = self.upconv1[1](torch.cat((F.interpolate(self.upconv1[0](dec2), size=enc1.shape[2:], mode="bilinear", align_corners=False), enc1), dim=1))
        return F.interpolate(self.out_layer(dec1), size=x.shape[2:], mode="bilinear", align_corners=False)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            if m.bias is not None: nn.init.zeros_(m.bias)

# ========================= Dataset & Utils =========================
class TestMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
        self.file_paths.sort()
    def __len__(self): return len(self.file_paths)
    def __getitem__(self, idx):
        data = np.load(self.file_paths[idx], allow_pickle=True).item()
        img = torch.tensor(data['image'].astype(np.float32)).unsqueeze(0)
        mask = torch.tensor(data['mask'].astype(np.float32)).unsqueeze(0)
        return img, mask, self.file_paths[idx]

def parse_patient_and_slice(file_path):
    fname = os.path.basename(file_path)
    stem = fname[:-4] if fname.endswith('.npy') else os.path.splitext(fname)[0]
    parts = stem.split('_')
    modality_token = parts[0].upper() if len(parts) > 0 else ""
    modality = 'CT' if modality_token.startswith('CT') else ('MRI' if modality_token.startswith('MRI') else modality_token)
    dataset = parts[1] if len(parts) > 1 else ""
    patient = parts[2] if len(parts) > 2 else ""
    slice_num = None
    if 'slice' in parts:
        i = parts.index('slice')
        if i + 1 < len(parts): 
            try: slice_num = int(parts[i + 1])
            except ValueError: pass
    if slice_num is None:
        for p in reversed(parts):
            if p.isdigit(): slice_num = int(p); break
    patient_id = f"{dataset}_{patient}" if dataset and patient else (patient or stem)
    return modality, patient_id, slice_num

def dice_coefficient_3d(pred, true, smooth=1e-6):
    pred = (pred > 0.5).astype(np.float32); true = (true > 0.5).astype(np.float32)
    intersection = np.sum(pred * true); union = np.sum(pred) + np.sum(true)
    return (2.0 * intersection + smooth) / (union + smooth)

# ========================= Loading Logic =========================
def _clean_state_dict_keys(state_dict):
    if not state_dict: return state_dict
    sample_key = next(iter(state_dict.keys()))
    if sample_key.startswith('module.'): return {k[len('module.'):]: v for k, v in state_dict.items()}
    return state_dict

def load_model_pipeline(model_ckpt, device):
    # 1. Initialize SSC (No weights to load, purely functional with buffers)
    ssc = SSC2D(delta=1, sigma=1).to(device)
    
    # 2. Initialize UNet with 4 INPUT CHANNELS
    unet = UNet(input_channels=4, n_classes=1).to(device)
    
    # 3. Load weights into UNet
    # Note: The checkpoint likely contains only the UNet weights because we saved 'model.state_dict()'
    # in the training script where 'model' was the UNet.
    print(f"Loading weights from: {model_ckpt}")
    state = torch.load(model_ckpt, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state: state = state['state_dict']
    state = _clean_state_dict_keys(state)
    
    # Verify compatibility
    try:
        unet.load_state_dict(state, strict=True)
    except RuntimeError as e:
        print("Warning: Strict loading failed. This might happen if SSC buffers were saved in the checkpoint.")
        print("Attempting to load matching keys only...")
        unet.load_state_dict(state, strict=False)
    
    # 4. Wrap them together
    inference_model = InferenceModel(ssc, unet)
    inference_model.eval()
    return inference_model

@torch.no_grad()
def run_test_on_dir(model, test_dir, device, batch_size=8, num_workers=2):
    ds = TestMaskDataset(test_dir)
    if len(ds) == 0: return OrderedDict(), OrderedDict()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    patients = defaultdict(lambda: {"slices": {}, "gt_slices": {}, "img_slices": {}, "modality": None})
    
    model.eval()
    for images, masks, paths in dl:
        images = images.to(device, non_blocking=True)
        
        # Forward pass (Image -> SSC -> UNet -> Logits)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        masks_np = masks.numpy()
        imgs_np = images.cpu().numpy()

        for j in range(len(paths)):
            modality, pid, sidx = parse_patient_and_slice(paths[j])
            patients[pid]["modality"] = modality
            patients[pid]["slices"][sidx] = probs[j, 0]
            patients[pid]["gt_slices"][sidx] = masks_np[j, 0]
            patients[pid]["img_slices"][sidx] = imgs_np[j, 0]

    patient_dice = OrderedDict()
    for pid in sorted(patients.keys()):
        pdata = patients[pid]
        idxs = sorted(pdata["slices"].keys())
        if len(idxs) == 0: continue
        pred_vol = np.stack([pdata["slices"][k] for k in idxs], axis=0)
        gt_vol = np.stack([pdata["gt_slices"][k] for k in idxs], axis=0)
        dsc = dice_coefficient_3d(pred_vol, gt_vol)
        patient_dice[pid] = (dsc, pdata["modality"])
    return patient_dice, patients

# ========================= Visualization =========================
def select_middle_organ_slice(pdata):
    organ_idxs = [k for k, gt in pdata["gt_slices"].items() if np.sum(gt) > 0]
    if not organ_idxs: return None
    organ_idxs.sort()
    mid = organ_idxs[len(organ_idxs) // 2]
    return pdata["img_slices"][mid], pdata["gt_slices"][mid], pdata["slices"][mid]

def build_vis_samples(patients_dict, scores_dict, max_n=5):
    eligible = []
    for pid, pdata in patients_dict.items():
        sample = select_middle_organ_slice(pdata)
        if sample is not None:
            dice, _mod = scores_dict.get(pid, (np.nan, ""))
            eligible.append((pid, sample, dice))
    random.shuffle(eligible)
    chosen = eligible[:min(max_n, len(eligible))]
    return {pid: (sample[0], sample[1], sample[2], dice) for pid, sample, dice in chosen}

def visualize_samples(samples_dict, title, pipeline, device):
    """
    Updated visualization to show SSC features (What the model sees)
    """
    if len(samples_dict) == 0:
        print(f"No patients with organ slices to visualize for {title}.")
        return
    
    # We need the pipeline (SSC module) to visualize the features
    ssc_module = pipeline.ssc
    
    nrows, ncols = len(samples_dict), 4 # Added column for SSC
    plt.figure(figsize=(4 * ncols, 3.5 * nrows))
    
    for i, (pid, (img, gt, pred, dice)) in enumerate(samples_dict.items()):
        pred_bin = (pred > 0.5).astype(np.float32)
        
        # 1. Original Image
        ax = plt.subplot(nrows, ncols, i * ncols + 1)
        ax.imshow(img, cmap='gray'); ax.set_title(f"{pid}: Original"); ax.axis('off')

        # 2. SSC Feature (Generate on the fly for viz)
        img_tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(device) # [1,1,H,W]
        with torch.no_grad():
            ssc_feat = ssc_module(img_tensor) # [1,4,H,W]
        # Show 1st channel of SSC using a heatmap
        ax = plt.subplot(nrows, ncols, i * ncols + 2)
        ax.imshow(ssc_feat[0, 0].cpu().numpy(), cmap='jet')
        ax.set_title("SSC Feature (Ch 0)"); ax.axis('off')

        # 3. GT
        ax = plt.subplot(nrows, ncols, i * ncols + 3)
        ax.imshow(gt, cmap='gray'); ax.set_title("GT Mask"); ax.axis('off')

        # 4. Prediction
        ax = plt.subplot(nrows, ncols, i * ncols + 4)
        ax.imshow(pred_bin, cmap='gray'); ax.set_title(f"Pred (Dice {dice:.3f})"); ax.axis('off')
        
    plt.suptitle(title, y=1.02, fontsize=14)
    plt.tight_layout()
    plt.show()

def print_scores(scores, title):
    if not scores: print(f"{title}: No patients found."); return
    print(f"\n{title}:")
    for pid, (d, mod) in scores.items(): print(f"  Patient {pid} [{mod}]: Dice = {d:.4f}")
    avg = np.mean([d for d, _ in scores.values()])
    print(f"  Average {title} Dice: {avg:.4f}")

# ========================= Main =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Reproducibility
random.seed(123); np.random.seed(123); torch.manual_seed(123)

# Load GIN+SSC Model
model_pipeline = load_model_pipeline(MODEL_CKPT, device)

# Test
ct_scores, ct_patients = run_test_on_dir(model_pipeline, TEST_CT_DIR, device, batch_size=8)
mri_scores, mri_patients = run_test_on_dir(model_pipeline, TEST_MRI_DIR, device, batch_size=8)

print_scores(ct_scores, "CT Patients")
print_scores(mri_scores, "MRI Patients")

# Visualize (Passing model_pipeline to generate SSC features for display)
ct_vis = build_vis_samples(ct_patients, ct_scores, max_n=5)
mri_vis = build_vis_samples(mri_patients, mri_scores, max_n=5)

visualize_samples(ct_vis, "CT: GIN+SSC Predictions", model_pipeline, device)
visualize_samples(mri_vis, "MRI: GIN+SSC Predictions", model_pipeline, device)