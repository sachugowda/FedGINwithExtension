import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import random
from collections import Counter

# ======================== Reproducibility ======================== #
np.random.seed(42)
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ======================== Dataset Loader ======================== #
class CTMaskDataset(Dataset):
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.file_paths = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.npy')]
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

        self.mandatory_per_batch = {'MRI_NonOrgan': 1, 'Organ': 1}  # Ensure these at least once per batch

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

            # Sample initial batch based on proportions
            for k, c in zip(keys, counts):
                batch.extend(self._draw(k, c))

            # Ensure constraints (at least 1 MRI_NonOrgan + 1 Organ slice)
            label_map = self._label_counts(batch)

            if label_map['MRI_NonOrgan'] < 1:
                batch.pop()
                batch += self._draw('MRI_NonOrgan', 1)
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
            if idx in self.dataset.ct_organ_slices:
                label_counter['CT_Organ'] += 1
            elif idx in self.dataset.ct_non_organ_slices:
                label_counter['CT_NonOrgan'] += 1
            elif idx in self.dataset.mri_organ_slices:
                label_counter['MRI_Organ'] += 1
            elif idx in self.dataset.mri_non_organ_slices:
                label_counter['MRI_NonOrgan'] += 1
        return label_counter

    def __len__(self):
        return self.length

# ======================== Custom Collate Function ======================== #
def custom_collate(batch):
    imgs, masks, paths = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), paths

# ======================== Paths and Loaders ======================== #
train_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp2_MRI_CT_1to1/train"
val_ct_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp2_MRI_CT_1to1/val_ct"
val_mri_folder = "/mnt/scratch1/sachindu/Small_Data/spleen/exp2_MRI_CT_1to1/val_mri"

train_dataset = CTMaskDataset(train_folder)
val_ct_dataset = CTMaskDataset(val_ct_folder)
val_mri_dataset = CTMaskDataset(val_mri_folder)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation CT samples: {len(val_ct_dataset)}, Validation MRI samples: {len(val_mri_dataset)}")

batch_size = 8
train_sampler = AdaptiveDrainSampler(train_dataset, batch_size)
train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=custom_collate, num_workers=4, pin_memory=True)
val_ct_loader = DataLoader(val_ct_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
val_mri_loader = DataLoader(val_mri_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# ======================== Batch-wise Breakdown Logging ======================== #
def identify_label(idx, dataset):
    if idx in dataset.ct_organ_slices: return 'CT_Organ'
    elif idx in dataset.ct_non_organ_slices: return 'CT_NonOrgan'
    elif idx in dataset.mri_organ_slices: return 'MRI_Organ'
    elif idx in dataset.mri_non_organ_slices: return 'MRI_NonOrgan'
    return 'Unknown'

for batch_idx, batch in enumerate(train_loader):
    img_batch, mask_batch, paths = batch
    indices = [train_dataset.file_paths.index(p) for p in paths]
    labels = [identify_label(i, train_dataset) for i in indices]
    label_counts = Counter(labels)
    print(f"\nBatch {batch_idx + 1} - Image Shape: {img_batch.shape}, Mask Shape: {mask_batch.shape}")
    print(f"File Path Example: {paths[0]}")
    print(f"Label Counts: {label_counts}")
    if batch_idx >= 19:
        break
