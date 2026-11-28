# =============================================================================
# src/dataset.py - 2D Dataset & DataLoader with Balanced Sampling
# =============================================================================
import random
import numpy as np
import pickle
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import torch
from torch.utils.data import Dataset, DataLoader, Sampler


class WHSDataset2D(Dataset):
    """
    2D Dataset for Whole Heart Segmentation

    Loads 2D slices extracted from 3D volumes.
    Each slice is saved as a dictionary with 'image', 'mask', and metadata.

    Uses caching to speed up dataset loading on subsequent runs.
    """

    def __init__(
        self,
        data_dir,
        split="train",
        centers=None,
        modalities=None,
        augment=False,
        use_cache=True,
        cache_dir=None,
    ):
        """
        Args:
            data_dir: Path to preprocessed_data_v2_2d
            split: "train", "val", or "test"
            centers: List of center codes to include (e.g., ["A", "B", "CD"])
                     If None, include all centers in the split
            modalities: List of modalities to include (e.g., ["CT", "MRI"])
                        If None, include all modalities
            augment: Whether to apply 2D data augmentation
            use_cache: Whether to use cached dataset metadata (default: True)
            cache_dir: Directory to store cache files (default: data_dir/.cache)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment
        self.centers = centers
        self.modalities = modalities
        self.use_cache = use_cache

        # Setup cache directory
        if cache_dir is None:
            self.cache_dir = self.data_dir / ".cache"
        else:
            self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Generate cache key based on parameters
        cache_key = self._generate_cache_key()
        cache_path = self.cache_dir / f"dataset_{cache_key}.pkl"

        # Try to load from cache
        if self.use_cache and cache_path.exists():
            try:
                print(f"📦 Loading dataset from cache: {cache_path.name}")
                with open(cache_path, "rb") as f:
                    cached_data = pickle.load(f)

                # Verify cache is still valid
                if self._validate_cache(cached_data):
                    self.samples = cached_data["samples"]
                    self.ct_organ_slices = cached_data["ct_organ_slices"]
                    self.ct_non_organ_slices = cached_data["ct_non_organ_slices"]
                    self.mri_organ_slices = cached_data["mri_organ_slices"]
                    self.mri_non_organ_slices = cached_data["mri_non_organ_slices"]
                    self.modality_counts = cached_data["modality_counts"]
                    self.center_counts = cached_data["center_counts"]

                    print(f"✅ Dataset loaded from cache ({len(self.samples)} slices)")
                    self._print_statistics()
                    return
                else:
                    print("⚠️ Cache invalid, rebuilding dataset...")
            except Exception as e:
                print(f"⚠️ Failed to load cache: {e}, rebuilding dataset...")

        # Build dataset from scratch
        print(f"🔨 Building dataset (this may take a moment)...")
        self._build_dataset()

        # Save to cache
        if self.use_cache:
            try:
                cache_data = {
                    "samples": self.samples,
                    "ct_organ_slices": self.ct_organ_slices,
                    "ct_non_organ_slices": self.ct_non_organ_slices,
                    "mri_organ_slices": self.mri_organ_slices,
                    "mri_non_organ_slices": self.mri_non_organ_slices,
                    "modality_counts": self.modality_counts,
                    "center_counts": self.center_counts,
                    "data_dir": str(self.data_dir),
                    "split": self.split,
                    "centers": self.centers,
                    "modalities": self.modalities,
                }
                with open(cache_path, "wb") as f:
                    pickle.dump(cache_data, f)
                print(f"💾 Dataset cached to: {cache_path.name}")
            except Exception as e:
                print(f"⚠️ Failed to save cache: {e}")

    def _generate_cache_key(self):
        """Generate a unique cache key based on dataset parameters."""
        key_str = f"{self.split}_{self.centers}_{self.modalities}_{self.data_dir}"
        return hashlib.md5(key_str.encode()).hexdigest()[:16]

    def _validate_cache(self, cached_data):
        """Validate that cached data is still valid."""
        if cached_data.get("data_dir") != str(self.data_dir):
            return False
        if cached_data.get("split") != self.split:
            return False
        if cached_data.get("centers") != self.centers:
            return False
        if cached_data.get("modalities") != self.modalities:
            return False

        split_dir = self.data_dir / self.split
        if not split_dir.exists():
            return False

        if len(cached_data["samples"]) > 0:
            sample_path = Path(cached_data["samples"][0]["slice_path"])
            if not sample_path.exists():
                return False

        return True

    def _build_dataset(self):
        """Build dataset from scratch by loading all slice files."""
        split_dir = self.data_dir / self.split
        if not split_dir.exists():
            raise ValueError(f"Split directory does not exist: {split_dir}")

        self.samples = []

        for slice_file in sorted(split_dir.glob("*.npy")):
            try:
                slice_data = np.load(slice_file, allow_pickle=True).item()

                case_id = slice_data.get("case_id", slice_file.stem)
                center_code = slice_data.get("center", "")
                modality = slice_data.get("modality", "")
                patient_id = slice_data.get("patient_id", "")
                slice_idx = slice_data.get("slice_idx", 0)

                # Filter by centers
                if self.centers is not None and center_code not in self.centers:
                    continue

                # Filter by modalities
                if self.modalities is not None and modality not in self.modalities:
                    continue

                self.samples.append(
                    {
                        "slice_path": str(slice_file),
                        "case_id": case_id,
                        "patient_id": patient_id,
                        "slice_idx": slice_idx,
                        "center": center_code,
                        "modality": modality,
                    }
                )
            except Exception as e:
                print(f"⚠️ Warning: Failed to load {slice_file}: {e}")
                continue

        # Categorize slices for balanced sampling
        self.ct_organ_slices = []
        self.ct_non_organ_slices = []
        self.mri_organ_slices = []
        self.mri_non_organ_slices = []

        print("   Categorizing slices...")
        for idx, sample in enumerate(self.samples):
            try:
                slice_data = np.load(sample["slice_path"], allow_pickle=True).item()
                mask = slice_data.get("mask", None)
                modality = sample["modality"]

                if mask is None:
                    continue

                has_organ = np.any(mask > 0)

                if modality == "CT":
                    if has_organ:
                        self.ct_organ_slices.append(idx)
                    else:
                        self.ct_non_organ_slices.append(idx)
                elif modality == "MRI":
                    if has_organ:
                        self.mri_organ_slices.append(idx)
                    else:
                        self.mri_non_organ_slices.append(idx)
            except Exception as e:
                print(f"⚠️ Warning: Failed to categorize slice {idx}: {e}")
                continue

        # Statistics
        self.modality_counts = defaultdict(int)
        self.center_counts = defaultdict(int)
        for s in self.samples:
            self.modality_counts[s["modality"]] += 1
            self.center_counts[s["center"]] += 1

        self._print_statistics()

    def _print_statistics(self):
        """Print dataset statistics."""
        print(f"\n📂 WHSDataset2D - {self.split.upper()}")
        print(f"   Total slices: {len(self.samples)}")
        print(f"   Centers: {dict(self.center_counts)}")
        print(f"   Modalities: {dict(self.modality_counts)}")
        print(f"   CT Organ: {len(self.ct_organ_slices)}, CT Non-Organ: {len(self.ct_non_organ_slices)}")
        print(f"   MRI Organ: {len(self.mri_organ_slices)}, MRI Non-Organ: {len(self.mri_non_organ_slices)}")

    def __len__(self):
        return len(self.samples)

    def _augment(self, image, label):
        """Apply 2D augmentation."""
        # Random flip along each axis
        if random.random() > 0.5:
            image = np.flip(image, axis=0).copy()
            label = np.flip(label, axis=0).copy()
        if random.random() > 0.5:
            image = np.flip(image, axis=1).copy()
            label = np.flip(label, axis=1).copy()

        # Random 90-degree rotation
        if random.random() > 0.5:
            k = random.randint(1, 3)
            image = np.rot90(image, k).copy()
            label = np.rot90(label, k).copy()

        # Random intensity augmentation (only for image)
        if random.random() > 0.5:
            scale = random.uniform(0.9, 1.1)
            shift = random.uniform(-0.1, 0.1)
            image = image * scale + shift

        return image, label

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load slice data
        slice_data = np.load(sample["slice_path"], allow_pickle=True).item()

        image = slice_data["image"].astype(np.float32)  # (H, W)
        label = slice_data["mask"].astype(np.int64)  # (H, W)

        # Apply augmentation
        if self.augment:
            image, label = self._augment(image, label)

        # Convert to tensor: (H, W) -> (1, H, W)
        image = torch.from_numpy(image.copy()).unsqueeze(0)
        label = torch.from_numpy(label.copy())

        return {
            "image": image,
            "label": label,
            "case_id": sample["case_id"],
            "patient_id": sample["patient_id"],
            "slice_idx": sample["slice_idx"],
            "modality": sample["modality"],
            "center": sample["center"],
        }


class AdaptiveDrainSampler2D(Sampler):
    """
    Balanced sampler for 2D WHS slices.

    Balances Organ vs NonOrgan slices (CT + MRI).
    Ensures at least 1 Organ and 1 NonOrgan slice per batch.
    """

    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

        all_organ_slices = dataset.ct_organ_slices + dataset.mri_organ_slices
        all_non_organ_slices = dataset.ct_non_organ_slices + dataset.mri_non_organ_slices

        self.buckets = {
            "Organ": all_organ_slices[:],
            "NonOrgan": all_non_organ_slices[:],
        }
        self.original_pools = {k: v[:] for k, v in self.buckets.items()}
        self.length = max(1, len(dataset) // batch_size)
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

    def _label_counts(self, indices):
        label_counter = Counter()
        for idx in indices:
            if idx in self.dataset.ct_organ_slices or idx in self.dataset.mri_organ_slices:
                label_counter["Organ"] += 1
            elif idx in self.dataset.ct_non_organ_slices or idx in self.dataset.mri_non_organ_slices:
                label_counter["NonOrgan"] += 1
        return label_counter

    def __iter__(self):
        self._shuffle_all()

        total_organ = len(self.original_pools["Organ"])
        total_non = len(self.original_pools["NonOrgan"])
        if total_organ + total_non == 0:
            for _ in range(self.length):
                yield []
            return

        weights = np.array([total_organ, total_non], dtype=np.float32)
        weights /= weights.sum()

        for _ in range(self.length):
            counts = np.random.multinomial(self.batch_size, weights)
            batch = []

            batch.extend(self._draw("Organ", counts[0]))
            batch.extend(self._draw("NonOrgan", counts[1]))

            # Ensure at least 1 Organ and 1 NonOrgan per batch
            label_map = self._label_counts(batch)
            if label_map["Organ"] < 1 and self.original_pools["Organ"]:
                batch.pop()
                batch += self._draw("Organ", 1)
            if label_map["NonOrgan"] < 1 and self.original_pools["NonOrgan"]:
                batch.pop()
                batch += self._draw("NonOrgan", 1)

            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.length


def get_dataloader(dataset, batch_size, shuffle=True, num_workers=4, use_balanced_sampler=False):
    """
    Create DataLoader with optional balanced sampling.

    Args:
        dataset: WHSDataset2D instance
        batch_size: Batch size
        shuffle: Whether to shuffle (ignored if use_balanced_sampler=True)
        num_workers: Number of worker processes
        use_balanced_sampler: If True, use AdaptiveDrainSampler2D
    """
    if use_balanced_sampler and isinstance(dataset, WHSDataset2D):
        sampler = AdaptiveDrainSampler2D(dataset, batch_size)
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
    else:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )


def clear_dataset_cache(data_dir=None, cache_dir=None):
    """
    Clear all dataset cache files.
    """
    if data_dir is None:
        from .config import Config

        data_dir = Config.DATA_DIR

    if cache_dir is None:
        cache_dir = Path(data_dir) / ".cache"
    else:
        cache_dir = Path(cache_dir)

    if cache_dir.exists():
        cache_files = list(cache_dir.glob("dataset_*.pkl"))
        if cache_files:
            for cache_file in cache_files:
                cache_file.unlink()
            print(f"✅ Cleared {len(cache_files)} cache file(s) from {cache_dir}")
        else:
            print(f"ℹ️  No cache files found in {cache_dir}")
    else:
        print(f"ℹ️  Cache directory does not exist: {cache_dir}")


if __name__ == "__main__":
    from .config import Config

    print("First load (will build and cache):")
    dataset = WHSDataset2D(
        Config.DATA_DIR,
        split="train",
        centers=None,
        modalities=None,
        augment=True,
    )

    print(f"\nTotal samples: {len(dataset)}")

    sample = dataset[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Label shape: {sample['label'].shape}")
    print(f"Case ID: {sample['case_id']}")
    print(f"Modality: {sample['modality']}")

