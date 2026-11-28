"""
Convert preprocessed 3D WHS volumes to 2D slices.

Input: preprocessed_data_v2/ (3D volumes: 160×160×160)
Output: preprocessed_data_v2_2d/ (2D slices: 160×160)

Each 3D volume (160×160×160) → 160 slices of (160×160)

IMPORTANT: Extracts ALL slices (both organ and non-organ).
The adaptive sampler (AdaptiveDrainSampler2D) will handle balancing
organ/non-organ slices during training, similar to FL-smalldata pipeline.
"""
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm


def extract_slices_from_volume(volume_path, label_path, output_dir, split):
    """
    Extract 2D slices from 3D volume along Z-axis (axis 0).
    
    Extracts ALL slices (both organ and non-organ) for balanced sampling.
    The adaptive sampler will handle balancing organ/non-organ slices.
    
    Args:
        volume_path: Path to 3D volume .npy file (shape: 160×160×160)
        label_path: Path to 3D label .npy file (shape: 160×160×160)
        output_dir: Output directory for 2D slices
        split: 'train', 'val', or 'test'
    
    Returns:
        Number of slices extracted
    """
    # Load 3D volume and label
    volume_3d = np.load(volume_path).astype(np.float32)  # (160, 160, 160)
    label_3d = np.load(label_path).astype(np.int64)       # (160, 160, 160)
    
    # Parse case info from filename (e.g., "A_CT_1001.npy")
    case_id = Path(volume_path).stem
    parts = case_id.split("_")
    center_code = parts[0]      # "A", "B", "CD", "E"
    modality = parts[1]         # "CT" or "MRI"
    patient_id = parts[2] if len(parts) > 2 else ""  # "1001", "2001", etc.
    
    # Extract slices along Z-axis (axis 0)
    num_slices = volume_3d.shape[0]  # 160
    
    slices_extracted = 0
    for slice_idx in range(num_slices):
        # Extract 2D slice: (160, 160)
        slice_image = volume_3d[slice_idx, :, :].copy()  # (H, W)
        slice_label = label_3d[slice_idx, :, :].copy()    # (H, W)
        
        # Save ALL slices (both organ and non-organ)
        # The adaptive sampler will handle balancing
        
        # Create slice filename
        slice_filename = f"{case_id}_slice_{slice_idx:03d}.npy"
        
        # Save as dictionary (similar to FL-smalldata format)
        slice_data = {
            'image': slice_image,      # (160, 160) float32
            'mask': slice_label,        # (160, 160) int64
            'patient_id': patient_id,
            'case_id': case_id,
            'slice_idx': slice_idx,
            'modality': modality,
            'center': center_code,
            'split': split
        }
        
        # Save slice
        output_path = output_dir / slice_filename
        np.save(output_path, slice_data)
        slices_extracted += 1
    
    return slices_extracted


def convert_all_volumes_to_slices(input_data_dir, output_data_dir):
    """
    Convert all 3D volumes to 2D slices.
    
    Extracts ALL slices (both organ and non-organ) for balanced sampling.
    The adaptive sampler will handle balancing organ/non-organ slices.
    
    Args:
        input_data_dir: Path to preprocessed_data_v2/
        output_data_dir: Path to preprocessed_data_v2_2d/
    """
    input_dir = Path(input_data_dir)
    output_dir = Path(output_data_dir)
    
    splits = ['train', 'val', 'test']
    
    total_slices = 0
    total_volumes = 0
    
    for split in splits:
        print(f"\n{'='*60}")
        print(f"Processing {split.upper()} split...")
        print(f"{'='*60}")
        
        # Input paths
        input_images_dir = input_dir / split / "images"
        input_labels_dir = input_dir / split / "labels"
        
        if not input_images_dir.exists():
            print(f"⚠️ Warning: {input_images_dir} does not exist, skipping...")
            continue
        
        # Output path (all slices in one folder per split)
        output_split_dir = output_dir / split
        output_split_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all volume files
        volume_files = sorted(input_images_dir.glob("*.npy"))
        
        if len(volume_files) == 0:
            print(f"⚠️ Warning: No volume files found in {input_images_dir}")
            continue
        
        print(f"Found {len(volume_files)} volumes")
        
        split_slices = 0
        split_volumes = 0
        
        for volume_path in tqdm(volume_files, desc=f"Extracting slices from {split}"):
            case_id = volume_path.stem
            label_path = input_labels_dir / f"{case_id}.npy"
            
            if not label_path.exists():
                print(f"⚠️ Warning: Label not found for {case_id}")
                continue
            
            # Extract slices (ALL slices - both organ and non-organ)
            num_slices = extract_slices_from_volume(
                volume_path, 
                label_path, 
                output_split_dir, 
                split
            )
            split_slices += num_slices
            split_volumes += 1
        
        total_slices += split_slices
        total_volumes += split_volumes
        
        print(f"✅ {split}: Extracted {split_slices} slices from {split_volumes} volumes")
        print(f"   Output directory: {output_split_dir}")
    
    print(f"\n{'='*60}")
    print(f"✅ CONVERSION COMPLETE!")
    print(f"   Total volumes processed: {total_volumes}")
    print(f"   Total slices extracted: {total_slices}")
    print(f"   Output directory: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Paths
    input_data_dir = "/mnt/scratch1/sachindu/CARE2025_WHS/preprocessed_data_v2"
    output_data_dir = "/mnt/scratch1/sachindu/CARE2025_WHS_2D/preprocessed_data_v2_2d"
    
    print("="*60)
    print("WHS 3D → 2D Slice Extraction")
    print("="*60)
    print(f"Input:  {input_data_dir}")
    print(f"Output: {output_data_dir}")
    print("="*60)
    
    convert_all_volumes_to_slices(
        input_data_dir, 
        output_data_dir
        # Note: Extracts ALL slices (both organ and non-organ)
        # The adaptive sampler will handle balancing organ/non-organ slices
    )
