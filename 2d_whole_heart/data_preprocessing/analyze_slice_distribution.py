"""
Analyze 2D slice distribution to determine optimal sampling strategy.

This script analyzes the extracted 2D slices to show:
- Total slices per split
- Organ vs Non-Organ distribution
- CT vs MRI distribution
- Combined statistics

Use this to decide whether balanced sampling is needed.
"""
import numpy as np
from pathlib import Path
from collections import defaultdict
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, desc=""):
        return iterable


def analyze_slice_distribution(data_dir):
    """
    Analyze slice distribution across all splits.
    
    Args:
        data_dir: Path to preprocessed_data_v2_2d/
    
    Returns:
        dict: Statistics for each split
    """
    data_dir = Path(data_dir)
    
    splits = ['train', 'val', 'test']
    results = {}
    
    for split in splits:
        split_dir = data_dir / split
        
        if not split_dir.exists():
            print(f"⚠️ Warning: {split_dir} does not exist, skipping...")
            continue
        
        print(f"\n{'='*60}")
        print(f"Analyzing {split.upper()} split...")
        print(f"{'='*60}")
        
        # Counters
        total_slices = 0
        organ_slices = 0
        non_organ_slices = 0
        
        ct_total = 0
        ct_organ = 0
        ct_non_organ = 0
        
        mri_total = 0
        mri_organ = 0
        mri_non_organ = 0
        
        center_counts = defaultdict(int)
        modality_counts = defaultdict(int)
        
        # Get all slice files
        slice_files = sorted(split_dir.glob("*.npy"))
        
        print(f"Found {len(slice_files)} slice files")
        
        for slice_file in tqdm(slice_files, desc=f"Processing {split}"):
            try:
                slice_data = np.load(slice_file, allow_pickle=True).item()
                
                mask = slice_data.get('mask', None)
                modality = slice_data.get('modality', '')
                center = slice_data.get('center', '')
                
                if mask is None:
                    continue
                
                total_slices += 1
                modality_counts[modality] += 1
                center_counts[center] += 1
                
                # Check if slice has any organ (any label > 0)
                has_organ = np.any(mask > 0)
                
                if has_organ:
                    organ_slices += 1
                else:
                    non_organ_slices += 1
                
                # Per modality
                if modality == "CT":
                    ct_total += 1
                    if has_organ:
                        ct_organ += 1
                    else:
                        ct_non_organ += 1
                elif modality == "MRI":
                    mri_total += 1
                    if has_organ:
                        mri_organ += 1
                    else:
                        mri_non_organ += 1
                        
            except Exception as e:
                print(f"⚠️ Warning: Failed to load {slice_file}: {e}")
                continue
        
        # Calculate percentages
        def percent(n, total):
            return 100.0 * n / total if total > 0 else 0.0
        
        # Store results
        results[split] = {
            'total_slices': total_slices,
            'organ_slices': organ_slices,
            'non_organ_slices': non_organ_slices,
            'organ_percent': percent(organ_slices, total_slices),
            'non_organ_percent': percent(non_organ_slices, total_slices),
            'ct_total': ct_total,
            'ct_organ': ct_organ,
            'ct_non_organ': ct_non_organ,
            'ct_organ_percent': percent(ct_organ, ct_total),
            'ct_non_organ_percent': percent(ct_non_organ, ct_total),
            'mri_total': mri_total,
            'mri_organ': mri_organ,
            'mri_non_organ': mri_non_organ,
            'mri_organ_percent': percent(mri_organ, mri_total),
            'mri_non_organ_percent': percent(mri_non_organ, mri_total),
            'center_counts': dict(center_counts),
            'modality_counts': dict(modality_counts),
        }
        
        # Print summary
        print(f"\n📊 {split.upper()} Split Summary:")
        print(f"   Total slices: {total_slices:,}")
        print(f"\n   Overall Distribution:")
        print(f"     Organ slices:     {organ_slices:,} ({results[split]['organ_percent']:.2f}%)")
        print(f"     Non-Organ slices: {non_organ_slices:,} ({results[split]['non_organ_percent']:.2f}%)")
        print(f"     Ratio (Non-Organ/Organ): {non_organ_slices/organ_slices:.2f}:1" if organ_slices > 0 else "     Ratio: N/A")
        
        print(f"\n   CT Distribution:")
        print(f"     Total CT:         {ct_total:,}")
        print(f"     CT Organ:         {ct_organ:,} ({results[split]['ct_organ_percent']:.2f}%)")
        print(f"     CT Non-Organ:     {ct_non_organ:,} ({results[split]['ct_non_organ_percent']:.2f}%)")
        if ct_organ > 0:
            print(f"     Ratio (CT Non-Organ/CT Organ): {ct_non_organ/ct_organ:.2f}:1")
        
        print(f"\n   MRI Distribution:")
        print(f"     Total MRI:        {mri_total:,}")
        print(f"     MRI Organ:        {mri_organ:,} ({results[split]['mri_organ_percent']:.2f}%)")
        print(f"     MRI Non-Organ:    {mri_non_organ:,} ({results[split]['mri_non_organ_percent']:.2f}%)")
        if mri_organ > 0:
            print(f"     Ratio (MRI Non-Organ/MRI Organ): {mri_non_organ/mri_organ:.2f}:1")
        
        print(f"\n   Centers: {dict(center_counts)}")
        print(f"   Modalities: {dict(modality_counts)}")
    
    return results


def print_recommendations(results):
    """Print recommendations based on the distribution"""
    print(f"\n{'='*60}")
    print("RECOMMENDATIONS")
    print(f"{'='*60}")
    
    train_results = results.get('train', {})
    
    if not train_results:
        print("⚠️ No training data found. Cannot make recommendations.")
        return
    
    organ_percent = train_results['organ_percent']
    non_organ_percent = train_results['non_organ_percent']
    ratio = train_results['non_organ_slices'] / train_results['organ_slices'] if train_results['organ_slices'] > 0 else 0
    
    print(f"\nTraining Set Distribution:")
    print(f"  Organ:     {organ_percent:.2f}%")
    print(f"  Non-Organ: {non_organ_percent:.2f}%")
    print(f"  Ratio:     {ratio:.2f}:1 (Non-Organ:Organ)")
    
    print(f"\n📋 Sampling Strategy Recommendation:")
    
    if ratio > 3.0:
        print(f"  ✅ STRONGLY RECOMMENDED: Use AdaptiveDrainSampler2D (balanced sampling)")
        print(f"     Reason: Severe imbalance ({ratio:.2f}:1). Non-organ slices significantly outnumber organ slices.")
        print(f"     Benefit: Ensures balanced batches with ≥1 organ slice per batch.")
    elif ratio > 2.0:
        print(f"  ✅ RECOMMENDED: Use AdaptiveDrainSampler2D (balanced sampling)")
        print(f"     Reason: Moderate imbalance ({ratio:.2f}:1). Balanced sampling will help.")
        print(f"     Benefit: Ensures balanced batches with ≥1 organ slice per batch.")
    elif ratio > 1.5:
        print(f"  ⚠️ OPTIONAL: Consider AdaptiveDrainSampler2D (balanced sampling)")
        print(f"     Reason: Mild imbalance ({ratio:.2f}:1). Balanced sampling may help slightly.")
        print(f"     Benefit: Ensures balanced batches, but may not be critical.")
    else:
        print(f"  ℹ️ OPTIONAL: Standard random sampling should be fine")
        print(f"     Reason: Relatively balanced ({ratio:.2f}:1). Balanced sampling may not be necessary.")
        print(f"     Note: You can still use AdaptiveDrainSampler2D for guaranteed balance.")
    
    print(f"\n💡 Usage:")
    print(f"  To use balanced sampling in experiments:")
    print(f"    use_balanced_sampler=True  # in get_dataloader()")
    print(f"  ")
    print(f"  To use standard random sampling:")
    print(f"    use_balanced_sampler=False  # in get_dataloader()")


if __name__ == "__main__":
    # Path to 2D slices directory
    data_dir = "/mnt/scratch1/sachindu/CARE2025_WHS_2D/preprocessed_data_v2_2d"
    
    print("="*60)
    print("WHS 2D Slice Distribution Analysis")
    print("="*60)
    print(f"Data directory: {data_dir}")
    print("="*60)
    
    # Check if data exists
    if not Path(data_dir).exists():
        print(f"\n⚠️ ERROR: Data directory does not exist: {data_dir}")
        print(f"\nPlease run slice extraction first:")
        print(f"  python data_preprocessing/convert_3d_to_2d_slices.py")
        exit(1)
    
    # Analyze distribution
    results = analyze_slice_distribution(data_dir)
    
    # Print recommendations
    print_recommendations(results)
    
    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")
