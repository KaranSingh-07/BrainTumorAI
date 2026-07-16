import os
import sys
import glob
import random
import shutil
from typing import Dict, List, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config, set_seed
from utils.logger import setup_logger

def prepare_data() -> None:
    """
    Prepares the LGG MRI segmentation dataset.
    Finds valid image-mask pairs, splits them into train/valid/test sets,
    and copies them to the standardized data/segmentation/ folder.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Setup logger
    logger = setup_logger('prepare_seg', os.path.join(base_dir, 'logs', 'prepare_segmentation.log'))
    
    config_path = os.path.join(base_dir, 'configs', 'segmentation.yaml')
    try:
        config = load_config(config_path)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return
        
    seed = config.get('training', {}).get('seed', 42)
    set_seed(seed)
    
    # Try to load paths from config, fallback to default
    source_dir = os.path.join(base_dir, 'dataset', 'lgg-mri-segmentation', 'kaggle_3m')
    dest_dir = os.path.join(base_dir, config.get('data', {}).get('data_dir', 'data/segmentation'))
    report_path = os.path.join(base_dir, config.get('paths', {}).get('outputs_dir', 'outputs/segmentation'), 'dataset_report.md')
    
    if not os.path.exists(source_dir):
        logger.error(f"Source directory {source_dir} not found.")
        return

    # Find all TCGA folders
    patient_folders = glob.glob(os.path.join(source_dir, 'TCGA_*'))
    logger.info(f"Found {len(patient_folders)} patient folders.")

    valid_pairs: List[Tuple[str, str]] = []
    missing_files: List[str] = []

    for folder in patient_folders:
        if not os.path.isdir(folder):
            continue
        
        # Get all .tif files that are NOT masks
        all_tifs = glob.glob(os.path.join(folder, '*.tif'))
        images = [f for f in all_tifs if not f.endswith('_mask.tif')]
        
        for img_path in images:
            base, ext = os.path.splitext(img_path)
            mask_path = f"{base}_mask{ext}"
            
            if os.path.exists(mask_path):
                valid_pairs.append((img_path, mask_path))
            else:
                missing_files.append(img_path)

    logger.info(f"Found {len(valid_pairs)} valid image-mask pairs.")
    if missing_files:
        logger.warning(f"Found {len(missing_files)} images without matching masks.")

    # Shuffle and split
    random.shuffle(valid_pairs)
    total = len(valid_pairs)
    train_end = int(total * 0.70)
    valid_end = int(total * 0.85)

    splits: Dict[str, List[Tuple[str, str]]] = {
        'train': valid_pairs[:train_end],
        'valid': valid_pairs[train_end:valid_end],
        'test': valid_pairs[valid_end:]
    }

    # Create directories
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    for split in ['train', 'valid', 'test']:
        os.makedirs(os.path.join(dest_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, split, 'masks'), exist_ok=True)

    # Copy and rename files
    logger.info("Copying and renaming files...")
    global_idx = 1
    for split, pairs in splits.items():
        for img_src, mask_src in pairs:
            # Consistent renaming
            new_name = f"{global_idx:06d}.tif"
            
            img_dst = os.path.join(dest_dir, split, 'images', new_name)
            mask_dst = os.path.join(dest_dir, split, 'masks', new_name)
            
            shutil.copy2(img_src, img_dst)
            shutil.copy2(mask_src, mask_dst)
            global_idx += 1

    # Generate Report
    logger.info("Generating report...")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Segmentation Dataset Report\n\n")
        f.write("## Overview\n")
        f.write(f"- **Total Valid Image-Mask Pairs:** {total}\n")
        f.write(f"- **Missing/Skipped Files:** {len(missing_files)}\n\n")
        
        f.write("## Splits\n")
        f.write(f"- **Train:** {len(splits['train'])} pairs\n")
        f.write(f"- **Validation:** {len(splits['valid'])} pairs\n")
        f.write(f"- **Test:** {len(splits['test'])} pairs\n\n")
        
        f.write("## Directory Tree structure\n")
        f.write("```\n")
        f.write("data/\n")
        f.write("└── segmentation/\n")
        for split in ['train', 'valid', 'test']:
            f.write(f"    ├── {split}/\n")
            f.write(f"    │   ├── images/  ({len(splits[split])} files)\n")
            f.write(f"    │   └── masks/   ({len(splits[split])} files)\n")
        f.write("```\n")
    
    logger.info(f"Report saved to {report_path}")
    logger.info("Dataset preparation complete.")

if __name__ == '__main__':
    prepare_data()
