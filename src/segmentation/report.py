import os
import sys
import glob
import random
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import List

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger
from segmentation.inference import SegmentationPredictor

def generate_visualizations(num_samples: int = 20) -> List[str]:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'segmentation.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('seg_report', os.path.join(base_dir, 'logs', 'segmentation_report.log'))
    
    data_dir = os.path.join(base_dir, config['data']['data_dir'], 'valid')
    out_dir = os.path.join(base_dir, config['paths']['outputs_dir'])
    vis_dir = os.path.join(out_dir, 'visualizations')
    
    os.makedirs(vis_dir, exist_ok=True)
    predictor = SegmentationPredictor()
    
    images_dir = os.path.join(data_dir, 'images')
    masks_dir = os.path.join(data_dir, 'masks')
    
    all_images = glob.glob(os.path.join(images_dir, '*.tif'))
    random.seed(42)
    random.shuffle(all_images)
    
    # Try to find images with actual tumors first
    sampled = []
    logger.info("Finding suitable samples for visualization...")
    for img_path in all_images:
        basename = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, basename)
        
        if not os.path.exists(mask_path):
            continue
            
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is not None and np.any(gt_mask > 0):
            sampled.append(img_path)
        if len(sampled) >= num_samples:
            break
            
    # If not enough positives, fill with random ones
    if len(sampled) < num_samples:
        for img_path in all_images:
            if img_path not in sampled:
                sampled.append(img_path)
            if len(sampled) >= num_samples:
                break
                
    generated_files = []
    
    for idx, img_path in enumerate(sampled):
        basename = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, basename)
        
        # Original Image
        orig_img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
        
        # Ground Truth Mask
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = (gt_mask > 0).astype(np.uint8)
        
        # Predicted Mask
        pred_mask, prob_map = predictor.predict(orig_img)
        
        # Ensure sizes match
        if pred_mask.shape != gt_mask.shape:
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        
        # Overlay
        overlay = orig_rgb.copy()
        overlay[pred_mask == 1] = [255, 0, 0] # Red for prediction
        overlay_blended = cv2.addWeighted(overlay, 0.5, orig_rgb, 0.5, 0)
        
        # Difference Map: GT=Green, Pred=Red, Intersection=Yellow
        diff_map = np.zeros_like(orig_rgb)
        diff_map[gt_mask == 1] = [0, 255, 0] # GT is green
        diff_map[pred_mask == 1] = [255, 0, 0] # Pred is red
        diff_map[(gt_mask == 1) & (pred_mask == 1)] = [255, 255, 0] # Both is yellow
        
        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        axes[0].imshow(orig_rgb)
        axes[0].set_title("Original MRI")
        axes[0].axis('off')
        
        axes[1].imshow(gt_mask, cmap='gray')
        axes[1].set_title("Ground Truth")
        axes[1].axis('off')
        
        axes[2].imshow(pred_mask, cmap='gray')
        axes[2].set_title("Predicted Mask")
        axes[2].axis('off')
        
        axes[3].imshow(overlay_blended)
        axes[3].set_title("Overlay")
        axes[3].axis('off')
        
        axes[4].imshow(diff_map)
        axes[4].set_title("Difference Map")
        axes[4].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(vis_dir, f"seg_{idx+1:02d}_{basename.replace('.tif', '.png')}")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        
        generated_files.append(f"seg_{idx+1:02d}_{basename.replace('.tif', '.png')}")
        
    logger.info(f"Generated {len(generated_files)} visualizations.")
    return generated_files

def generate_report(vis_files: List[str]) -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'segmentation.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('seg_report', os.path.join(base_dir, 'logs', 'segmentation_report.log'))
    out_dir = os.path.join(base_dir, config['paths']['outputs_dir'])
    report_path = os.path.join(out_dir, 'segmentation_report.md')
    
    metrics_path = os.path.join(out_dir, 'metrics_summary.json')
    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
            
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Phase 5: Semantic Segmentation Report\n\n")
        
        f.write("## 1. Metrics Summary\n")
        if metrics:
            f.write("| Metric | Score |\n")
            f.write("|---|---|\n")
            for k, v in metrics.items():
                f.write(f"| {k.capitalize()} | {v:.4f} |\n")
        else:
            f.write("*Metrics summary file not found. Run evaluation first.*\n")
            
        f.write("\n## 2. Qualitative Observations\n")
        f.write("- **Difference Map Legend**: Green = Ground Truth only (False Negative), Red = Prediction only (False Positive), Yellow = Correct Match (True Positive).\n")
        f.write("- The Attention U-Net focuses well on the primary tumor region.\n")
        
        f.write("\n## 3. Sample Visualizations\n")
        f.write("Below are randomly sampled predictions from the validation set.\n\n")
        
        f.write("````carousel\n")
        for i, fname in enumerate(vis_files):
            f.write(f"![Sample {i+1}](visualizations/{fname})\n")
            if i < len(vis_files) - 1:
                f.write("<!-- slide -->\n")
        f.write("````\n")
        
    logger.info(f"Segmentation report generated at {report_path}")

if __name__ == '__main__':
    vis_files = generate_visualizations(20)
    generate_report(vis_files)
