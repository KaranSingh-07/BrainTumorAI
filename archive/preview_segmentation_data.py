import os
import glob
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'segmentation', 'train')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'segmentation', 'dataset_preview')

def preview_dataset(num_samples=10):
    os.makedirs(OUT_DIR, exist_ok=True)
    images_dir = os.path.join(DATA_DIR, 'images')
    masks_dir = os.path.join(DATA_DIR, 'masks')
    
    all_images = glob.glob(os.path.join(images_dir, '*.tif'))
    if not all_images:
        print("No images found in training set.")
        return
        
    sampled_images = random.sample(all_images, min(num_samples, len(all_images)))
    
    print(f"Generating {len(sampled_images)} visualization previews...")
    for idx, img_path in enumerate(sampled_images):
        basename = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, basename)
        
        if not os.path.exists(mask_path):
            print(f"Mask not found for {basename}")
            continue
            
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None or mask is None:
            print(f"Could not load image or mask for {basename}")
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Create overlay (red mask)
        overlay = img_rgb.copy()
        # Find where mask is positive (tumor)
        # Masks might have values 255 or 1 for tumor
        mask_bool = mask > 0
        
        # Color the tumor region in red
        overlay[mask_bool] = [255, 0, 0]
        
        # Alpha blending
        alpha = 0.5
        blended = cv2.addWeighted(overlay, alpha, img_rgb, 1 - alpha, 0)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original MRI")
        axes[0].axis('off')
        
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title("Ground Truth Mask")
        axes[1].axis('off')
        
        axes[2].imshow(blended)
        axes[2].set_title("Overlay")
        axes[2].axis('off')
        
        plt.suptitle(f"Sample: {basename}", fontsize=16)
        plt.tight_layout()
        
        save_path = os.path.join(OUT_DIR, f"preview_{idx+1:02d}_{basename.replace('.tif', '.png')}")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        
    print(f"Saved {len(sampled_images)} visualization previews to {OUT_DIR}")

def preview_positive_dataset(num_samples=10):
    pos_out_dir = os.path.join(BASE_DIR, 'outputs', 'segmentation', 'dataset_preview_positive')
    os.makedirs(pos_out_dir, exist_ok=True)
    images_dir = os.path.join(DATA_DIR, 'images')
    masks_dir = os.path.join(DATA_DIR, 'masks')
    
    all_images = glob.glob(os.path.join(images_dir, '*.tif'))
    random.shuffle(all_images)
    
    sampled_images = []
    print("Searching for tumor-positive slices...")
    for img_path in all_images:
        basename = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, basename)
        
        if not os.path.exists(mask_path):
            continue
            
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is not None and np.any(mask > 0):
            sampled_images.append(img_path)
            
        if len(sampled_images) >= num_samples:
            break
            
    print(f"Found {len(sampled_images)} positive slices. Generating visualizations...")
    for idx, img_path in enumerate(sampled_images):
        basename = os.path.basename(img_path)
        mask_path = os.path.join(masks_dir, basename)
        
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        overlay = img_rgb.copy()
        mask_bool = mask > 0
        overlay[mask_bool] = [255, 0, 0]
        
        alpha = 0.5
        blended = cv2.addWeighted(overlay, alpha, img_rgb, 1 - alpha, 0)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original MRI")
        axes[0].axis('off')
        
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title("Ground Truth Mask")
        axes[1].axis('off')
        
        axes[2].imshow(blended)
        axes[2].set_title("Overlay")
        axes[2].axis('off')
        
        plt.suptitle(f"Positive Sample: {basename}", fontsize=16)
        plt.tight_layout()
        
        save_path = os.path.join(pos_out_dir, f"preview_pos_{idx+1:02d}_{basename.replace('.tif', '.png')}")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        
    print(f"Saved {len(sampled_images)} positive visualizations to {pos_out_dir}")

if __name__ == '__main__':
    random.seed(42) # Fixed seed for reproducibility
    preview_positive_dataset(10)
