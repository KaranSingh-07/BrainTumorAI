import os
import sys
import shutil
import zipfile
import subprocess
from glob import glob
from PIL import Image
from sklearn.model_selection import train_test_split
import pandas as pd

# Add src to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DATA_DIR

def download_kaggle_dataset(dataset_name, download_dir):
    print(f"Downloading Kaggle dataset: {dataset_name}")
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", dataset_name, "-p", download_dir, "--unzip"], check=True)
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please ensure kaggle API credentials (kaggle.json) are configured.")
        sys.exit(1)

def verify_and_clean_images(folder_path):
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    corrupted_count = 0
    valid_images = []
    
    for root, _, files in os.walk(folder_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in valid_extensions:
                file_path = os.path.join(root, file)
                try:
                    with Image.open(file_path) as img:
                        img.verify() # Verify it's an image
                    valid_images.append(file_path)
                except Exception as e:
                    print(f"Removing corrupted image: {file_path}")
                    os.remove(file_path)
                    corrupted_count += 1
    
    print(f"Verified {len(valid_images)} images in {folder_path}. Removed {corrupted_count} corrupted files.")
    return valid_images

def organize_dataset(source_dir, dest_dir):
    print("Organizing dataset and creating splits...")
    # Find all class folders in the source directory
    class_folders = []
    for root, dirs, _ in os.walk(source_dir):
        # We consider a directory a class folder if it contains images directly
        has_images = any(f.lower().endswith(('.jpg', '.jpeg', '.png')) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f)))
        if has_images:
            class_folders.append(root)

    if not class_folders:
        print("No image folders found.")
        return

    # Gather all images and their labels
    all_images = []
    all_labels = []
    for folder in class_folders:
        label = os.path.basename(folder)
        
        # If the downloaded dataset is already split (e.g. Training/Testing/glioma), 
        # we might extract label as 'glioma' and just merge everything to re-split correctly.
        
        images = verify_and_clean_images(folder)
        all_images.extend(images)
        all_labels.extend([label] * len(images))

    if len(all_images) == 0:
        print("No valid images found to split.")
        return

    print("Performing stratified split: 70% Train, 15% Val, 15% Test")
    
    X_train, X_temp, y_train, y_temp = train_test_split(all_images, all_labels, test_size=0.3, stratify=all_labels, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    splits = {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }

    for split_name in splits.keys():
        split_dir = os.path.join(dest_dir, split_name)
        if os.path.exists(split_dir):
            print(f"Clearing existing split directory: {split_dir}")
            shutil.rmtree(split_dir)
    
    summary = []
    
    for split_name, (images, labels) in splits.items():
        split_dir = os.path.join(dest_dir, split_name)
        
        class_counts = {}
        for img_path, label in zip(images, labels):
            class_dir = os.path.join(split_dir, label)
            os.makedirs(class_dir, exist_ok=True)
            
            # Ensure unique filenames in case of duplicates from different source folders
            base_name = os.path.basename(img_path)
            dst_path = os.path.join(class_dir, base_name)
            counter = 1
            while os.path.exists(dst_path):
                name, ext = os.path.splitext(base_name)
                dst_path = os.path.join(class_dir, f"{name}_{counter}{ext}")
                counter += 1
                
            shutil.copy2(img_path, dst_path)
            
            class_counts[label] = class_counts.get(label, 0) + 1
            
        for label, count in class_counts.items():
            summary.append({'Split': split_name, 'Class': label, 'Count': count})

    print("\nDataset Summary:")
    df = pd.DataFrame(summary)
    # Sort for better readability
    df = df.sort_values(by=['Split', 'Class'])
    print(df.to_string(index=False))
    
    print(f"\nDataset setup complete. Files organized in {dest_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download and setup dataset")
    parser.add_argument("--dataset", type=str, help="Kaggle dataset name (e.g., masoudnickparvar/brain-tumor-mri-dataset)")
    parser.add_argument("--source_dir", type=str, help="Local directory containing raw data to split (if not downloading)")
    
    args = parser.parse_args()
    
    temp_dir = os.path.join(DATA_DIR, "temp_raw")
    
    if args.dataset:
        os.makedirs(temp_dir, exist_ok=True)
        download_kaggle_dataset(args.dataset, temp_dir)
        organize_dataset(temp_dir, DATA_DIR)
        shutil.rmtree(temp_dir)
    elif args.source_dir:
        organize_dataset(args.source_dir, DATA_DIR)
    else:
        print("Please provide --dataset or --source_dir")
