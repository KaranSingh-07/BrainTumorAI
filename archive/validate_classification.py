import os
import sys
import json
import cv2
from glob import glob

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DATA_DIR

def validate_dataset():
    train_dir = os.path.join(DATA_DIR, 'train')
    val_dir = os.path.join(DATA_DIR, 'val')
    test_dir = os.path.join(DATA_DIR, 'test')
    
    splits = [('train', train_dir), ('val', val_dir), ('test', test_dir)]
    
    classes = set()
    for name, split_dir in splits:
        if os.path.exists(split_dir):
            classes.update([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
            
    classes = sorted(list(classes))
    if not classes:
        print("No classes found. Please ensure dataset is extracted and organized.")
        sys.exit(1)
        
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    
    json_path = os.path.join(DATA_DIR, 'class_to_idx.json')
    with open(json_path, 'w') as f:
        json.dump(class_to_idx, f, indent=4)
        
    print(f"Generated {json_path}")
    print(f"Classes found: {classes}")
    
    total_corrupted = 0
    total_valid = 0
    
    for split_name, split_dir in splits:
        if not os.path.exists(split_dir):
            continue
            
        print(f"\nScanning {split_name} split...")
        for cls in classes:
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.exists(cls_dir):
                continue
                
            images = glob(os.path.join(cls_dir, '*.*'))
            valid_count = 0
            
            for img_path in images:
                if img_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    img = cv2.imread(img_path)
                    if img is None:
                        print(f"Corrupted: {img_path}")
                        total_corrupted += 1
                        os.remove(img_path)
                    else:
                        valid_count += 1
                        total_valid += 1
            print(f"  {cls}: {valid_count} images")
            
    print(f"\nValidation Complete. Valid images: {total_valid}, Corrupted images removed: {total_corrupted}")
    if total_corrupted > 0:
        print("Please review the corrupted images count. It is recommended to use fresh datasets if many were corrupted.")

if __name__ == '__main__':
    validate_dataset()
