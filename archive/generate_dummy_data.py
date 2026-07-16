import os
import cv2
import numpy as np

def generate_dummy_dataset(base_dir, num_samples=20):
    classes = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
    dummy_dir = os.path.join(base_dir, 'dummy_raw')
    os.makedirs(dummy_dir, exist_ok=True)
    
    print(f"Generating dummy dataset at {dummy_dir}")
    
    for cls in classes:
        cls_dir = os.path.join(dummy_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        
        for i in range(num_samples):
            # Generate random noise and draw a shape to make it a valid image
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            cv2.circle(img, (112, 112), np.random.randint(20, 80), 
                       (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255))), -1)
            
            img_path = os.path.join(cls_dir, f"{cls}_{i}.jpg")
            cv2.imwrite(img_path, img)
            
    print(f"Generated {num_samples} dummy images per class for classes: {classes}")

if __name__ == '__main__':
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from utils.config import DATA_DIR
    generate_dummy_dataset(DATA_DIR)
