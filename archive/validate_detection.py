import os
import yaml

def validate_and_fix_detection_dataset(data_dir):
    print(f"Validating detection dataset in {data_dir}...")
    
    yaml_path = os.path.join(data_dir, "data.yaml")
    if not os.path.exists(yaml_path):
        print(f"Error: {yaml_path} not found.")
        return False
        
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        
    print(f"Classes ({data.get('nc')}): {data.get('names')}")
    
    # Fix paths if they are incorrect (e.g. ../train instead of train)
    paths_changed = False
    for split in ['train', 'val', 'test']:
        if split in data:
            path = data[split]
            if path.startswith('../'):
                # roboflow often uses ../train/images, which is wrong if data.yaml is in the same dir as train/
                data[split] = path.replace('../', '')
                paths_changed = True
                
    if paths_changed:
        with open(yaml_path, 'w') as f:
            yaml.dump(data, f)
        print("Fixed paths in data.yaml.")
        
    # Check splits
    splits_to_check = ['train', 'valid', 'test']
    all_valid = True
    
    print("\n--- Dataset Statistics ---")
    for split in splits_to_check:
        split_dir = os.path.join(data_dir, split)
        if not os.path.exists(split_dir):
            print(f"Warning: {split_dir} does not exist.")
            continue
            
        images_dir = os.path.join(split_dir, "images")
        labels_dir = os.path.join(split_dir, "labels")
        
        if not os.path.exists(images_dir):
            print(f"  {split}: images directory missing.")
            all_valid = False
            continue
            
        if not os.path.exists(labels_dir):
            print(f"  {split}: labels directory missing.")
            all_valid = False
            continue
            
        images = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        labels = [f for f in os.listdir(labels_dir) if f.lower().endswith('.txt')]
        
        print(f"{split.capitalize()} Split:")
        print(f"  Images: {len(images)}")
        print(f"  Labels: {len(labels)}")
        
        # Check for missing labels
        missing_labels = []
        for img in images:
            base_name = os.path.splitext(img)[0]
            if not os.path.exists(os.path.join(labels_dir, f"{base_name}.txt")):
                missing_labels.append(img)
                
        if missing_labels:
            print(f"  Missing labels for {len(missing_labels)} images.")
            all_valid = False
            
    if all_valid:
        print("\nDetection dataset is valid and ready for YOLOv8.")
    else:
        print("\nDetection dataset has issues that need to be fixed.")
        
    return all_valid

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_dir = os.path.join(base_dir, 'data', 'detection')
    validate_and_fix_detection_dataset(data_dir)
