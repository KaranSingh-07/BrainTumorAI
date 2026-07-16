import os
import sys
import shutil
from glob import glob
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger

def organize_and_split() -> None:
    """
    Organizes the Kaggle classification dataset into train, val, and test splits.
    Renames default 'Training' and 'Testing' to 'train' and 'test',
    and extracts a validation set from the train set.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'classification.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('split_data', os.path.join(base_dir, 'logs', 'split_dataset.log'))
    
    data_dir = os.path.join(base_dir, config['data']['data_dir'])
    
    training_dir = os.path.join(data_dir, 'Training')
    testing_dir = os.path.join(data_dir, 'Testing')
    
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    val_dir = os.path.join(data_dir, 'val')
    
    logger.info("Renaming directories...")
    if os.path.exists(training_dir):
        os.rename(training_dir, train_dir)
    else:
        logger.warning(f"{training_dir} not found. Maybe already renamed?")
        
    if os.path.exists(testing_dir):
        os.rename(testing_dir, test_dir)
    else:
        logger.warning(f"{testing_dir} not found. Maybe already renamed?")
        
    logger.info("Creating validation split...")
    os.makedirs(val_dir, exist_ok=True)
    
    if not os.path.exists(train_dir):
        logger.error(f"Train directory {train_dir} does not exist.")
        return
        
    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    
    for cls in classes:
        cls_train_dir = os.path.join(train_dir, cls)
        cls_val_dir = os.path.join(val_dir, cls)
        os.makedirs(cls_val_dir, exist_ok=True)
        
        images = glob(os.path.join(cls_train_dir, '*.*'))
        # Perform 85/15 split
        if len(images) > 0:
            train_imgs, val_imgs = train_test_split(images, test_size=0.15, random_state=42)
            
            for img in val_imgs:
                shutil.move(img, os.path.join(cls_val_dir, os.path.basename(img)))
                
        logger.info(f"Class '{cls}': {len(os.listdir(cls_train_dir))} train, {len(os.listdir(cls_val_dir))} val")
        
    logger.info("Dataset organization complete.")

if __name__ == '__main__':
    organize_and_split()
