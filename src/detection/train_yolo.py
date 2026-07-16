import os
import sys
import argparse
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config, set_seed
from utils.logger import setup_logger

def train() -> None:
    """Trains a YOLOv8 detection model based on the YAML configuration."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'detection.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('det_train', os.path.join(base_dir, 'logs', 'detection_train.log'))
    
    seed = config['training'].get('seed', 42)
    set_seed(seed)
    logger.info(f"Set seed to {seed}")
    
    # Ultralytics must be imported inside or after environment checks
    from ultralytics import YOLO
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    model_arch = config['training']['model_architecture']
    model = YOLO(model_arch)
    
    data_yaml_path = os.path.join(base_dir, config['data']['data_yaml'])
    project_dir = os.path.join(base_dir, config['paths']['models_dir'])
    
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    imgsz = config['data']['image_size']
    patience = config['training']['patience']
    
    logger.info(f"Training on dataset: {data_yaml_path}")
    
    # Train the model
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        patience=patience,
        device=0 if device == 'cuda' else 'cpu',
        project=project_dir,
        name='train',
        exist_ok=True, # Overwrite existing experiment named 'train'
        save=True, # Save checkpoints
        workers=0 if os.name == 'nt' else 4
    )
    
    logger.info(f"Training complete. Best model saved to: {os.path.join(project_dir, 'train', 'weights', 'best.pt')}")

if __name__ == '__main__':
    train()
