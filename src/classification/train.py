import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import set_seed, get_classes, load_config
from utils.logger import setup_logger
from preprocessing.dataset import BrainTumorDataset
from preprocessing.transforms import get_train_transforms, get_valid_transforms
from classification.model import get_model

def train() -> None:
    """Trains the EfficientNet classification model based on the YAML configuration."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'classification.yaml')
    config = load_config(config_path)
    
    data_dir = os.path.join(base_dir, config['data']['data_dir'])
    models_dir = os.path.join(base_dir, config['paths']['models_dir'])
    batch_size = config['training']['batch_size']
    learning_rate = config['training']['learning_rate']
    epochs = config['training']['epochs']
    seed = config['training']['seed']
    image_size = config['data']['image_size']
    num_workers_cfg = config['data']['num_workers']
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'logs'), exist_ok=True)
    logger = setup_logger('class_train', os.path.join(base_dir, 'logs', 'classification_train.log'))
    
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    try:
        classes = get_classes(data_dir)
    except Exception as e:
        logger.error(f"Failed to load classes: {e}")
        sys.exit(1)
        
    num_classes = len(classes)
    logger.info(f"Found {num_classes} classes: {classes}")
    
    train_transforms = get_train_transforms(image_size)
    valid_transforms = get_valid_transforms(image_size)
    
    train_dataset = BrainTumorDataset(data_dir, split='train', classes=classes, transforms=train_transforms)
    valid_dataset = BrainTumorDataset(data_dir, split='val', classes=classes, transforms=valid_transforms)
    
    if len(valid_dataset) == 0:
        logger.warning("Validation dataset is empty. Using training dataset for validation for dry-run testing.")
        valid_dataset = BrainTumorDataset(data_dir, split='train', classes=classes, transforms=valid_transforms)
    
    if len(train_dataset) == 0:
        logger.error("No training data found.")
        sys.exit(1)
        
    num_workers = 0 if os.name == 'nt' else num_workers_cfg
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    all_labels = train_dataset.labels
    class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(all_labels), y=all_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
    logger.info(f"Class weights: {class_weights}")
    
    model = get_model(num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    best_model_path = os.path.join(models_dir, config['paths']['model_name'])
    
    best_f1 = 0.0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            train_pbar.set_postfix({'loss': loss.item()})
            
        train_loss = train_loss / len(train_loader.dataset)
        
        model.eval()
        valid_loss = 0.0
        all_preds = []
        all_true = []
        
        valid_pbar = tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} [Valid]")
        with torch.no_grad():
            for images, labels in valid_pbar:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                valid_loss += loss.item() * images.size(0)
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_true.extend(labels.cpu().numpy())
                
                valid_pbar.set_postfix({'loss': loss.item()})
                
        valid_loss = valid_loss / len(valid_loader.dataset)
        
        val_f1 = f1_score(all_true, all_preds, average='macro', zero_division=0)
        
        logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Valid Loss: {valid_loss:.4f} - Valid F1: {val_f1:.4f}")
        
        if val_f1 >= best_f1:
            best_f1 = val_f1
            logger.info(f"Validation F1 improved to {best_f1:.4f}. Saving model...")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'classes': classes
            }, best_model_path)
            
if __name__ == '__main__':
    train()
