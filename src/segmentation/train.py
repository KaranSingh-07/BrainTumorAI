import os
import sys
import json
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from typing import Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config, set_seed
from utils.logger import setup_logger
from segmentation.dataset import SegmentationDataset
from segmentation.model import AttentionUNet
from segmentation.losses import CombinedLoss

def calculate_metrics(logits: torch.Tensor, masks: torch.Tensor) -> Tuple[float, float]:
    """Calculate basic metrics for tracking during training"""
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    
    # Calculate Dice
    intersection = (preds * masks).sum()
    dice = (2. * intersection + 1e-6) / (preds.sum() + masks.sum() + 1e-6)
    
    # Calculate IoU
    union = preds.sum() + masks.sum() - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    
    return dice.item(), iou.item()

def train(fast_dev_run: bool = False, limit_train_batches: int = None, limit_val_batches: int = None, resume: str = None) -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'segmentation.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('seg_train', os.path.join(base_dir, 'logs', 'segmentation_train.log'))
    
    seed = config['training'].get('seed', 42)
    set_seed(seed)
    logger.info(f"Set seed to {seed}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Dirs
    data_dir = os.path.join(base_dir, config['data']['data_dir'])
    model_dir = os.path.join(base_dir, config['paths']['models_dir'])
    log_dir = os.path.join(base_dir, config['paths']['logs_dir'])
    
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    image_size = config['data']['image_size']
    batch_size = config['training']['batch_size']
    num_workers_cfg = config['data']['num_workers']
    learning_rate = config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']
    epochs = config['training']['epochs']
    patience = config['training']['patience']
    
    # Dataset & Loader
    train_dataset = SegmentationDataset(os.path.join(data_dir, 'train'), image_size=image_size, is_train=True)
    valid_dataset = SegmentationDataset(os.path.join(data_dir, 'valid'), image_size=image_size, is_train=False)
    
    if fast_dev_run:
        train_dataset = torch.utils.data.Subset(train_dataset, range(min(32, len(train_dataset))))
        valid_dataset = torch.utils.data.Subset(valid_dataset, range(min(32, len(valid_dataset))))
        
    num_workers = 0 if os.name == 'nt' else num_workers_cfg
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    
    # Model
    model = AttentionUNet().to(device)
    
    # Optimizer, Loss, Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = CombinedLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # AMP Scaler
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    # Logging
    writer = SummaryWriter(log_dir=log_dir)
    history = {'train_loss': [], 'valid_loss': [], 'valid_dice': [], 'valid_iou': []}
    
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Resume from checkpoint
    if resume and os.path.exists(resume):
        logger.info(f"Resuming from {resume}")
        checkpoint = torch.load(resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint.get('best_val_loss', best_val_loss)
        if scaler and 'scaler_state_dict' in checkpoint and checkpoint['scaler_state_dict'] is not None:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
    
    for epoch in range(start_epoch, epochs):
        # Training Phase
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch_idx, (images, masks) in enumerate(pbar):
            if limit_train_batches is not None and batch_idx >= limit_train_batches:
                break
                
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            if scaler:
                with torch.cuda.amp.autocast():
                    logits = model(images)
                    loss = criterion(logits, masks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()
                
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        train_loss /= len(train_loader)
        
        # Validation Phase
        model.eval()
        valid_loss = 0.0
        valid_dice = 0.0
        valid_iou = 0.0
        
        with torch.no_grad():
            pbar_val = tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} [Valid]")
            for batch_idx, (images, masks) in enumerate(pbar_val):
                if limit_val_batches is not None and batch_idx >= limit_val_batches:
                    break
                    
                images = images.to(device)
                masks = masks.to(device)
                
                if scaler:
                    with torch.cuda.amp.autocast():
                        logits = model(images)
                        loss = criterion(logits, masks)
                else:
                    logits = model(images)
                    loss = criterion(logits, masks)
                    
                valid_loss += loss.item()
                
                batch_dice, batch_iou = calculate_metrics(logits, masks)
                valid_dice += batch_dice
                valid_iou += batch_iou
                
        valid_loss /= len(valid_loader)
        valid_dice /= len(valid_loader)
        valid_iou /= len(valid_loader)
        
        scheduler.step()
        
        # Logging
        logger.info(f"Epoch {epoch+1} Summary: Train Loss: {train_loss:.4f} | Val Loss: {valid_loss:.4f} | Val Dice: {valid_dice:.4f} | Val IoU: {valid_iou:.4f}")
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Valid', valid_loss, epoch)
        writer.add_scalar('Metrics/Dice', valid_dice, epoch)
        writer.add_scalar('Metrics/IoU', valid_iou, epoch)
        
        history['train_loss'].append(train_loss)
        history['valid_loss'].append(valid_loss)
        history['valid_dice'].append(valid_dice)
        history['valid_iou'].append(valid_iou)
        
        # Save history
        with open(os.path.join(model_dir, 'training_history.json'), 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=4)
            
        # Checkpointing
        checkpoint_state = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'scaler_state_dict': scaler.state_dict() if scaler else None
        }
        
        # Save last
        torch.save(checkpoint_state, os.path.join(model_dir, config['paths']['last_model_name']))
        
        # Save best
        if valid_loss < best_val_loss:
            best_val_loss = valid_loss
            torch.save(model.state_dict(), os.path.join(model_dir, config['paths']['best_model_name']))
            logger.info("-> Saved new best model!")
            patience_counter = 0
        else:
            patience_counter += 1
            
        # Early Stopping
        if patience_counter >= patience:
            logger.info(f"Early stopping triggered after {epoch+1} epochs.")
            break
            
    writer.close()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train Attention U-Net Semantic Segmentation")
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--limit_train_batches', type=int, default=None, help='For quick verification')
    parser.add_argument('--limit_val_batches', type=int, default=None, help='For quick verification')
    parser.add_argument('--fast_dev_run', action='store_true', help='Use tiny dataset subset for rapid testing')
    
    args = parser.parse_args()
    train(
        fast_dev_run=args.fast_dev_run,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        resume=args.resume
    )
