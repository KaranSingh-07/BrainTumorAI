import os
import json
import torch
import sys
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Optional, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger
from segmentation.dataset import SegmentationDataset
from segmentation.model import AttentionUNet

def evaluate_metrics(preds: torch.Tensor, masks: torch.Tensor) -> Dict[str, float]:
    """
    preds: Binary predictions (0 or 1), shape (B, 1, H, W)
    masks: Ground truth (0 or 1), shape (B, 1, H, W)
    """
    # Flatten tensors
    preds_f = preds.view(-1)
    masks_f = masks.view(-1)
    
    tp = float((preds_f * masks_f).sum().item())
    fp = float((preds_f * (1 - masks_f)).sum().item())
    fn = float(((1 - preds_f) * masks_f).sum().item())
    tn = float(((1 - preds_f) * (1 - masks_f)).sum().item())
    
    pixel_acc = (tp + tn) / (tp + tn + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    
    dice = (2 * tp) / (2 * tp + fp + fn + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    
    return {
        'dice': dice,
        'iou': iou,
        'pixel_accuracy': pixel_acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def evaluate(model_path: Optional[str] = None) -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'segmentation.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('seg_eval', os.path.join(base_dir, 'logs', 'segmentation_eval.log'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    data_dir = os.path.join(base_dir, config['data']['data_dir'], 'test')
    if not os.path.exists(data_dir):
        # Fall back to validation set if test set doesn't exist
        data_dir = os.path.join(base_dir, config['data']['data_dir'], 'valid')
        
    if model_path is None:
        model_path = os.path.join(base_dir, config['paths']['models_dir'], config['paths']['best_model_name'])
    out_dir = os.path.join(base_dir, config['paths']['outputs_dir'])
    
    batch_size = config['training']['batch_size']
    image_size = config['data']['image_size']
    num_workers_cfg = config['data']['num_workers']
    
    os.makedirs(out_dir, exist_ok=True)
    
    num_workers = 0 if os.name == 'nt' else num_workers_cfg
    
    # Load dataset
    test_dataset = SegmentationDataset(data_dir, image_size=image_size, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    # Load model
    model = AttentionUNet().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        logger.info(f"Loaded model from {model_path}")
    else:
        logger.warning(f"Model weights not found at {model_path}. Using initialized weights.")
        
    model.eval()
    
    total_metrics = {
        'dice': 0.0,
        'iou': 0.0,
        'pixel_accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'f1_score': 0.0
    }
    
    logger.info("Evaluating on test set...")
    with torch.no_grad():
        for images, masks in tqdm(test_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            logits = model(images)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            batch_metrics = evaluate_metrics(preds, masks)
            
            for k in total_metrics.keys():
                total_metrics[k] += batch_metrics[k]
                
    # Average over batches
    num_batches = len(test_loader)
    if num_batches > 0:
        for k in total_metrics.keys():
            total_metrics[k] /= num_batches
            
    logger.info("--- Test Set Metrics ---")
    for k, v in total_metrics.items():
        logger.info(f"{k.capitalize()}: {v:.4f}")
        
    # Save to JSON
    json_path = os.path.join(out_dir, 'metrics_summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(total_metrics, f, indent=4)
        
    # Save to Markdown
    md_path = os.path.join(out_dir, 'metrics_summary.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# Segmentation Evaluation Metrics\n\n")
        f.write("| Metric | Score |\n")
        f.write("|---|---|\n")
        for k, v in total_metrics.items():
            f.write(f"| {k.capitalize()} | {v:.4f} |\n")
            
    logger.info(f"Metrics saved to {json_path} and {md_path}")
    
if __name__ == '__main__':
    evaluate()
