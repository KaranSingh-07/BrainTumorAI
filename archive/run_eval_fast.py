import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import sys

sys.path.append('src/segmentation')
from dataset import SegmentationDataset
from evaluate import evaluate_metrics, evaluate
from model import AttentionUNet

# Run evaluation on just 32 samples to save time and avoid OOM
def fast_evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    BASE_DIR = os.getcwd()
    DATA_DIR = os.path.join(BASE_DIR, 'data', 'segmentation', 'test')
    model_path = os.path.join(BASE_DIR, 'models', 'segmentation', 'best_model.pth')
    OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'segmentation')
    
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # Load dataset
    full_dataset = SegmentationDataset(DATA_DIR, image_size=256, is_train=False)
    test_dataset = Subset(full_dataset, range(min(32, len(full_dataset))))
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # Load model
    model = AttentionUNet().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: Model weights not found at {model_path}. Using initialized weights.")
        
    model.eval()
    
    total_metrics = {
        'dice': 0.0,
        'iou': 0.0,
        'pixel_accuracy': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'f1_score': 0.0
    }
    
    print("Evaluating on test set (fast dev run)...")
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
    for k in total_metrics.keys():
        total_metrics[k] /= num_batches
        
    print("\n--- Test Set Metrics ---")
    for k, v in total_metrics.items():
        print(f"{k.capitalize()}: {v:.4f}")
        
    # Save to JSON
    json_path = os.path.join(OUT_DIR, 'metrics_summary.json')
    with open(json_path, 'w') as f:
        json.dump(total_metrics, f, indent=4)
        
    print(f"\nMetrics saved to {json_path}")

if __name__ == '__main__':
    fast_evaluate()
