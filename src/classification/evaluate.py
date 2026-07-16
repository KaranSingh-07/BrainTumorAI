import os
import sys
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import get_classes, load_config
from utils.logger import setup_logger
from preprocessing.dataset import BrainTumorDataset
from preprocessing.transforms import get_valid_transforms
from classification.model import get_model

def evaluate() -> None:
    """Evaluates the trained EfficientNet classification model on the test or validation set."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'classification.yaml')
    config = load_config(config_path)
    
    data_dir = os.path.join(base_dir, config['data']['data_dir'])
    models_dir = os.path.join(base_dir, config['paths']['models_dir'])
    outputs_dir = os.path.join(base_dir, config['paths']['outputs_dir'])
    batch_size = config['training']['batch_size']
    image_size = config['data']['image_size']
    num_workers_cfg = config['data']['num_workers']
    
    os.makedirs(outputs_dir, exist_ok=True)
    logger = setup_logger('class_eval', os.path.join(base_dir, 'logs', 'classification_eval.log'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    best_model_path = os.path.join(models_dir, config['paths']['model_name'])
    if not os.path.exists(best_model_path):
        logger.error(f"Model checkpoint not found at {best_model_path}")
        sys.exit(1)
        
    logger.info(f"Loading checkpoint from {best_model_path}")
    checkpoint = torch.load(best_model_path, map_location=device)
    
    classes = checkpoint.get('classes')
    if not classes:
        logger.error("Classes not found in checkpoint. Unable to evaluate properly.")
        sys.exit(1)
        
    num_classes = len(classes)
    
    model = get_model(num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    valid_transforms = get_valid_transforms(image_size)
    
    split_to_use = 'test'
    if not os.path.exists(os.path.join(data_dir, split_to_use)):
        split_to_use = 'val' if os.path.exists(os.path.join(data_dir, 'val')) else 'train'
    
    logger.info(f"Using split '{split_to_use}' for evaluation.")
    eval_dataset = BrainTumorDataset(data_dir, split=split_to_use, classes=classes, transforms=valid_transforms)
    
    num_workers = 0 if os.name == 'nt' else num_workers_cfg
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    all_preds = []
    all_true = []
    all_probs = []
    
    logger.info("Evaluating...")
    with torch.no_grad():
        for images, labels in tqdm(eval_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_probs = np.array(all_probs)
    all_true = np.array(all_true)
            
    accuracy = accuracy_score(all_true, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_true, all_preds, average='macro', zero_division=0)
    
    roc_auc = "N/A"
    try:
        if num_classes == 2:
            roc_auc = roc_auc_score(all_true, all_probs[:, 1])
        else:
            roc_auc = roc_auc_score(all_true, all_probs, multi_class='ovr', average='macro')
    except ValueError as e:
        logger.warning(f"Could not calculate ROC-AUC: {e}")
    
    logger.info("--- Evaluation Results ---")
    logger.info(f"Accuracy:  {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall:    {recall:.4f}")
    logger.info(f"F1-Score:  {f1:.4f}")
    if isinstance(roc_auc, float):
        logger.info(f"ROC-AUC:   {roc_auc:.4f}")
    
    cm = confusion_matrix(all_true, all_preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    
    cm_path = os.path.join(outputs_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    logger.info(f"Confusion matrix saved to {cm_path}")
    plt.close()

    plt.figure(figsize=(10, 8))
    if num_classes == 2:
        fpr, tpr, _ = roc_curve(all_true, all_probs[:, 1])
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'Class 1 ROC curve (area = {roc_auc_val:.2f})')
    else:
        y_test_binarized = label_binarize(all_true, classes=range(num_classes))
        for i in range(num_classes):
            if np.sum(y_test_binarized[:, i]) > 0:
                fpr, tpr, _ = roc_curve(y_test_binarized[:, i], all_probs[:, i])
                roc_auc_val = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f'Class {classes[i]} (area = {roc_auc_val:.2f})')
                
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    
    roc_path = os.path.join(outputs_dir, 'roc_curve.png')
    plt.savefig(roc_path)
    logger.info(f"ROC curve saved to {roc_path}")
    plt.close()

if __name__ == '__main__':
    evaluate()
