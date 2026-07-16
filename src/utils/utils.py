import os
import random
import numpy as np
import torch
import yaml
from typing import List, Dict, Any

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.
    
    Args:
        config_path (str): Path to the YAML file.
        
    Returns:
        Dict[str, Any]: Parsed configuration dictionary.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def set_seed(seed: int = 42) -> None:
    """
    Sets seed for reproducibility across Python, NumPy, and PyTorch.
    
    Args:
        seed (int): The seed value to use. Defaults to 42.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_classes(data_dir: str) -> List[str]:
    """
    Dynamically read class names from the dataset folder.
    
    Args:
        data_dir (str): The root directory of the dataset containing a 'train' folder.
        
    Returns:
        List[str]: A sorted list of class names.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
    train_dir = os.path.join(data_dir, 'train')
    if not os.path.exists(train_dir):
        # Fallback for old structure or custom paths
        classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and d not in ['train', 'val', 'test', 'brain_tumor_dataset']])
        # If it's the old brain_tumor_dataset structure:
        brain_tumor_old = os.path.join(data_dir, 'brain_tumor_dataset')
        if os.path.exists(brain_tumor_old) and len(classes) == 0:
            classes = sorted([d for d in os.listdir(brain_tumor_old) if os.path.isdir(os.path.join(brain_tumor_old, d))])
    else:
        classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
        
    if not classes:
        raise ValueError(f"No classes found in {data_dir}")
        
    return classes
