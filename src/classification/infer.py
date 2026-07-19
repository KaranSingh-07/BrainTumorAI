import os
import sys
import torch
import cv2
import numpy as np
from typing import Tuple, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger
from preprocessing.transforms import get_valid_transforms
from classification.model import get_model

def predict(image_path: str) -> Optional[Tuple[str, float]]:
    """
    Runs inference on a single MRI image using the trained EfficientNet model.
    
    Args:
        image_path (str): Path to the input image.
        
    Returns:
        Optional[Tuple[str, float]]: The predicted class name and confidence score, or None if failed.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'classification.yaml')
    config = load_config(config_path)
    
    models_dir = os.path.join(base_dir, config['paths']['models_dir'])
    image_size = config['data']['image_size']
    
    logger = setup_logger('class_infer', os.path.join(base_dir, 'logs', 'classification_infer.log'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    best_model_path = os.path.join(models_dir, config['paths']['model_name'])
    if not os.path.exists(best_model_path):
        logger.error(f"Model checkpoint not found at {best_model_path}")
        return None
        
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    classes = checkpoint.get('classes')
    if not classes:
        logger.error("Classes not found in checkpoint.")
        return None
        
    num_classes = len(classes)
    
    model = get_model(num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Load and preprocess image
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Unable to load image at {image_path}")
        return None
        
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Use validation transforms
    valid_transforms = get_valid_transforms(image_size)
    augmented = valid_transforms(image=image)
    image_tensor = augmented['image'].unsqueeze(0).to(device) # Add batch dimension
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    predicted_class = classes[predicted_idx.item()]
    logger.info(f"Image: {os.path.basename(image_path)}")
    logger.info(f"Prediction: {predicted_class} ({confidence.item() * 100:.2f}%)")
    
    # Print all class confidence values
    for i, cls in enumerate(classes):
        logger.info(f"  - {cls}: {probabilities[i].item() * 100:.2f}%")
        
    return predicted_class, confidence.item()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run inference on a brain MRI image")
    parser.add_argument("image_path", type=str, help="Path to the MRI image file")
    args = parser.parse_args()
    
    predict(args.image_path)
