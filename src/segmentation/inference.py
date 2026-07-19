import os
import sys
import cv2
import numpy as np
import torch
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, Union, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger

try:
    from .model import AttentionUNet
except ImportError:
    from model import AttentionUNet

class SegmentationPredictor:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(base_dir, 'configs', 'segmentation.yaml')
        config = load_config(config_path)
        
        self.logger = setup_logger('seg_infer', os.path.join(base_dir, 'logs', 'segmentation_infer.log'))
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        if model_path is None:
            model_path = os.path.join(base_dir, config['paths']['models_dir'], config['paths']['best_model_name'])
            
        self.image_size = (config['data']['image_size'], config['data']['image_size'])
        self.model = AttentionUNet().to(self.device)
        
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self.logger.info(f"Loaded segmentation model from {model_path}")
        else:
            self.logger.warning(f"Model weights not found at {model_path}. Using initialized weights.")
            
        self.model.eval()
        
        # Validation/Test transforms
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.transform = A.Compose([
            A.Resize(self.image_size[0], self.image_size[1]),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])
        
    def _preprocess_image(self, image_input: Union[str, Image.Image, np.ndarray]) -> np.ndarray:
        """Handle different input types and convert to RGB numpy array"""
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
            if image is None:
                raise ValueError(f"Could not read image from path: {image_input}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, Image.Image):
            image = np.array(image_input.convert('RGB'))
        elif isinstance(image_input, np.ndarray):
            # Assuming BGR if shape is (H,W,3) from cv2, or RGB. We assume RGB for generic array.
            if len(image_input.shape) == 2: # Grayscale
                image = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
            else:
                image = image_input
        else:
            raise TypeError("Input must be a file path, PIL Image, or NumPy array.")
            
        return image
        
    def predict(self, image_input: Union[str, Image.Image, np.ndarray], threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predicts the segmentation mask for an input image.
        Returns:
            binary_mask: np.ndarray (H, W) with 0 and 1
            prob_map: np.ndarray (H, W) with probabilities 0.0 to 1.0
        """
        original_image = self._preprocess_image(image_input)
        original_size = original_image.shape[:2]
        
        # Apply transforms
        augmented = self.transform(image=original_image)
        tensor_image = augmented['image'].unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(tensor_image)
            probs = torch.sigmoid(logits)
            
        # Move to CPU and format
        prob_map = probs.squeeze().cpu().numpy()
        
        # Resize back to original size if needed (optional, but good for UI)
        if prob_map.shape != original_size:
            prob_map = cv2.resize(prob_map, (original_size[1], original_size[0]), interpolation=cv2.INTER_LINEAR)
            
        binary_mask = (prob_map > threshold).astype(np.uint8)
        
        return binary_mask, prob_map
