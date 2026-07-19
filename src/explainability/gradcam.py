import os
import sys
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any, Tuple

# Add the src directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger
from classification.model import get_model
from preprocessing.transforms import get_valid_transforms

class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        
        # Register hooks
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module: torch.nn.Module, input: Tuple, output: torch.Tensor) -> None:
        self.activations = output
        
    def save_gradient(self, module: torch.nn.Module, grad_input: Tuple, grad_output: Tuple) -> None:
        self.gradients = grad_output[0]
        
    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Args:
            x: input tensor (1, C, H, W)
            class_idx: target class index for Grad-CAM. If None, uses highest scoring class.
        Returns:
            cam: normalized Grad-CAM heatmap (H, W)
            output: model output tensor
        """
        output = self.model(x)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients.detach().cpu().numpy()[0]
        activations = self.activations.detach().cpu().numpy()[0]
        
        # Global average pooling on gradients
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted sum of activations
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        # ReLU
        cam = np.maximum(cam, 0)
        
        # Resize to input image size
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        
        # Normalize
        cam_max = np.max(cam)
        if cam_max != 0:
            cam = cam / cam_max
            
        return cam, output


def generate_gradcam(image_path: str, model_path: Optional[str] = None, save_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Generates and displays Grad-CAM for a given MRI image using EfficientNet-B0.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logger = setup_logger('gradcam', os.path.join(base_dir, 'logs', 'gradcam.log'))
    
    config_path = os.path.join(base_dir, 'configs', 'classification.yaml')
    try:
        config = load_config(config_path)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return None
        
    image_size = config.get('data', {}).get('image_size', 224)
    models_dir = os.path.join(base_dir, config.get('paths', {}).get('models_dir', 'models'))
    
    if model_path is None:
        model_path = os.path.join(models_dir, 'efficientnet_best.pth')
        
    if not os.path.exists(model_path):
        logger.error(f"Error: Model checkpoint not found at {model_path}")
        return None
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint and model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    classes = checkpoint.get('classes', ['no_tumor', 'yes_tumor'])
    num_classes = len(classes)
    
    model = get_model(num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # EfficientNet-B0 target layer for Grad-CAM is typically the last convolutional block
    # In torchvision's efficientnet_b0, it's model.features[-1]
    target_layer = model.features[-1]
    grad_cam = GradCAM(model, target_layer)
    
    # Read and preprocess image
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Error: Unable to load image at {image_path}")
        return None
        
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Apply transforms
    valid_transforms = get_valid_transforms(image_size)
    augmented = valid_transforms(image=rgb_image)
    input_tensor = augmented['image'].unsqueeze(0).to(device)
    
    # Generate CAM
    cam, output = grad_cam(input_tensor)
    
    # Get predictions
    probabilities = torch.softmax(output, dim=1)[0]
    confidence, predicted_idx = torch.max(probabilities, 0)
    predicted_class = classes[predicted_idx.item()]
    
    # Prepare overlay
    # Resize original image to model input size for overlay
    img_resized = cv2.resize(rgb_image, (image_size, image_size))
    img_float = np.float32(img_resized) / 255.0
    
    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap_float = np.float32(heatmap) / 255.0
    
    # Blend image and heatmap
    overlay = heatmap_float * 0.4 + img_float * 0.6
    overlay = overlay / np.max(overlay)
    
    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Prediction: {predicted_class} (Confidence: {confidence.item():.2%})", fontsize=16)
    
    axes[0].imshow(img_float)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    axes[1].imshow(heatmap_float)
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        base_name = os.path.basename(image_path)
        name, ext = os.path.splitext(base_name)
        save_path = os.path.join(save_dir, f"{name}_gradcam.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        logger.info(f"Saved Grad-CAM overlay to {save_path}")
        
    return {
        'original': img_float,
        'heatmap': heatmap_float,
        'overlay': overlay,
        'predicted_class': predicted_class,
        'confidence': confidence.item(),
        'figure': fig
    }

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Generate Explainable AI (Grad-CAM) overlays")
    parser.add_argument("image_path", type=str, help="Path to the MRI image file")
    parser.add_argument("--model", type=str, help="Path to the trained model (.pth)", default=None)
    parser.add_argument("--save_dir", type=str, help="Directory to save the visualization", default=".")
    
    args = parser.parse_args()
    results = generate_gradcam(args.image_path, args.model, args.save_dir)
    if results:
        plt.show()
