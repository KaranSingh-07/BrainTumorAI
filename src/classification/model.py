import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

def get_model(num_classes: int) -> nn.Module:
    """
    Returns an EfficientNet-B0 model modified for the specified number of classes.
    """
    # Load pretrained EfficientNet-B0
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    
    # Replace the classifier head for dynamic number of classes
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model
