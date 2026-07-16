import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import Dict, Tuple

def preprocess_mri(image_path: str, target_size: Tuple[int, int] = (224, 224)) -> Dict[str, np.ndarray]:
    """
    Reads an MRI image and applies a standard preprocessing pipeline.
    
    Args:
        image_path (str): Path to the MRI image.
        target_size (Tuple[int, int], optional): Target dimensions for resizing. Defaults to (224, 224).
        
    Returns:
        Dict[str, np.ndarray]: A dictionary containing the image at various stages for visualization.
    """
    stages = {}
    
    # 1. Read Image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    # Keep original for visualization
    stages['Original'] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 2. Convert to grayscale if needed
    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    stages['Grayscale'] = gray
    
    # 3. Apply median denoising
    denoised = cv2.medianBlur(gray, 3)
    stages['Median Denoising'] = denoised
    
    # 4. Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahed = clahe.apply(denoised)
    stages['CLAHE'] = clahed
    
    # 5. Normalize intensity to [0, 1]
    # Normalizing before resize or after doesn't change much conceptually, 
    # but we usually normalize as floats.
    normalized = clahed.astype(np.float32) / 255.0
    stages['Normalized'] = normalized
    
    # 6. Resize
    # Note: since it's now float32 [0,1], resize works perfectly fine.
    resized = cv2.resize(normalized, target_size)
    stages['Resized'] = resized
    
    return stages

def visualize_preprocessing_stages(stages: Dict[str, np.ndarray], figsize: Tuple[int, int] = (15, 5)) -> Figure:
    """
    Visualizes the preprocessing stages side-by-side.
    
    Args:
        stages (Dict[str, np.ndarray]): Dictionary of image stages from preprocess_mri.
        figsize (Tuple[int, int], optional): Figure size. Defaults to (15, 5).
        
    Returns:
        Figure: The generated matplotlib Figure.
    """
    num_stages = len(stages)
    fig, axes = plt.subplots(1, num_stages, figsize=figsize)
    
    for ax, (name, img) in zip(axes, stages.items()):
        if len(img.shape) == 3:
            ax.imshow(img)
        else:
            # If normalized is [0,1] float, matplotlib handles it fine with gray cmap
            ax.imshow(img, cmap='gray', vmin=0.0 if img.dtype == np.float32 else 0, vmax=1.0 if img.dtype == np.float32 else 255)
        ax.set_title(name)
        ax.axis('off')
        
    plt.tight_layout()
    return fig

