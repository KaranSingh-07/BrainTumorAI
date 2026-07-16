import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

def get_train_transforms(image_size: int) -> A.Compose:
    """
    Returns the Albumentations composition for training data augmentation.
    
    Args:
        image_size (int): The target width and height for resizing.
        
    Returns:
        A.Compose: The Albumentations transform pipeline.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def get_valid_transforms(image_size: int) -> A.Compose:
    """
    Returns the Albumentations composition for validation/testing data.
    
    Args:
        image_size (int): The target width and height for resizing.
        
    Returns:
        A.Compose: The Albumentations transform pipeline.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
