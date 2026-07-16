import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SegmentationDataset(Dataset):
    def __init__(self, data_dir, image_size=256, is_train=True):
        """
        Args:
            data_dir (str): Path to the split directory (e.g., 'data/segmentation/train')
            image_size (int or tuple): Target size for images (H, W).
            is_train (bool): If True, applies training augmentations. Otherwise, only resize and normalize.
        """
        self.data_dir = data_dir
        self.is_train = is_train
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        else:
            self.image_size = image_size
            
        self.images_dir = os.path.join(data_dir, 'images')
        self.masks_dir = os.path.join(data_dir, 'masks')
        
        # Collect all image files
        self.image_paths = sorted(glob.glob(os.path.join(self.images_dir, '*.tif')) + 
                                  glob.glob(os.path.join(self.images_dir, '*.jpg')) + 
                                  glob.glob(os.path.join(self.images_dir, '*.png')))
        
        self.transform = self._get_transforms()

    def _get_transforms(self):
        # ImageNet normalization stats
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        
        if self.is_train:
            return A.Compose([
                A.Resize(self.image_size[0], self.image_size[1]),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(p=0.2),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(self.image_size[0], self.image_size[1]),
                A.Normalize(mean=mean, std=std),
                ToTensorV2()
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        basename = os.path.basename(img_path)
        mask_path = os.path.join(self.masks_dir, basename)
        
        # Load image (RGB)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask (Grayscale)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to load mask: {mask_path}")
            
        # Binarize mask to 0 and 1
        mask = (mask > 0).astype(np.float32)
        
        # Apply transforms (albumentations handles both image and mask automatically)
        augmented = self.transform(image=image, mask=mask)
        image = augmented['image'].float()
        mask = augmented['mask'].float()
        
        # PyTorch expects shape (1, H, W) for binary masks in BCEWithLogitsLoss
        mask = mask.unsqueeze(0)
        
        return image, mask
