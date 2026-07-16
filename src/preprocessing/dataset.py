import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from glob import glob
from typing import List, Optional, Tuple, Any, Callable

class BrainTumorDataset(Dataset):
    """
    Dataset class for loading Brain Tumor MRI images for classification.
    """
    def __init__(self, data_dir: str, split: str = 'train', classes: Optional[List[str]] = None, transforms: Optional[Callable] = None):
        """
        Args:
            data_dir (str): Root directory of the dataset.
            split (str): Split to load ('train', 'val', or 'test').
            classes (List[str]): List of class names.
            transforms (Callable, optional): Albumentations transforms to apply.
        """
        self.data_dir = data_dir
        self.split = split
        self.transforms = transforms
        
        split_dir = os.path.join(data_dir, split)
        
        self.image_paths: List[str] = []
        self.labels: List[int] = []
        
        if classes is None:
            raise ValueError("Classes list must be provided.")
            
        self.classes = classes
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        if os.path.exists(split_dir):
            for cls_name in self.classes:
                cls_dir = os.path.join(split_dir, cls_name)
                if os.path.exists(cls_dir):
                    for img_path in glob(os.path.join(cls_dir, '*.*')):
                        if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                            self.image_paths.append(img_path)
                            self.labels.append(self.class_to_idx[cls_name])
        else:
            # Fallback for old dataset (only for initial testing, treats old dataset folders as train/val/test data if they match)
            old_dir = os.path.join(data_dir, 'brain_tumor_dataset')
            if os.path.exists(old_dir):
                for cls_name in self.classes:
                    cls_dir = os.path.join(old_dir, cls_name)
                    if os.path.exists(cls_dir):
                        for img_path in glob(os.path.join(cls_dir, '*.*')):
                            if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                                self.image_paths.append(img_path)
                                self.labels.append(self.class_to_idx[cls_name])

    def __len__(self) -> int:
        """Returns the total number of samples."""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Gets the image and label for a given index.
        
        Args:
            idx (int): Index of the sample.
            
        Returns:
            Tuple[torch.Tensor, int]: Augmented image tensor and label index.
        """
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        if image is None:
            # Fallback if image fails to load
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transforms:
            augmented = self.transforms(image=image)
            image = augmented['image']
            
        label = self.labels[idx]
        return image, label
