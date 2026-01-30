"""
Dataset module for off-road segmentation.
Handles loading images and masks with proper class mapping.
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class OffRoadDataset(Dataset):
    """
    Dataset class for off-road segmentation.
    
    Maps raw mask pixel values to class IDs:
    100 -> 0 (Trees)
    200 -> 1 (Lush Bushes)
    300 -> 2 (Dry Grass)
    500 -> 3 (Dry Bushes)
    550 -> 4 (Ground Clutter)
    600 -> 5 (Flowers)
    700 -> 6 (Logs)
    800 -> 7 (Rocks)
    7100 -> 8 (Landscape)
    10000 -> 9 (Sky)
    """
    
    # Raw pixel values in masks
    RAW_VALUES = [100, 200, 300, 500, 550, 600, 700, 800, 7100, 10000]
    
    # Class names
    CLASS_NAMES = [
        "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes", "Ground Clutter",
        "Flowers", "Logs", "Rocks", "Landscape", "Sky"
    ]
    
    def __init__(self, images_dir, masks_dir=None, transform=None, is_test=False):
        """
        Initialize dataset.
        
        Args:
            images_dir: Path to images directory
            masks_dir: Path to masks directory (None for test set)
            transform: Albumentations transform pipeline
            is_test: Whether this is a test set (no masks)
        """
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.is_test = is_test
        
        # Get list of image files
        self.image_files = sorted([f for f in os.listdir(images_dir) 
                                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        if not self.is_test and masks_dir:
            # Verify that masks exist for each image
            self.image_files = [f for f in self.image_files 
                               if os.path.exists(os.path.join(masks_dir, f))]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # Load image
        img_path = os.path.join(self.images_dir, self.image_files[idx])
        image = np.array(Image.open(img_path).convert('RGB'))
        
        if self.is_test:
            # Test set: no masks
            if self.transform:
                transformed = self.transform(image=image)
                image = transformed['image']
            return image, self.image_files[idx]
        else:
            # Load mask
            mask_path = os.path.join(self.masks_dir, self.image_files[idx])
            mask = np.array(Image.open(mask_path))
            
            # Convert raw pixel values to class IDs (0-9)
            mask = self._convert_mask_to_classes(mask)
            
            # Apply transforms
            if self.transform:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']
            
            return image, mask.long()
    
    def _convert_mask_to_classes(self, mask):
        """
        Convert raw mask pixel values to class IDs.
        
        Args:
            mask: numpy array with raw pixel values
            
        Returns:
            numpy array with class IDs (0-9)
        """
        class_mask = np.zeros_like(mask, dtype=np.uint8)
        
        for class_id, raw_value in enumerate(self.RAW_VALUES):
            class_mask[mask == raw_value] = class_id
        
        return class_mask


def get_train_transform(config):
    """Get training augmentation pipeline."""
    return A.Compose([
        A.Resize(config['augmentation']['image_size'][0], 
                 config['augmentation']['image_size'][1]),
        A.HorizontalFlip(p=config['augmentation']['horizontal_flip']),
        A.VerticalFlip(p=config['augmentation']['vertical_flip']),
        A.Rotate(limit=config['augmentation']['rotation_limit'], p=0.5),
        A.ShiftScaleRotate(
            shift_limit=config['augmentation']['shift_limit'],
            scale_limit=config['augmentation']['scale_limit'],
            rotate_limit=0,
            p=0.5
        ),
        A.RandomBrightnessContrast(
            brightness_limit=config['augmentation']['brightness_limit'],
            contrast_limit=config['augmentation']['contrast_limit'],
            p=0.5
        ),
        A.GaussianBlur(blur_limit=config['augmentation']['blur_limit'], p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=config['augmentation']['gaussian_noise']),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_transform(config):
    """Get validation/test transform pipeline (no augmentation)."""
    return A.Compose([
        A.Resize(config['augmentation']['image_size'][0], 
                 config['augmentation']['image_size'][1]),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

