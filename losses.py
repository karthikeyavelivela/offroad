"""
Loss functions for semantic segmentation.
Implements CrossEntropyLoss + DiceLoss with class weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DiceLoss(nn.Module):
    """
    Dice Loss for semantic segmentation.
    """
    
    def __init__(self, smooth=1e-6):
        """
        Initialize Dice Loss.
        
        Args:
            smooth: Smoothing factor to avoid division by zero
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Compute Dice Loss.
        
        Args:
            pred: Prediction logits (B, C, H, W)
            target: Ground truth masks (B, H, W) with class indices
            
        Returns:
            Dice loss value
        """
        num_classes = pred.size(1)
        
        # Convert predictions to probabilities
        pred = F.softmax(pred, dim=1)
        
        # One-hot encode target
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        
        # Flatten tensors
        pred_flat = pred.view(pred.size(0), num_classes, -1)
        target_flat = target_one_hot.view(target_one_hot.size(0), num_classes, -1)
        
        # Compute Dice coefficient for each class
        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Average over classes and batch
        dice_loss = 1.0 - dice.mean()
        
        return dice_loss


class CombinedLoss(nn.Module):
    """
    Combined CrossEntropyLoss + DiceLoss with class weighting.
    """
    
    def __init__(self, ce_weight=0.5, dice_weight=0.5, class_weights=None):
        """
        Initialize Combined Loss.
        
        Args:
            ce_weight: Weight for CrossEntropyLoss
            dice_weight: Weight for DiceLoss
            class_weights: Class weights for CrossEntropyLoss (tensor or None)
        """
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
        
        self.ce_loss = nn.CrossEntropyLoss(weight=self.class_weights)
        self.dice_loss = DiceLoss()
    
    def forward(self, pred, target):
        """
        Compute combined loss.
        
        Args:
            pred: Prediction logits (B, C, H, W)
            target: Ground truth masks (B, H, W) with class indices
            
        Returns:
            Combined loss value
        """
        ce = self.ce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        
        total_loss = self.ce_weight * ce + self.dice_weight * dice
        
        return total_loss


def compute_class_weights(dataset, num_classes=10):
    """
    Compute class weights based on inverse frequency.
    
    Args:
        dataset: Dataset object
        num_classes: Number of classes
        
    Returns:
        Class weights tensor
    """
    print("Computing class weights...")
    class_counts = torch.zeros(num_classes)
    
    for i in range(len(dataset)):
        _, mask = dataset[i]
        if isinstance(mask, torch.Tensor):
            mask = mask.numpy()
        unique, counts = np.unique(mask, return_counts=True)
        
        for cls, count in zip(unique, counts):
            if cls < num_classes:
                class_counts[cls] += count
    
    # Avoid division by zero
    class_counts = class_counts + 1e-6
    
    # Inverse frequency weighting
    total_pixels = class_counts.sum()
    class_weights = total_pixels / (num_classes * class_counts)
    
    # Normalize weights
    class_weights = class_weights / class_weights.sum() * num_classes
    
    print(f"Class weights: {class_weights}")
    return class_weights

