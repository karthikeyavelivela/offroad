"""
Model module for off-road segmentation.
Implements DeepLabV3+ with ResNet101 backbone.
"""

import torch
import torch.nn as nn
from torchvision import models


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ model with ResNet101 backbone for semantic segmentation.
    """
    
    def __init__(self, num_classes=10, pretrained=True):
        """
        Initialize DeepLabV3+ model.
        
        Args:
            num_classes: Number of segmentation classes
            pretrained: Whether to use pretrained weights
        """
        super(DeepLabV3Plus, self).__init__()
        
        # Load pretrained ResNet101 backbone
        self.backbone = models.segmentation.deeplabv3_resnet101(
            pretrained=pretrained,
            num_classes=21  # Default for pretrained model
        )
        
        # Replace classifier head for our number of classes
        self.backbone.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
        self.backbone.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Segmentation logits of shape (B, num_classes, H, W)
        """
        return self.backbone(x)['out']


def get_model(num_classes=10, pretrained=True):
    """
    Factory function to create model.
    
    Args:
        num_classes: Number of classes
        pretrained: Whether to use pretrained weights
        
    Returns:
        DeepLabV3+ model
    """
    model = DeepLabV3Plus(num_classes=num_classes, pretrained=pretrained)
    return model

