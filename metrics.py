"""
Metrics module for semantic segmentation evaluation.
Implements IoU (Intersection over Union) computation.
"""

import torch
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def compute_iou_per_class(pred, target, num_classes=10, ignore_index=255):
    """
    Compute IoU for each class.
    
    Args:
        pred: Prediction logits (B, C, H, W) or class predictions (B, H, W)
        target: Ground truth masks (B, H, W) with class indices
        num_classes: Number of classes
        ignore_index: Class index to ignore
        
    Returns:
        iou_per_class: List of IoU values for each class
        mean_iou: Mean IoU across all classes
    """
    if pred.dim() == 4:
        # Convert logits to class predictions
        pred = torch.argmax(pred, dim=1)
    
    # Flatten tensors
    pred_flat = pred.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()
    
    # Compute IoU for each class
    iou_per_class = []
    
    for class_id in range(num_classes):
        if class_id == ignore_index:
            continue
        
        pred_inds = (pred_flat == class_id)
        target_inds = (target_flat == class_id)
        
        intersection = np.logical_and(pred_inds, target_inds).sum()
        union = np.logical_or(pred_inds, target_inds).sum()
        
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou = intersection / union
            iou_per_class.append(iou)
    
    # Compute mean IoU (ignoring NaN values)
    valid_ious = [iou for iou in iou_per_class if not np.isnan(iou)]
    mean_iou = np.mean(valid_ious) if valid_ious else 0.0
    
    return iou_per_class, mean_iou


def compute_pixel_accuracy(pred, target):
    """
    Compute pixel accuracy.
    
    Args:
        pred: Prediction logits (B, C, H, W) or class predictions (B, H, W)
        target: Ground truth masks (B, H, W) with class indices
        
    Returns:
        Pixel accuracy
    """
    if pred.dim() == 4:
        pred = torch.argmax(pred, dim=1)
    
    correct = (pred == target).sum().item()
    total = target.numel()
    
    return correct / total


def compute_confusion_matrix(pred, target, num_classes=10):
    """
    Compute confusion matrix.
    
    Args:
        pred: Prediction logits (B, C, H, W) or class predictions (B, H, W)
        target: Ground truth masks (B, H, W) with class indices
        num_classes: Number of classes
        
    Returns:
        Confusion matrix (num_classes, num_classes)
    """
    if pred.dim() == 4:
        pred = torch.argmax(pred, dim=1)
    
    pred_flat = pred.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()
    
    cm = confusion_matrix(target_flat, pred_flat, labels=list(range(num_classes)))
    
    return cm


def plot_confusion_matrix(cm, class_names, save_path):
    """
    Plot and save confusion matrix.
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save the plot
    """
    plt.figure(figsize=(12, 10))
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-6)
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Frequency'})
    
    plt.title('Confusion Matrix (Normalized)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved confusion matrix to {save_path}")

