"""
Testing script for off-road semantic segmentation.
Evaluates trained model on test set and saves predictions.
"""

import os
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from dataset import OffRoadDataset, get_val_transform
from model import get_model
from metrics import compute_iou_per_class, compute_pixel_accuracy, compute_confusion_matrix, plot_confusion_matrix

# Set matplotlib backend
plt.switch_backend('Agg')


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_predictions(model, dataloader, device, output_dir, class_names):
    """Save predictions for all test images."""
    os.makedirs(os.path.join(output_dir, 'predictions'), exist_ok=True)
    
    model.eval()
    
    # Color palette for visualization
    color_palette = np.array([
        [34, 139, 34],    # Trees - forest green
        [0, 255, 0],      # Lush Bushes - lime
        [210, 180, 140],  # Dry Grass - tan
        [139, 90, 43],    # Dry Bushes - brown
        [128, 128, 0],    # Ground Clutter - olive
        [255, 192, 203],  # Flowers - pink
        [139, 69, 19],    # Logs - saddle brown
        [128, 128, 128],  # Rocks - gray
        [160, 82, 45],    # Landscape - sienna
        [135, 206, 235],  # Sky - sky blue
    ], dtype=np.uint8)
    
    all_preds = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Generating predictions')
        for images, filenames in pbar:
            images = images.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            
            for i in range(images.size(0)):
                filename = filenames[i]
                base_name = os.path.splitext(filename)[0]
                
                # Denormalize image
                img = images[i].cpu().numpy()
                img = np.transpose(img, (1, 2, 0))
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = img * std + mean
                img = np.clip(img, 0, 1)
                
                # Get prediction mask
                pred_mask = preds[i].cpu().numpy()
                
                # Convert mask to color
                pred_color = color_palette[pred_mask]
                
                # Save prediction visualization
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                
                axes[0].imshow(img)
                axes[0].set_title('Input Image', fontsize=12)
                axes[0].axis('off')
                
                axes[1].imshow(pred_color)
                axes[1].set_title('Prediction', fontsize=12)
                axes[1].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'predictions', f'{base_name}_pred.png'),
                           dpi=150, bbox_inches='tight')
                plt.close()
                
                # Save raw prediction mask (numpy array)
                np.save(os.path.join(output_dir, 'predictions', f'{base_name}_mask.npy'), pred_mask)
                
                all_preds.append(pred_mask)
    
    print(f"Saved {len(all_preds)} predictions to {output_dir}/predictions/")


def evaluate_with_ground_truth(model, dataloader, device, class_names):
    """Evaluate model if ground truth masks are available."""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Evaluating')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.append(preds)
            all_targets.append(masks)
    
    # Concatenate all predictions and targets
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Compute metrics
    iou_per_class, mean_iou = compute_iou_per_class(all_preds, all_targets)
    pixel_acc = compute_pixel_accuracy(all_preds, all_targets)
    
    # Compute confusion matrix
    cm = compute_confusion_matrix(all_preds, all_targets)
    
    return mean_iou, iou_per_class, pixel_acc, cm


def main():
    # Load configuration
    config = load_config()
    
    # Set device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = config['output']['dir']
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = get_model(
        num_classes=config['model']['num_classes'],
        pretrained=False
    )
    
    # Load best model weights
    model_path = os.path.join(output_dir, 'best_model.pth')
    if not os.path.exists(model_path):
        model_path = os.path.join(output_dir, 'final_model.pth')
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Warning: Model not found at {model_path}")
        print("Please train the model first using train.py")
        return
    
    model = model.to(device)
    model.eval()
    
    # Create test dataset
    print("Loading test dataset...")
    test_transform = get_val_transform(config)
    
    test_dataset = OffRoadDataset(
        images_dir=config['dataset']['test_images'],
        masks_dir=None,
        transform=test_transform,
        is_test=True
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Save predictions
    print("\nGenerating predictions...")
    save_predictions(
        model, test_loader, device, output_dir,
        class_names=OffRoadDataset.CLASS_NAMES
    )
    
    # If validation set is available, evaluate on it
    print("\nEvaluating on validation set...")
    val_transform = get_val_transform(config)
    
    try:
        val_dataset = OffRoadDataset(
            images_dir=config['dataset']['val_images'],
            masks_dir=config['dataset']['val_masks'],
            transform=val_transform
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        mean_iou, iou_per_class, pixel_acc, cm = evaluate_with_ground_truth(
            model, val_loader, device, OffRoadDataset.CLASS_NAMES
        )
        
        # Print results
        print("\n" + "=" * 80)
        print("EVALUATION RESULTS")
        print("=" * 80)
        print(f"Mean IoU: {mean_iou:.4f}")
        print(f"Pixel Accuracy: {pixel_acc:.4f}")
        print("\nPer-class IoU:")
        for i, class_name in enumerate(OffRoadDataset.CLASS_NAMES):
            iou_val = iou_per_class[i] if not np.isnan(iou_per_class[i]) else 0.0
            print(f"  {class_name:20s}: {iou_val:.4f}")
        
        # Save confusion matrix
        cm_path = os.path.join(output_dir, 'confusion_matrix.png')
        plot_confusion_matrix(cm, OffRoadDataset.CLASS_NAMES, cm_path)
        
        # Save results to file
        results_path = os.path.join(output_dir, 'test_results.txt')
        with open(results_path, 'w') as f:
            f.write("TEST RESULTS\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Mean IoU: {mean_iou:.4f}\n")
            f.write(f"Pixel Accuracy: {pixel_acc:.4f}\n\n")
            f.write("Per-class IoU:\n")
            f.write("-" * 80 + "\n")
            for i, class_name in enumerate(OffRoadDataset.CLASS_NAMES):
                iou_val = iou_per_class[i] if not np.isnan(iou_per_class[i]) else 0.0
                f.write(f"{class_name:20s}: {iou_val:.4f}\n")
        
        print(f"\nResults saved to {results_path}")
        
    except Exception as e:
        print(f"Could not evaluate on validation set: {e}")
        print("This is normal if validation masks are not available.")
    
    print("\n" + "=" * 80)
    print("TESTING COMPLETE")
    print("=" * 80)
    print(f"Predictions saved to: {output_dir}/predictions/")


if __name__ == '__main__':
    main()

