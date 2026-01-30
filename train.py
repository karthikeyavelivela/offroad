"""
Training script for off-road semantic segmentation.
Trains DeepLabV3+ model with ResNet101 backbone.
"""

import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from dataset import OffRoadDataset, get_train_transform, get_val_transform
from model import get_model
from losses import CombinedLoss, compute_class_weights
from metrics import compute_iou_per_class, compute_pixel_accuracy

# Set matplotlib backend
plt.switch_backend('Agg')


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_training_curves(history, output_dir):
    """Save training and validation loss curves."""
    os.makedirs(output_dir, exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'loss_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved loss curve to {output_dir}/loss_curve.png")
    
    # IoU curve
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_iou'], 'b-', label='Train mIoU', linewidth=2)
    plt.plot(epochs, history['val_iou'], 'r-', label='Val mIoU', linewidth=2)
    plt.title('Training and Validation Mean IoU', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Mean IoU', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'iou_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved IoU curve to {output_dir}/iou_curve.png")


def save_sample_predictions(model, dataloader, device, output_dir, num_samples=10, class_names=None):
    """Save sample prediction visualizations."""
    os.makedirs(os.path.join(output_dir, 'sample_predictions'), exist_ok=True)
    
    model.eval()
    sample_count = 0
    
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
    
    with torch.no_grad():
        for images, masks in dataloader:
            if sample_count >= num_samples:
                break
            
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            
            for i in range(images.size(0)):
                if sample_count >= num_samples:
                    break
                
                # Denormalize image
                img = images[i].cpu().numpy()
                img = np.transpose(img, (1, 2, 0))
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = img * std + mean
                img = np.clip(img, 0, 1)
                
                # Get masks
                gt_mask = masks[i].cpu().numpy()
                pred_mask = preds[i].cpu().numpy()
                
                # Convert masks to color
                gt_color = color_palette[gt_mask]
                pred_color = color_palette[pred_mask]
                
                # Create visualization
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                axes[0].imshow(img)
                axes[0].set_title('Input Image', fontsize=12)
                axes[0].axis('off')
                
                axes[1].imshow(gt_color)
                axes[1].set_title('Ground Truth', fontsize=12)
                axes[1].axis('off')
                
                axes[2].imshow(pred_color)
                axes[2].set_title('Prediction', fontsize=12)
                axes[2].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'sample_predictions', 
                                        f'sample_{sample_count}.png'), 
                           dpi=150, bbox_inches='tight')
                plt.close()
                
                sample_count += 1
    
    model.train()
    print(f"Saved {sample_count} sample predictions to {output_dir}/sample_predictions/")


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(dataloader, desc='Training')
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Store predictions for metrics
        preds = torch.argmax(outputs, dim=1)
        all_preds.append(preds)
        all_targets.append(masks)
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = running_loss / len(dataloader)
    
    # Compute metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    iou_per_class, mean_iou = compute_iou_per_class(all_preds, all_targets)
    pixel_acc = compute_pixel_accuracy(all_preds, all_targets)
    
    return avg_loss, mean_iou, pixel_acc, iou_per_class


def validate(model, dataloader, criterion, device):
    """Validate model."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item()
            
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds)
            all_targets.append(masks)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = running_loss / len(dataloader)
    
    # Compute metrics
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    iou_per_class, mean_iou = compute_iou_per_class(all_preds, all_targets)
    pixel_acc = compute_pixel_accuracy(all_preds, all_targets)
    
    return avg_loss, mean_iou, pixel_acc, iou_per_class


def main():
    # Load configuration
    config = load_config()
    
    # Set device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set seed for reproducibility
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['seed'])
    
    # Create output directory
    output_dir = config['output']['dir']
    os.makedirs(output_dir, exist_ok=True)
    
    # Create datasets
    print("Loading datasets...")
    train_transform = get_train_transform(config)
    val_transform = get_val_transform(config)
    
    train_dataset = OffRoadDataset(
        images_dir=config['dataset']['train_images'],
        masks_dir=config['dataset']['train_masks'],
        transform=train_transform
    )
    
    val_dataset = OffRoadDataset(
        images_dir=config['dataset']['val_images'],
        masks_dir=config['dataset']['val_masks'],
        transform=val_transform
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Create model
    print("Creating model...")
    model = get_model(
        num_classes=config['model']['num_classes'],
        pretrained=config['model']['pretrained']
    )
    model = model.to(device)
    
    # Compute class weights if needed
    class_weights = None
    if config['loss']['use_class_weights']:
        print("Computing class weights...")
        class_weights = compute_class_weights(train_dataset, config['model']['num_classes'])
        class_weights = class_weights.to(device)
    
    # Create loss function
    criterion = CombinedLoss(
        ce_weight=config['loss']['ce_weight'],
        dice_weight=config['loss']['dice_weight'],
        class_weights=class_weights
    )
    
    # Create optimizer
    optimizer = Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    # Create scheduler
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config['training']['num_epochs'],
        eta_min=config['training']['scheduler_params']['eta_min']
    )
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_iou': [],
        'val_iou': [],
        'train_pixel_acc': [],
        'val_pixel_acc': []
    }
    
    best_val_iou = 0.0
    best_model_path = os.path.join(output_dir, 'best_model.pth')
    
    # Training loop
    print("\nStarting training...")
    print("=" * 80)
    
    num_epochs = config['training']['num_epochs']
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 80)
        
        # Train
        train_loss, train_iou, train_acc, train_iou_per_class = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_iou, val_acc, val_iou_per_class = validate(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        scheduler.step()
        
        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_iou'].append(train_iou)
        history['val_iou'].append(val_iou)
        history['train_pixel_acc'].append(train_acc)
        history['val_pixel_acc'].append(val_acc)
        
        # Print metrics
        print(f"Train Loss: {train_loss:.4f} | Train mIoU: {train_iou:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val mIoU: {val_iou:.4f} | Val Acc: {val_acc:.4f}")
        
        # Print per-class IoU
        print("\nPer-class IoU (Validation):")
        for i, class_name in enumerate(OffRoadDataset.CLASS_NAMES):
            iou_val = val_iou_per_class[i] if not np.isnan(val_iou_per_class[i]) else 0.0
            print(f"  {class_name:20s}: {iou_val:.4f}")
        
        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), best_model_path)
            print(f"\n✓ Saved best model (Val mIoU: {best_val_iou:.4f})")
        
        # Save checkpoint
        if epoch % config['output']['checkpoint_freq'] == 0:
            checkpoint_path = os.path.join(output_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_iou': val_iou,
                'history': history
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
        
        # Save sample predictions periodically
        if epoch % config['output']['checkpoint_freq'] == 0:
            save_sample_predictions(
                model, val_loader, device, output_dir,
                num_samples=config['output']['num_sample_predictions'],
                class_names=OffRoadDataset.CLASS_NAMES
            )
    
    # Save final model
    final_model_path = os.path.join(output_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"\nSaved final model to {final_model_path}")
    
    # Save training curves
    print("\nSaving training curves...")
    save_training_curves(history, output_dir)
    
    # Save final sample predictions
    print("\nSaving final sample predictions...")
    save_sample_predictions(
        model, val_loader, device, output_dir,
        num_samples=config['output']['num_sample_predictions'],
        class_names=OffRoadDataset.CLASS_NAMES
    )
    
    # Print final summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Best Val mIoU: {best_val_iou:.4f}")
    print(f"Final Val mIoU: {history['val_iou'][-1]:.4f}")
    print(f"Final Val Loss: {history['val_loss'][-1]:.4f}")
    print(f"\nOutputs saved to: {output_dir}/")
    print("  - best_model.pth")
    print("  - final_model.pth")
    print("  - loss_curve.png")
    print("  - iou_curve.png")
    print("  - sample_predictions/")


if __name__ == '__main__':
    main()

