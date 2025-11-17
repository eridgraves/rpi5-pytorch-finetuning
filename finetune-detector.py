#!/usr/bin/env python3
"""
Fine-tune object detection model for Raspberry Pi 5
Supports COCO-format datasets with efficient training pipeline
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import json
import os
from PIL import Image
import numpy as np
from pycocotools.coco import COCO
import argparse
from tqdm import tqdm
import time


class COCODataset(Dataset):
    """COCO format dataset loader"""
    
    def __init__(self, root_dir, annotation_file, transforms=None):
        """
        Args:
            root_dir: Directory with all the images
            annotation_file: Path to COCO format JSON annotation file
            transforms: Optional transforms to apply
        """
        self.root_dir = root_dir
        self.transforms = transforms
        self.coco = COCO(annotation_file)
        self.ids = list(sorted(self.coco.imgs.keys()))
        
        # Create category mapping (COCO category IDs to continuous indices)
        self.cat_ids = sorted(self.coco.getCatIds())
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(self.cat_ids)}
        
    def __getitem__(self, index):
        coco = self.coco
        img_id = self.ids[index]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        # Load image
        img_info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.root_dir, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')
        
        # Get bounding boxes and labels
        boxes = []
        labels = []
        areas = []
        iscrowd = []
        
        for ann in anns:
            # COCO format: [x, y, width, height]
            x, y, w, h = ann['bbox']
            # Convert to [x1, y1, x2, y2]
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label[ann['category_id']])
            areas.append(ann.get('area', w * h))
            iscrowd.append(ann.get('iscrowd', 0))
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)
        image_id = torch.tensor([img_id])
        
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': image_id,
            'area': areas,
            'iscrowd': iscrowd
        }
        
        if self.transforms:
            img = self.transforms(img)
        else:
            img = torchvision.transforms.ToTensor()(img)
        
        return img, target
    
    def __len__(self):
        return len(self.ids)
    
    def get_num_classes(self):
        """Returns number of classes (including background)"""
        return len(self.cat_ids) + 1


def get_transform(train=True):
    """Data augmentation transforms"""
    transforms = []
    transforms.append(torchvision.transforms.ToTensor())
    if train:
        # Add augmentation for training
        transforms.append(torchvision.transforms.RandomHorizontalFlip(0.5))
    return torchvision.transforms.Compose(transforms)


def get_model(num_classes, pretrained=True):
    """
    Get MobileNetV3-based Faster R-CNN model optimized for RPi5

    Args:
        num_classes: Number of classes (including background)
        pretrained: Use pretrained weights
    """
    # Load pretrained model
    model = fasterrcnn_mobilenet_v3_large_fpn(pretrained=pretrained)
    
    # Replace the classifier head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model


def collate_fn(batch):
    """Custom collate function for batching"""
    return tuple(zip(*batch))


def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=10):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    
    progress_bar = tqdm(data_loader, desc=f'Epoch {epoch}')
    
    for i, (images, targets) in enumerate(progress_bar):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        
        running_loss += losses.item()
        
        if i % print_freq == 0:
            progress_bar.set_postfix({
                'loss': f'{losses.item():.4f}',
                'avg_loss': f'{running_loss / (i + 1):.4f}'
            })
    
    return running_loss / len(data_loader)


@torch.no_grad()
def evaluate(model, data_loader, device):
    """Evaluate the model"""
    model.eval()
    
    print("Running evaluation...")
    for images, targets in tqdm(data_loader):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Forward pass
        outputs = model(images)
    
    return outputs


def main():
    parser = argparse.ArgumentParser(description='Fine-tune object detection for RPi5')
    parser.add_argument('--data-dir', required=True, help='Path to images directory')
    parser.add_argument('--train-ann', required=True, help='Path to training annotations JSON')
    parser.add_argument('--val-ann', help='Path to validation annotations JSON')
    parser.add_argument('--output-dir', default='./output', help='Output directory')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=2, help='Batch size (small for RPi5)')
    parser.add_argument('--lr', type=float, default=0.005, help='Learning rate')
    parser.add_argument('--num-workers', type=int, default=2, help='Number of data loading workers')
    parser.add_argument('--pretrained', action='store_true', default=True, help='Use pretrained weights')
    parser.add_argument('--resume', help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device configuration (RPi5 will use CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = COCODataset(
        root_dir=args.data_dir,
        annotation_file=args.train_ann,
        transforms=get_transform(train=True)
    )
    
    num_classes = train_dataset.get_num_classes()
    print(f"Number of classes: {num_classes} (including background)")
    
    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = None
    if args.val_ann:
        val_dataset = COCODataset(
            root_dir=args.data_dir,
            annotation_file=args.val_ann,
            transforms=get_transform(train=False)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True if device.type == 'cuda' else False
        )
    
    # Model
    print("Initializing model...")
    model = get_model(num_classes, pretrained=args.pretrained)
    model.to(device)
    
    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    
    # Learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    print("Starting training...")
    best_loss = float('inf')
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        avg_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        
        # Update learning rate
        lr_scheduler.step()
        
        print(f"Epoch {epoch}: Average Loss = {avg_loss:.4f}, LR = {optimizer.param_groups[0]['lr']:.6f}")
        
        # Validation
        if val_loader:
            evaluate(model, val_loader, device)
        
        # Save checkpoint
        checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_model_path = os.path.join(args.output_dir, 'best_model.pth')
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with loss {best_loss:.4f}")
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"Training complete! Final model saved to {final_model_path}")
    
    # Export to TorchScript for deployment
    print("Exporting to TorchScript...")
    model.eval()
    script_model = torch.jit.script(model)
    script_path = os.path.join(args.output_dir, 'model_scripted.pt')
    script_model.save(script_path)
    print(f"TorchScript model saved to {script_path}")


if __name__ == '__main__':
    main()