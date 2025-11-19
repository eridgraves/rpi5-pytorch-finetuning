#!/usr/bin/env python3
"""
Offline data augmentation for object detection datasets.
Generates augmented images with properly transformed bounding boxes.
Outputs COCO-format annotations compatible with finetune-detector.py
"""

import json
import os
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import argparse
from pathlib import Path
import math
from tqdm import tqdm

# Try to import albumentations for advanced transforms
try:
    import albumentations as A
    from albumentations.core.transforms_interface import ImageOnlyTransform
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    print("Warning: albumentations not installed. Using basic PIL transforms.")
    print("For better augmentation, install: pip install albumentations")


def load_coco_annotations(annotation_file):
    """Load COCO format annotations"""
    with open(annotation_file, 'r') as f:
        return json.load(f)


def save_coco_annotations(annotations, output_file):
    """Save COCO format annotations"""
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)


class PILAugmentor:
    """Fallback augmentor using PIL when albumentations is not available"""

    def __init__(self):
        pass

    def augment(self, image, bboxes, aug_type):
        """
        Apply augmentation to image and bboxes

        Args:
            image: PIL Image
            bboxes: List of [x, y, w, h] in COCO format
            aug_type: Type of augmentation to apply

        Returns:
            augmented_image, augmented_bboxes
        """
        img_w, img_h = image.size
        new_bboxes = [list(box) for box in bboxes]  # Deep copy

        if aug_type == 'hflip':
            # Horizontal flip
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            for i, box in enumerate(new_bboxes):
                x, y, w, h = box
                new_x = img_w - x - w
                new_bboxes[i] = [new_x, y, w, h]

        elif aug_type == 'vflip':
            # Vertical flip
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            for i, box in enumerate(new_bboxes):
                x, y, w, h = box
                new_y = img_h - y - h
                new_bboxes[i] = [x, new_y, w, h]

        elif aug_type == 'brightness':
            # Random brightness
            factor = random.uniform(0.6, 1.4)
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(factor)

        elif aug_type == 'contrast':
            # Random contrast
            factor = random.uniform(0.6, 1.4)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(factor)

        elif aug_type == 'saturation':
            # Random saturation
            factor = random.uniform(0.6, 1.4)
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(factor)

        elif aug_type == 'blur':
            # Gaussian blur
            radius = random.uniform(0.5, 2.0)
            image = image.filter(ImageFilter.GaussianBlur(radius=radius))

        elif aug_type == 'noise':
            # Add Gaussian noise
            img_array = np.array(image)
            noise = np.random.normal(0, random.uniform(5, 20), img_array.shape)
            img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
            image = Image.fromarray(img_array)

        elif aug_type == 'rotate':
            # Rotate image and adjust bboxes
            angle = random.uniform(-20, 20)
            image, new_bboxes = self._rotate_with_bboxes(image, bboxes, angle)

        elif aug_type == 'scale':
            # Scale/zoom
            scale = random.uniform(0.8, 1.2)
            image, new_bboxes = self._scale_with_bboxes(image, bboxes, scale)

        return image, new_bboxes

    def _rotate_with_bboxes(self, image, bboxes, angle):
        """Rotate image and transform bounding boxes"""
        img_w, img_h = image.size

        # Rotate image
        rotated = image.rotate(angle, expand=True, fillcolor=(128, 128, 128))
        new_w, new_h = rotated.size

        # Calculate rotation matrix
        angle_rad = math.radians(-angle)  # PIL rotates counter-clockwise
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # Center of original and rotated images
        cx_old, cy_old = img_w / 2, img_h / 2
        cx_new, cy_new = new_w / 2, new_h / 2

        new_bboxes = []
        for box in bboxes:
            x, y, w, h = box

            # Get corners of bbox
            corners = [
                (x, y),
                (x + w, y),
                (x + w, y + h),
                (x, y + h)
            ]

            # Rotate each corner
            rotated_corners = []
            for px, py in corners:
                # Translate to origin
                px -= cx_old
                py -= cy_old
                # Rotate
                new_px = px * cos_a - py * sin_a
                new_py = px * sin_a + py * cos_a
                # Translate to new center
                new_px += cx_new
                new_py += cy_new
                rotated_corners.append((new_px, new_py))

            # Get new bounding box from rotated corners
            xs = [c[0] for c in rotated_corners]
            ys = [c[1] for c in rotated_corners]
            new_x = max(0, min(xs))
            new_y = max(0, min(ys))
            new_x2 = min(new_w, max(xs))
            new_y2 = min(new_h, max(ys))

            new_w_box = new_x2 - new_x
            new_h_box = new_y2 - new_y

            if new_w_box > 0 and new_h_box > 0:
                new_bboxes.append([new_x, new_y, new_w_box, new_h_box])

        return rotated, new_bboxes

    def _scale_with_bboxes(self, image, bboxes, scale):
        """Scale image and transform bounding boxes"""
        img_w, img_h = image.size
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Resize image
        resized = image.resize((new_w, new_h), Image.LANCZOS)

        # Scale bboxes
        new_bboxes = []
        for box in bboxes:
            x, y, w, h = box
            new_bboxes.append([
                x * scale,
                y * scale,
                w * scale,
                h * scale
            ])

        return resized, new_bboxes


def get_albumentations_transforms():
    """Get albumentations transform pipeline for aggressive augmentation"""
    transforms = {
        'hflip': A.Compose([
            A.HorizontalFlip(p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'vflip': A.Compose([
            A.VerticalFlip(p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'rotate_small': A.Compose([
            A.Rotate(limit=15, p=1.0, border_mode=0, value=(128, 128, 128)),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'], min_visibility=0.3)),

        'rotate_large': A.Compose([
            A.Rotate(limit=30, p=1.0, border_mode=0, value=(128, 128, 128)),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'], min_visibility=0.3)),

        'brightness_contrast': A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'color_jitter': A.Compose([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'blur': A.Compose([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'noise': A.Compose([
            A.GaussNoise(var_limit=(10, 50), p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'sharpen': A.Compose([
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'clahe': A.Compose([
            A.CLAHE(clip_limit=4.0, p=1.0),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'combined_light': A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.8),
            A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),

        'combined_medium': A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.7, border_mode=0, value=(128, 128, 128)),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.8),
            A.GaussNoise(var_limit=(10, 30), p=0.3),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'], min_visibility=0.3)),

        'combined_heavy': A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=25, p=0.8, border_mode=0, value=(128, 128, 128)),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.9),
            A.GaussianBlur(blur_limit=(3, 7), p=0.4),
            A.GaussNoise(var_limit=(10, 40), p=0.4),
        ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'], min_visibility=0.3)),
    }
    return transforms


def augment_dataset(input_dir, annotation_file, output_dir, num_augmentations=5):
    """
    Augment dataset with multiple transformations

    Args:
        input_dir: Directory containing original images
        annotation_file: Path to COCO format annotations
        output_dir: Directory to save augmented images
        num_augmentations: Number of augmented versions per image
    """
    # Load annotations
    coco_data = load_coco_annotations(annotation_file)

    # Create output directory
    output_images_dir = os.path.join(output_dir, 'images')
    os.makedirs(output_images_dir, exist_ok=True)

    # Initialize augmentor
    if HAS_ALBUMENTATIONS:
        transforms = get_albumentations_transforms()
        transform_names = list(transforms.keys())
    else:
        augmentor = PILAugmentor()
        transform_names = ['hflip', 'brightness', 'contrast', 'saturation',
                          'blur', 'noise', 'rotate', 'scale']

    # Create new annotation structure
    new_images = []
    new_annotations = []

    # Copy original data
    image_id_counter = 0
    annotation_id_counter = 0

    # Build image_id to annotations mapping
    img_to_anns = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    print(f"Processing {len(coco_data['images'])} images...")
    print(f"Generating {num_augmentations} augmentations per image...")

    for img_info in tqdm(coco_data['images'], desc="Augmenting"):
        # Load original image
        img_path = os.path.join(input_dir, img_info['file_name'])
        if not os.path.exists(img_path):
            print(f"Warning: Image not found: {img_path}")
            continue

        image = Image.open(img_path).convert('RGB')
        original_id = img_info['id']

        # Get annotations for this image
        anns = img_to_anns.get(original_id, [])
        bboxes = [ann['bbox'] for ann in anns]
        category_ids = [ann['category_id'] for ann in anns]

        # Save original image (copy to output)
        original_filename = f"orig_{image_id_counter:05d}.png"
        original_path = os.path.join(output_images_dir, original_filename)
        image.save(original_path)

        # Add original image to new annotations
        new_images.append({
            'id': image_id_counter,
            'file_name': original_filename,
            'width': image.size[0],
            'height': image.size[1]
        })

        # Add original annotations
        for ann, bbox, cat_id in zip(anns, bboxes, category_ids):
            new_annotations.append({
                'id': annotation_id_counter,
                'image_id': image_id_counter,
                'category_id': cat_id,
                'bbox': bbox,
                'area': bbox[2] * bbox[3],
                'iscrowd': 0,
                'segmentation': []
            })
            annotation_id_counter += 1

        image_id_counter += 1

        # Generate augmented versions
        for aug_idx in range(num_augmentations):
            # Select random transform
            transform_name = random.choice(transform_names)

            if HAS_ALBUMENTATIONS:
                # Use albumentations
                transform = transforms[transform_name]
                img_array = np.array(image)

                try:
                    result = transform(
                        image=img_array,
                        bboxes=bboxes,
                        category_ids=category_ids
                    )

                    aug_image = Image.fromarray(result['image'])
                    aug_bboxes = result['bboxes']
                    aug_cat_ids = result['category_ids']

                except Exception as e:
                    # Skip if transform fails (e.g., all bboxes removed)
                    continue
            else:
                # Use PIL augmentor
                aug_image, aug_bboxes = augmentor.augment(image, bboxes, transform_name)
                aug_cat_ids = category_ids

            # Skip if no bboxes remain
            if len(aug_bboxes) == 0:
                continue

            # Save augmented image
            aug_filename = f"aug_{image_id_counter:05d}_{transform_name}.png"
            aug_path = os.path.join(output_images_dir, aug_filename)
            aug_image.save(aug_path)

            # Add augmented image to annotations
            new_images.append({
                'id': image_id_counter,
                'file_name': aug_filename,
                'width': aug_image.size[0],
                'height': aug_image.size[1]
            })

            # Add augmented annotations
            for bbox, cat_id in zip(aug_bboxes, aug_cat_ids):
                # Ensure bbox values are valid
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
                    if w > 0 and h > 0:
                        new_annotations.append({
                            'id': annotation_id_counter,
                            'image_id': image_id_counter,
                            'category_id': cat_id,
                            'bbox': [float(x), float(y), float(w), float(h)],
                            'area': float(w * h),
                            'iscrowd': 0,
                            'segmentation': []
                        })
                        annotation_id_counter += 1

            image_id_counter += 1

    # Create final annotation file
    new_coco_data = {
        'images': new_images,
        'annotations': new_annotations,
        'categories': coco_data['categories'],
        'info': {
            'year': 2025,
            'version': '1.0',
            'description': f'Augmented dataset ({num_augmentations}x augmentation)',
            'contributor': 'augment_dataset.py',
            'date_created': str(np.datetime64('now'))
        }
    }

    # Save annotations
    output_ann_path = os.path.join(output_dir, 'annotations_augmented.json')
    save_coco_annotations(new_coco_data, output_ann_path)

    print(f"\nAugmentation complete!")
    print(f"Original images: {len(coco_data['images'])}")
    print(f"Total images: {len(new_images)}")
    print(f"Total annotations: {len(new_annotations)}")
    print(f"\nOutput saved to: {output_dir}")
    print(f"Annotations: {output_ann_path}")
    print(f"Images: {output_images_dir}")


def main():
    parser = argparse.ArgumentParser(description='Augment object detection dataset')
    parser.add_argument('--input-dir', default='./images',
                       help='Directory containing original images')
    parser.add_argument('--annotation-file', default='./result.json',
                       help='Path to COCO format annotations')
    parser.add_argument('--output-dir', default='./augmented',
                       help='Output directory for augmented dataset')
    parser.add_argument('--num-augmentations', type=int, default=5,
                       help='Number of augmented versions per image')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')

    args = parser.parse_args()

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)

    augment_dataset(
        input_dir=args.input_dir,
        annotation_file=args.annotation_file,
        output_dir=args.output_dir,
        num_augmentations=args.num_augmentations
    )


if __name__ == '__main__':
    main()
