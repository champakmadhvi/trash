"""
Utility functions for the Trash Detection Object Detection project.
Contains helper functions for data preprocessing, model evaluation, and visualization.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from datasets import Dataset as HFDataset
from transformers import AutoImageProcessor
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Tuple, Optional, Any
import json
import os
from pathlib import Path
import logging

from config import *

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrashDetectionDataset(Dataset):
    """
    Custom dataset class for trash detection with proper preprocessing.
    """
    
    def __init__(self, hf_dataset: HFDataset, processor: AutoImageProcessor, 
                 is_training: bool = True, max_size: int = IMAGE_SIZE):
        self.hf_dataset = hf_dataset
        self.processor = processor
        self.is_training = is_training
        self.max_size = max_size
        
    def __len__(self):
        return len(self.hf_dataset)
    
    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        
        # Get image
        image = item['image']
        
        # Get annotations
        annotations = item['annotations']
        
        # Process annotations to the format expected by RT-DETR
        target = self._process_annotations(annotations, image.size)
        
        # Process image and target with the processor
        encoding = self.processor(images=image, annotations=target, return_tensors="pt")
        
        # Remove batch dimension
        pixel_values = encoding["pixel_values"].squeeze(0)
        target = encoding["labels"][0]
        
        return {
            "pixel_values": pixel_values,
            "labels": target
        }
    
    def _process_annotations(self, annotations: Dict, image_size: Tuple[int, int]) -> Dict:
        """
        Process annotations to the format expected by RT-DETR.
        """
        # Convert COCO format (x_min, y_min, width, height) to (x_min, y_min, x_max, y_max)
        bboxes = []
        for bbox in annotations['bbox']:
            x_min, y_min, width, height = bbox
            x_max = x_min + width
            y_max = y_min + height
            
            # Normalize coordinates to [0, 1]
            x_min_norm = x_min / image_size[0]
            y_min_norm = y_min / image_size[1]
            x_max_norm = x_max / image_size[0]
            y_max_norm = y_max / image_size[1]
            
            bboxes.append([x_min_norm, y_min_norm, x_max_norm, y_max_norm])
        
        # Convert to target format
        target = {
            "boxes": torch.tensor(bboxes, dtype=torch.float32),
            "labels": torch.tensor(annotations['category_id'], dtype=torch.int64),
            "image_id": torch.tensor([0], dtype=torch.int64),
            "area": torch.tensor([bbox[2] * bbox[3] * image_size[0] * image_size[1] 
                                for bbox in annotations['bbox']], dtype=torch.float32),
            "iscrowd": torch.tensor([0] * len(bboxes), dtype=torch.int64)
        }
        
        return target


def collate_fn(batch):
    """
    Custom collate function for DataLoader to handle variable number of objects.
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    labels = [item["labels"] for item in batch]
    
    return {
        "pixel_values": pixel_values,
        "labels": labels
    }


def load_and_prepare_dataset(dataset_name: str = DATASET_NAME, 
                           test_size: float = 0.2,
                           processor_name: str = "microsoft/rtdetr-50") -> Tuple[TrashDetectionDataset, TrashDetectionDataset]:
    """
    Load and prepare the dataset for training and testing.
    
    Args:
        dataset_name: Name of the Hugging Face dataset
        test_size: Fraction of data to use for testing
        processor_name: Name of the image processor model
        
    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    logger.info(f"Loading dataset: {dataset_name}")
    
    # Load the dataset from Hugging Face
    dataset = HFDataset.load_dataset(dataset_name)
    
    # Get the main dataset (usually 'train' split)
    main_dataset = dataset['train']
    
    # Split into train and test
    split_dataset = main_dataset.train_test_split(test_size=test_size, seed=42)
    train_hf_dataset = split_dataset['train']
    test_hf_dataset = split_dataset['test']
    
    logger.info(f"Train samples: {len(train_hf_dataset)}")
    logger.info(f"Test samples: {len(test_hf_dataset)}")
    
    # Load processor
    processor = AutoImageProcessor.from_pretrained(processor_name)
    
    # Create custom datasets
    train_dataset = TrashDetectionDataset(train_hf_dataset, processor, is_training=True)
    test_dataset = TrashDetectionDataset(test_hf_dataset, processor, is_training=False)
    
    # Update number of classes based on actual dataset
    global NUM_CLASSES
    NUM_CLASSES = len(train_hf_dataset.features['annotations'].feature['category_id'].names)
    logger.info(f"Number of classes: {NUM_CLASSES}")
    
    return train_dataset, test_dataset


def compute_coco_metrics(predictions: List[Dict], targets: List[Dict]) -> Dict[str, float]:
    """
    Compute COCO-style metrics (mAP, precision, recall).
    
    Args:
        predictions: List of prediction dictionaries
        targets: List of target dictionaries
        
    Returns:
        Dictionary containing computed metrics
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        logger.warning("pycocotools not available. Using simplified metrics.")
        return compute_simplified_metrics(predictions, targets)
    
    # Convert to COCO format
    coco_predictions = []
    coco_targets = []
    
    for i, (pred, target) in enumerate(zip(predictions, targets)):
        # Add predictions
        for box, score, label in zip(pred['boxes'], pred['scores'], pred['labels']):
            coco_predictions.append({
                'image_id': i,
                'category_id': int(label),
                'bbox': [float(box[0]), float(box[1]), 
                        float(box[2] - box[0]), float(box[3] - box[1])],  # COCO format
                'score': float(score)
            })
        
        # Add targets
        for box, label in zip(target['boxes'], target['labels']):
            coco_targets.append({
                'image_id': i,
                'category_id': int(label),
                'bbox': [float(box[0]), float(box[1]), 
                        float(box[2] - box[0]), float(box[3] - box[1])],  # COCO format
                'area': float((box[2] - box[0]) * (box[3] - box[1])),
                'iscrowd': 0
            })
    
    # Create COCO objects
    coco_gt = COCO()
    coco_gt.dataset = {
        'images': [{'id': i} for i in range(len(predictions))],
        'annotations': coco_targets,
        'categories': [{'id': i, 'name': CLASS_NAMES[i]} for i in range(NUM_CLASSES)]
    }
    coco_gt.createIndex()
    
    coco_dt = coco_gt.loadRes(coco_predictions)
    
    # Evaluate
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    return {
        'mAP': coco_eval.stats[0],
        'mAP_50': coco_eval.stats[1],
        'mAP_75': coco_eval.stats[2],
        'mAP_small': coco_eval.stats[3],
        'mAP_medium': coco_eval.stats[4],
        'mAP_large': coco_eval.stats[5],
        'AR_1': coco_eval.stats[6],
        'AR_10': coco_eval.stats[7],
        'AR_100': coco_eval.stats[8],
        'AR_small': coco_eval.stats[9],
        'AR_medium': coco_eval.stats[10],
        'AR_large': coco_eval.stats[11]
    }


def compute_simplified_metrics(predictions: List[Dict], targets: List[Dict]) -> Dict[str, float]:
    """
    Compute simplified metrics when pycocotools is not available.
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for pred, target in zip(predictions, targets):
        pred_boxes = pred['boxes']
        pred_scores = pred['scores']
        pred_labels = pred['labels']
        
        target_boxes = target['boxes']
        target_labels = target['labels']
        
        # Simple IoU-based matching
        matched_targets = set()
        
        for i, (pred_box, pred_score, pred_label) in enumerate(zip(pred_boxes, pred_scores, pred_labels)):
            if pred_score < CONFIDENCE_THRESHOLD:
                total_fp += 1
                continue
                
            best_iou = 0
            best_target_idx = -1
            
            for j, (target_box, target_label) in enumerate(zip(target_boxes, target_labels)):
                if j in matched_targets or pred_label != target_label:
                    continue
                    
                iou = compute_iou(pred_box, target_box)
                if iou > best_iou:
                    best_iou = iou
                    best_target_idx = j
            
            if best_iou > 0.5:  # IoU threshold
                total_tp += 1
                matched_targets.add(best_target_idx)
            else:
                total_fp += 1
        
        total_fn += len(target_boxes) - len(matched_targets)
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mAP': f1  # Simplified mAP
    }


def compute_iou(box1: torch.Tensor, box2: torch.Tensor) -> float:
    """
    Compute Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1: First bounding box [x_min, y_min, x_max, y_max]
        box2: Second bounding box [x_min, y_min, x_max, y_max]
        
    Returns:
        IoU value
    """
    # Calculate intersection
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    
    # Calculate union
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def apply_nms(boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, 
              iou_threshold: float = NMS_THRESHOLD) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply Non-Maximum Suppression to remove duplicate detections.
    
    Args:
        boxes: Bounding boxes [N, 4]
        scores: Confidence scores [N]
        labels: Class labels [N]
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Filtered boxes, scores, and labels
    """
    from torchvision.ops import nms
    
    keep_indices = nms(boxes, scores, iou_threshold)
    
    return boxes[keep_indices], scores[keep_indices], labels[keep_indices]


def draw_boxes_on_image(image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor, 
                       scores: torch.Tensor, class_names: List[str] = None) -> Image.Image:
    """
    Draw bounding boxes on an image with labels and confidence scores.
    
    Args:
        image: PIL Image
        boxes: Bounding boxes [N, 4] in format [x_min, y_min, x_max, y_max]
        labels: Class labels [N]
        scores: Confidence scores [N]
        class_names: List of class names
        
    Returns:
        PIL Image with drawn boxes
    """
    if class_names is None:
        class_names = CLASS_NAMES
    
    # Convert to numpy for drawing
    img_array = np.array(image)
    img_height, img_width = img_array.shape[:2]
    
    # Create a copy for drawing
    draw_img = img_array.copy()
    
    for box, label, score in zip(boxes, labels, scores):
        # Convert normalized coordinates to pixel coordinates
        x_min = int(box[0] * img_width)
        y_min = int(box[1] * img_height)
        x_max = int(box[2] * img_width)
        y_max = int(box[3] * img_height)
        
        # Get color for this class
        color = CLASS_COLORS[int(label) % len(CLASS_COLORS)]
        
        # Draw rectangle
        cv2.rectangle(draw_img, (x_min, y_min), (x_max, y_max), color, 2)
        
        # Prepare label text
        label_text = f"{class_names[int(label)]}: {score:.2f}"
        
        # Get text size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
        
        # Draw background rectangle for text
        cv2.rectangle(draw_img, (x_min, y_min - text_height - 10), 
                     (x_min + text_width, y_min), color, -1)
        
        # Draw text
        cv2.putText(draw_img, label_text, (x_min, y_min - 5), 
                   font, font_scale, (255, 255, 255), thickness)
    
    return Image.fromarray(draw_img)


def save_predictions(predictions: List[Dict], targets: List[Dict], 
                    images: List[Image.Image], output_dir: Path, 
                    max_images: int = 10) -> None:
    """
    Save prediction visualizations to files.
    
    Args:
        predictions: List of prediction dictionaries
        targets: List of target dictionaries
        images: List of PIL Images
        output_dir: Directory to save images
        max_images: Maximum number of images to save
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, (pred, target, image) in enumerate(zip(predictions, targets, images)):
        if i >= max_images:
            break
            
        # Draw predictions
        pred_image = draw_boxes_on_image(
            image, 
            pred['boxes'], 
            pred['labels'], 
            pred['scores']
        )
        
        # Draw targets
        target_image = draw_boxes_on_image(
            image,
            target['boxes'],
            target['labels'],
            torch.ones(len(target['labels']))  # Dummy scores for targets
        )
        
        # Save images
        pred_image.save(output_dir / f"prediction_{i:03d}.jpg")
        target_image.save(output_dir / f"target_{i:03d}.jpg")


def setup_logging(log_dir: Path = LOG_DIR) -> None:
    """
    Set up logging configuration.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_dir / 'training.log')
    file_handler.setFormatter(formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)


def get_device() -> torch.device:
    """
    Get the appropriate device for computation.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    
    return device


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                   epoch: int, loss: float, metrics: Dict[str, float],
                   filepath: Path) -> None:
    """
    Save model checkpoint.
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metrics': metrics
    }
    
    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath: Path, model: torch.nn.Module, 
                   optimizer: torch.optim.Optimizer = None) -> Dict[str, Any]:
    """
    Load model checkpoint.
    """
    checkpoint = torch.load(filepath, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    logger.info(f"Checkpoint loaded from {filepath}")
    
    return checkpoint
