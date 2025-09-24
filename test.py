"""
Testing script for RT-DETR v2 model on trash detection dataset.
This script loads a trained model and evaluates it on the test set,
computing COCO metrics and saving prediction visualizations.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    RTDetrV2Config, 
    RTDetrV2ForObjectDetection,
    AutoImageProcessor
)
from PIL import Image
import numpy as np
from pathlib import Path
import logging
import json
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import *
from utils import (
    load_and_prepare_dataset,
    collate_fn,
    compute_coco_metrics,
    apply_nms,
    draw_boxes_on_image,
    save_predictions,
    setup_logging,
    get_device,
    load_checkpoint
)

# Set up logging
setup_logging()
logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluator class for RT-DETR v2 object detection model.
    """
    
    def __init__(self, model_path: str = None):
        self.device = get_device()
        self.model = None
        self.processor = None
        self.test_dataset = None
        self.test_loader = None
        self.model_path = model_path or str(MODEL_DIR / "best_model")
        
    def load_model(self):
        """Load the trained model and processor."""
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            # Load processor
            self.processor = AutoImageProcessor.from_pretrained(self.model_path)
            
            # Load model
            self.model = RTDetrV2ForObjectDetection.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def load_checkpoint_model(self, checkpoint_path: str):
        """Load model from checkpoint file."""
        logger.info(f"Loading model from checkpoint: {checkpoint_path}")
        
        try:
            # Load processor
            self.processor = AutoImageProcessor.from_pretrained("microsoft/rtdetr-50")
            
            # Create model configuration
            config = RTDetrV2Config(
                num_labels=NUM_CLASSES,
                id2label={i: CLASS_NAMES[i] for i in range(NUM_CLASSES)},
                label2id={CLASS_NAMES[i]: i for i in range(NUM_CLASSES)}
            )
            
            # Initialize model
            self.model = RTDetrV2ForObjectDetection(config)
            
            # Load checkpoint
            checkpoint = load_checkpoint(Path(checkpoint_path), self.model)
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Checkpoint loaded successfully - Epoch: {checkpoint['epoch']}")
            
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            raise
    
    def setup_data(self):
        """Load and prepare the test dataset."""
        logger.info("Loading test dataset...")
        
        # Load datasets (we only need the test dataset)
        _, self.test_dataset = load_and_prepare_dataset()
        
        # Create data loader
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True
        )
        
        logger.info(f"Test loader: {len(self.test_loader)} batches")
    
    def evaluate_model(self) -> dict:
        """
        Evaluate the model on the test set.
        
        Returns:
            Dictionary containing evaluation metrics
        """
        logger.info("Starting model evaluation...")
        
        self.model.eval()
        all_predictions = []
        all_targets = []
        all_images = []
        
        total_loss = 0.0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(self.test_loader, desc="Evaluating")):
                pixel_values = batch["pixel_values"].to(self.device)
                labels = batch["labels"]
                
                # Forward pass
                outputs = self.model(pixel_values=pixel_values)
                
                # Process predictions
                predictions = self.processor.post_process_object_detection(
                    outputs,
                    threshold=CONFIDENCE_THRESHOLD,
                    target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)] * len(pixel_values)
                )
                
                # Apply NMS to predictions
                for i, pred in enumerate(predictions):
                    if len(pred['boxes']) > 0:
                        # Apply NMS
                        boxes, scores, labels_pred = apply_nms(
                            pred['boxes'],
                            pred['scores'],
                            pred['labels'],
                            NMS_THRESHOLD
                        )
                        
                        all_predictions.append({
                            'boxes': boxes,
                            'scores': scores,
                            'labels': labels_pred
                        })
                    else:
                        all_predictions.append({
                            'boxes': torch.empty((0, 4)),
                            'scores': torch.empty(0),
                            'labels': torch.empty(0, dtype=torch.int64)
                        })
                    
                    # Store targets
                    target = labels[i]
                    all_targets.append({
                        'boxes': target['boxes'],
                        'labels': target['labels']
                    })
                    
                    # Store original images for visualization
                    # Convert normalized pixel values back to image
                    img = pixel_values[i].cpu()
                    img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                    img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                    img = torch.clamp(img, 0, 1)
                    img = transforms.ToPILImage()(img)
                    all_images.append(img)
        
        # Compute COCO metrics
        logger.info("Computing COCO metrics...")
        metrics = compute_coco_metrics(all_predictions, all_targets)
        
        # Log results
        logger.info("=" * 50)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 50)
        
        for metric_name, value in metrics.items():
            logger.info(f"{metric_name}: {value:.4f}")
        
        return {
            'predictions': all_predictions,
            'targets': all_targets,
            'images': all_images,
            'metrics': metrics
        }
    
    def visualize_predictions(self, results: dict, num_samples: int = 10, 
                            save_dir: Path = None) -> None:
        """
        Visualize predictions on sample images.
        
        Args:
            results: Results from evaluate_model()
            num_samples: Number of samples to visualize
            save_dir: Directory to save visualization images
        """
        if save_dir is None:
            save_dir = OUTPUT_DIR / "predictions"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Visualizing {num_samples} sample predictions...")
        
        predictions = results['predictions']
        targets = results['targets']
        images = results['images']
        
        for i in range(min(num_samples, len(images))):
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
            
            # Ground truth
            target_img = draw_boxes_on_image(images[i], targets[i]['boxes'], targets[i]['labels'])
            ax1.imshow(target_img)
            ax1.set_title("Ground Truth")
            ax1.axis('off')
            
            # Predictions
            if len(predictions[i]['boxes']) > 0:
                pred_img = draw_boxes_on_image(
                    images[i], 
                    predictions[i]['boxes'], 
                    predictions[i]['labels'],
                    predictions[i]['scores']
                )
            else:
                pred_img = images[i]
            
            ax2.imshow(pred_img)
            ax2.set_title("Predictions")
            ax2.axis('off')
            
            plt.tight_layout()
            plt.savefig(save_dir / f"sample_{i:03d}.png", dpi=150, bbox_inches='tight')
            plt.close()
        
        logger.info(f"Visualizations saved to {save_dir}")
    
    def save_detailed_results(self, results: dict, save_path: Path = None) -> None:
        """
        Save detailed evaluation results to JSON file.
        
        Args:
            results: Results from evaluate_model()
            save_path: Path to save results
        """
        if save_path is None:
            save_path = OUTPUT_DIR / "evaluation_results.json"
        
        # Prepare results for JSON serialization
        serializable_results = {
            'metrics': results['metrics'],
            'model_path': self.model_path,
            'num_test_samples': len(results['predictions']),
            'confidence_threshold': CONFIDENCE_THRESHOLD,
            'nms_threshold': NMS_THRESHOLD
        }
        
        # Save to file
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Detailed results saved to {save_path}")
    
    def run_evaluation(self, save_visualizations: bool = True, 
                      num_visualizations: int = 10) -> dict:
        """
        Run complete evaluation pipeline.
        
        Args:
            save_visualizations: Whether to save prediction visualizations
            num_visualizations: Number of visualizations to save
            
        Returns:
            Evaluation results dictionary
        """
        # Load model
        if self.model_path.endswith('.pt'):
            self.load_checkpoint_model(self.model_path)
        else:
            self.load_model()
        
        # Setup data
        self.setup_data()
        
        # Evaluate model
        results = self.evaluate_model()
        
        # Save visualizations
        if save_visualizations:
            self.visualize_predictions(results, num_visualizations)
        
        # Save detailed results
        self.save_detailed_results(results)
        
        return results


def main():
    """Main function to run evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate RT-DETR v2 model")
    parser.add_argument(
        "--model_path", 
        type=str, 
        default=None,
        help="Path to model checkpoint or saved model directory"
    )
    parser.add_argument(
        "--save_visualizations", 
        action="store_true", 
        default=True,
        help="Save prediction visualizations"
    )
    parser.add_argument(
        "--num_visualizations", 
        type=int, 
        default=10,
        help="Number of visualizations to save"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 50)
    logger.info("RT-DETR v2 Trash Detection Evaluation")
    logger.info("=" * 50)
    
    # Create evaluator and run evaluation
    evaluator = Evaluator(args.model_path)
    results = evaluator.run_evaluation(
        save_visualizations=args.save_visualizations,
        num_visualizations=args.num_visualizations
    )
    
    # Print summary
    logger.info("=" * 50)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 50)
    logger.info(f"Model Path: {evaluator.model_path}")
    logger.info(f"Test Samples: {len(results['predictions'])}")
    logger.info(f"mAP: {results['metrics'].get('mAP', 0):.4f}")
    logger.info(f"mAP@0.5: {results['metrics'].get('mAP_50', 0):.4f}")
    logger.info(f"mAP@0.75: {results['metrics'].get('mAP_75', 0):.4f}")
    
    logger.info("Evaluation completed successfully!")


if __name__ == "__main__":
    main()
