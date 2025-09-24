"""
Example usage script for the Trash Detection project.
This script demonstrates how to use the trained model for inference.
"""

import torch
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import logging

from config import *
from utils import (
    get_device,
    apply_nms,
    draw_boxes_on_image,
    load_checkpoint
)
from transformers import (
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
    AutoImageProcessor
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrashDetector:
    """
    Simple wrapper class for trash detection inference.
    """
    
    def __init__(self, model_path: str):
        self.device = get_device()
        self.model = None
        self.processor = None
        self.model_path = model_path
        self.class_names = CLASS_NAMES
        
        self.load_model()
    
    def load_model(self):
        """Load the trained model."""
        logger.info(f"Loading model from {self.model_path}")
        
        try:
            # Load processor
            self.processor = AutoImageProcessor.from_pretrained("microsoft/rtdetr-50")
            
            # Load model
            self.model = RTDetrV2ForObjectDetection.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("Model loaded successfully!")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect(self, image_path: str, confidence_threshold: float = 0.5):
        """
        Detect trash objects in an image.
        
        Args:
            image_path: Path to the input image
            confidence_threshold: Minimum confidence for detections
            
        Returns:
            Tuple of (annotated_image, detections)
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        # Preprocess
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values)
        
        # Post-process
        predictions = self.processor.post_process_object_detection(
            outputs,
            threshold=confidence_threshold,
            target_sizes=[original_size]
        )[0]
        
        # Apply NMS
        if len(predictions['boxes']) > 0:
            boxes, scores, labels = apply_nms(
                predictions['boxes'],
                predictions['scores'], 
                predictions['labels'],
                NMS_THRESHOLD
            )
        else:
            boxes = torch.empty((0, 4))
            scores = torch.empty(0)
            labels = torch.empty(0, dtype=torch.int64)
        
        # Create annotated image
        annotated_image = draw_boxes_on_image(
            image, boxes, labels, scores, self.class_names
        )
        
        # Prepare detections info
        detections = []
        for box, score, label in zip(boxes, scores, labels):
            detections.append({
                'class': self.class_names[int(label)],
                'confidence': float(score),
                'bbox': box.tolist()
            })
        
        return annotated_image, detections

def main():
    """Example usage of the TrashDetector."""
    
    # Example image path (you'll need to provide a real image)
    image_path = "example_image.jpg"
    
    # Check if image exists
    if not Path(image_path).exists():
        logger.warning(f"Example image {image_path} not found!")
        logger.info("Please provide a valid image path to test the detector.")
        return
    
    # Model path (adjust as needed)
    model_path = "models/best_model"  # or "checkpoints/best_model.pt"
    
    try:
        # Create detector
        detector = TrashDetector(model_path)
        
        # Run detection
        logger.info(f"Running detection on {image_path}")
        annotated_image, detections = detector.detect(image_path)
        
        # Display results
        print(f"\n🎯 Detection Results:")
        print(f"Found {len(detections)} objects:")
        
        for i, detection in enumerate(detections):
            print(f"  {i+1}. {detection['class']} (confidence: {detection['confidence']:.3f})")
        
        # Save annotated image
        output_path = "detection_result.jpg"
        annotated_image.save(output_path)
        logger.info(f"Annotated image saved to {output_path}")
        
        # Display image (if matplotlib is available)
        try:
            plt.figure(figsize=(12, 8))
            plt.imshow(annotated_image)
            plt.title(f"Trash Detection Results - {len(detections)} objects found")
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        except Exception as e:
            logger.info(f"Could not display image: {e}")
        
    except Exception as e:
        logger.error(f"Error during detection: {e}")
        logger.info("Make sure you have trained a model first!")

if __name__ == "__main__":
    main()
