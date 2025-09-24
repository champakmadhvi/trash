"""
Gradio demo application for RT-DETR v2 trash detection model.
This script creates an interactive web interface where users can upload images
and get real-time object detection predictions with bounding boxes and labels.
"""

import gradio as gr
import torch
import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import logging
import argparse
from typing import Tuple, List, Dict, Any
import json

from transformers import (
    RTDetrV2Config, 
    RTDetrV2ForObjectDetection,
    AutoImageProcessor
)

from config import *
from utils import (
    apply_nms,
    draw_boxes_on_image,
    get_device,
    load_checkpoint
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrashDetectorApp:
    """
    Gradio application for trash detection using RT-DETR v2 model.
    """
    
    def __init__(self, model_path: str = None):
        self.device = get_device()
        self.model = None
        self.processor = None
        self.model_path = model_path or str(MODEL_DIR / "best_model")
        self.class_names = CLASS_NAMES
        self.class_colors = CLASS_COLORS
        
        # Load model
        self.load_model()
        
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
            
            logger.info("Model loaded successfully for inference")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            # Try loading from checkpoint
            try:
                self.load_checkpoint_model()
            except Exception as e2:
                logger.error(f"Failed to load checkpoint: {e2}")
                raise
    
    def load_checkpoint_model(self):
        """Load model from checkpoint file."""
        logger.info(f"Loading model from checkpoint: {self.model_path}")
        
        # Load processor
        self.processor = AutoImageProcessor.from_pretrained("microsoft/rtdetr-50")
        
        # Create model configuration
        config = RTDetrV2Config(
            num_labels=NUM_CLASSES,
            id2label={i: self.class_names[i] for i in range(NUM_CLASSES)},
            label2id={self.class_names[i]: i for i in range(NUM_CLASSES)}
        )
        
        # Initialize model
        self.model = RTDetrV2ForObjectDetection(config)
        
        # Load checkpoint
        checkpoint = load_checkpoint(Path(self.model_path), self.model)
        
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Checkpoint loaded successfully")
    
    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """
        Preprocess image for model inference.
        
        Args:
            image: PIL Image
            
        Returns:
            Preprocessed image tensor
        """
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Process with the model's processor
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        
        return pixel_values
    
    def postprocess_predictions(self, outputs: Dict[str, torch.Tensor], 
                              original_size: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Post-process model outputs to get final predictions.
        
        Args:
            outputs: Model outputs
            original_size: Original image size (width, height)
            
        Returns:
            Tuple of (boxes, scores, labels)
        """
        # Post-process with the processor
        predictions = self.processor.post_process_object_detection(
            outputs,
            threshold=CONFIDENCE_THRESHOLD,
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
        
        return boxes, scores, labels
    
    def predict(self, image: Image.Image, confidence_threshold: float = 0.5) -> Tuple[Image.Image, str]:
        """
        Run inference on uploaded image.
        
        Args:
            image: PIL Image to process
            confidence_threshold: Confidence threshold for predictions
            
        Returns:
            Tuple of (annotated_image, prediction_info)
        """
        if image is None:
            return None, "Please upload an image"
        
        try:
            # Store original size
            original_size = image.size  # (width, height)
            
            # Preprocess image
            pixel_values = self.preprocess_image(image)
            
            # Run inference
            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)
            
            # Post-process predictions
            boxes, scores, labels = self.postprocess_predictions(outputs, original_size)
            
            # Filter by confidence threshold
            if len(scores) > 0:
                mask = scores >= confidence_threshold
                boxes = boxes[mask]
                scores = scores[mask]
                labels = labels[mask]
            
            # Create annotated image
            annotated_image = draw_boxes_on_image(
                image, boxes, labels, scores, self.class_names
            )
            
            # Create prediction info
            num_detections = len(boxes)
            prediction_info = f"Detected {num_detections} objects:\n\n"
            
            if num_detections > 0:
                for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
                    class_name = self.class_names[int(label)]
                    prediction_info += f"{i+1}. {class_name} (confidence: {score:.3f})\n"
            else:
                prediction_info += "No objects detected above confidence threshold."
            
            return annotated_image, prediction_info
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return image, f"Error during prediction: {str(e)}"
    
    def batch_predict(self, images: List[Image.Image], 
                     confidence_threshold: float = 0.5) -> List[Tuple[Image.Image, str]]:
        """
        Run batch inference on multiple images.
        
        Args:
            images: List of PIL Images
            confidence_threshold: Confidence threshold for predictions
            
        Returns:
            List of tuples (annotated_image, prediction_info)
        """
        results = []
        for image in images:
            if image is not None:
                annotated_img, info = self.predict(image, confidence_threshold)
                results.append((annotated_img, info))
            else:
                results.append((None, "No image provided"))
        
        return results
    
    def create_interface(self) -> gr.Blocks:
        """
        Create the Gradio interface.
        
        Returns:
            Gradio Blocks interface
        """
        # Custom CSS for better styling
        css = """
        .gradio-container {
            max-width: 1200px !important;
        }
        .main-header {
            text-align: center;
            margin-bottom: 30px;
        }
        .prediction-info {
            background-color: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #007bff;
        }
        """
        
        with gr.Blocks(css=css, title=GRADIO_TITLE) as interface:
            # Header
            gr.HTML(f"""
            <div class="main-header">
                <h1>🗑️ {GRADIO_TITLE}</h1>
                <p style="font-size: 18px; color: #666;">{GRADIO_DESCRIPTION}</p>
            </div>
            """)
            
            with gr.Tab("Single Image Detection"):
                with gr.Row():
                    with gr.Column(scale=1):
                        # Input components
                        input_image = gr.Image(
                            type="pil",
                            label="Upload Image",
                            height=400
                        )
                        
                        confidence_slider = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=CONFIDENCE_THRESHOLD,
                            step=0.05,
                            label="Confidence Threshold",
                            info="Adjust to filter low-confidence predictions"
                        )
                        
                        predict_btn = gr.Button(
                            "🔍 Detect Objects",
                            variant="primary",
                            size="lg"
                        )
                    
                    with gr.Column(scale=1):
                        # Output components
                        output_image = gr.Image(
                            label="Detection Results",
                            height=400
                        )
                        
                        prediction_info = gr.Textbox(
                            label="Detection Details",
                            lines=10,
                            interactive=False,
                            elem_classes=["prediction-info"]
                        )
                
                # Connect components
                predict_btn.click(
                    fn=self.predict,
                    inputs=[input_image, confidence_slider],
                    outputs=[output_image, prediction_info]
                )
                
                # Auto-predict on image upload
                input_image.change(
                    fn=self.predict,
                    inputs=[input_image, confidence_slider],
                    outputs=[output_image, prediction_info]
                )
            
            with gr.Tab("Batch Detection"):
                with gr.Row():
                    with gr.Column():
                        batch_images = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="Upload Multiple Images"
                        )
                        
                        batch_confidence = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=CONFIDENCE_THRESHOLD,
                            step=0.05,
                            label="Confidence Threshold"
                        )
                        
                        batch_predict_btn = gr.Button(
                            "🔍 Detect Objects (Batch)",
                            variant="primary"
                        )
                    
                    with gr.Column():
                        batch_output = gr.Gallery(
                            label="Batch Detection Results",
                            show_label=True,
                            elem_id="gallery",
                            columns=2,
                            rows=2,
                            height=600
                        )
                
                batch_predict_btn.click(
                    fn=self.batch_predict,
                    inputs=[batch_images, batch_confidence],
                    outputs=batch_output
                )
            
            with gr.Tab("Model Information"):
                gr.HTML(f"""
                <div style="padding: 20px;">
                    <h2>Model Information</h2>
                    <ul>
                        <li><strong>Model:</strong> RT-DETR v2 (Real-Time Detection Transformer)</li>
                        <li><strong>Classes:</strong> {len(self.class_names)} classes</li>
                        <li><strong>Input Size:</strong> {IMAGE_SIZE}x{IMAGE_SIZE} pixels</li>
                        <li><strong>Confidence Threshold:</strong> {CONFIDENCE_THRESHOLD}</li>
                        <li><strong>NMS Threshold:</strong> {NMS_THRESHOLD}</li>
                    </ul>
                    
                    <h3>Detected Classes</h3>
                    <ul>
                        {''.join([f'<li><span style="color: rgb{class_color};">●</span> {class_name}</li>' 
                                for class_name, class_color in zip(self.class_names[1:], self.class_colors[1:])])}
                    </ul>
                    
                    <h3>Usage Instructions</h3>
                    <ol>
                        <li>Upload an image using the file picker or drag and drop</li>
                        <li>Adjust the confidence threshold if needed</li>
                        <li>Click "Detect Objects" or wait for auto-detection</li>
                        <li>View the results with bounding boxes and labels</li>
                    </ol>
                    
                    <h3>Tips for Better Results</h3>
                    <ul>
                        <li>Use clear, well-lit images</li>
                        <li>Ensure objects are not too small or blurry</li>
                        <li>Try different confidence thresholds</li>
                        <li>For batch processing, upload multiple images at once</li>
                    </ul>
                </div>
                """)
            
            # Footer
            gr.HTML("""
            <div style="text-align: center; margin-top: 30px; color: #666;">
                <p>Built with RT-DETR v2 and Gradio | 
                <a href="https://huggingface.co/transformers/model_doc/rtdetr.html" target="_blank">Model Documentation</a></p>
            </div>
            """)
        
        return interface
    
    def launch(self, share: bool = GRADIO_SHARE, server_port: int = GRADIO_SERVER_PORT):
        """
        Launch the Gradio interface.
        
        Args:
            share: Whether to create a public link
            server_port: Port to run the server on
        """
        interface = self.create_interface()
        
        logger.info(f"Launching Gradio interface on port {server_port}")
        
        interface.launch(
            share=share,
            server_port=server_port,
            server_name="0.0.0.0" if share else "127.0.0.1"
        )


def main():
    """Main function to run the Gradio app."""
    parser = argparse.ArgumentParser(description="Launch Trash Detection Gradio App")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to model checkpoint or saved model directory"
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=GRADIO_SHARE,
        help="Create a public link"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=GRADIO_SERVER_PORT,
        help="Port to run the server on"
    )
    
    args = parser.parse_args()
    
    logger.info("=" * 50)
    logger.info("RT-DETR v2 Trash Detection Gradio App")
    logger.info("=" * 50)
    
    try:
        # Create and launch app
        app = TrashDetectorApp(args.model_path)
        app.launch(share=args.share, server_port=args.port)
        
    except Exception as e:
        logger.error(f"Failed to launch app: {e}")
        raise


if __name__ == "__main__":
    main()
