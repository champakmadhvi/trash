"""
Configuration file for the Trash Detection Object Detection project.
Contains all hyperparameters, paths, and settings for training and inference.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODEL_DIR, OUTPUT_DIR, CHECKPOINT_DIR]:
    dir_path.mkdir(exist_ok=True)

# Dataset configuration
DATASET_NAME = "mrdbourke/trashify_manual_labelled_images"
DATASET_CACHE_DIR = DATA_DIR / "cache"

# Model configuration
MODEL_NAME = "RTDetrV2"
IMAGE_SIZE = 640  # Standard size for RT-DETR models
NUM_CLASSES = 7  # Will be updated based on actual dataset labels

# Training configuration
BATCH_SIZE = 8
NUM_EPOCHS = 50
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-4
WARMUP_STEPS = 1000
MAX_GRAD_NORM = 1.0

# Data augmentation
USE_AUGMENTATION = True
AUGMENTATION_PROB = 0.5

# Evaluation configuration
EVAL_STEPS = 500
SAVE_STEPS = 1000
LOGGING_STEPS = 50
EARLY_STOPPING_PATIENCE = 10

# COCO evaluation metrics
IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.5

# Device configuration
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
MIXED_PRECISION = True

# Logging configuration
USE_TENSORBOARD = True
LOG_DIR = OUTPUT_DIR / "logs"

# Model checkpoint configuration
SAVE_BEST_MODEL = True
SAVE_TOTAL_LIMIT = 3
LOAD_BEST_MODEL_AT_END = True

# Class names (will be updated from dataset)
CLASS_NAMES = [
    "background",  # Index 0
    "plastic_bottle",
    "can", 
    "glass_bottle",
    "paper",
    "cardboard",
    "trash_bag"
]

# Colors for visualization (BGR format for OpenCV)
CLASS_COLORS = [
    (0, 0, 0),      # background - black
    (255, 0, 0),    # plastic_bottle - red
    (0, 255, 0),    # can - green
    (0, 0, 255),    # glass_bottle - blue
    (255, 255, 0),  # paper - cyan
    (255, 0, 255),  # cardboard - magenta
    (0, 255, 255),  # trash_bag - yellow
]

# Gradio app configuration
GRADIO_TITLE = "Trash Detection with RT-DETR v2"
GRADIO_DESCRIPTION = "Upload an image to detect and classify trash objects using our trained RT-DETR v2 model."
GRADIO_SHARE = False
GRADIO_SERVER_PORT = 7860
