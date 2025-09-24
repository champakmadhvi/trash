"""
Training script for RT-DETR v2 model on trash detection dataset.
This script handles the complete training pipeline including data loading,
model setup, training loop, evaluation, and checkpointing.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    RTDetrV2Config, 
    RTDetrV2ForObjectDetection,
    AutoImageProcessor,
    get_linear_schedule_with_warmup
)
from accelerate import Accelerator
from tqdm import tqdm
import numpy as np
from pathlib import Path
import logging
import json
import time

from config import *
from utils import (
    load_and_prepare_dataset,
    collate_fn,
    compute_coco_metrics,
    save_checkpoint,
    setup_logging,
    get_device,
    TrashDetectionDataset
)

# Set up logging
setup_logging()
logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer class for RT-DETR v2 object detection model.
    """
    
    def __init__(self):
        self.device = get_device()
        self.accelerator = Accelerator(
            gradient_accumulation_steps=1,
            mixed_precision='fp16' if MIXED_PRECISION else 'no'
        )
        
        # Initialize components
        self.model = None
        self.processor = None
        self.train_dataset = None
        self.test_dataset = None
        self.train_loader = None
        self.test_loader = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
        
        # Training state
        self.current_epoch = 0
        self.best_map = 0.0
        self.training_history = {
            'train_loss': [],
            'test_loss': [],
            'mAP': [],
            'learning_rate': []
        }
        
        # Setup tensorboard
        if USE_TENSORBOARD:
            self.writer = SummaryWriter(LOG_DIR)
        
    def setup_model(self):
        """Initialize the RT-DETR v2 model and processor."""
        logger.info("Setting up RT-DETR v2 model...")
        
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
        
        logger.info(f"Model initialized with {NUM_CLASSES} classes")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def setup_data(self):
        """Load and prepare the dataset."""
        logger.info("Loading and preparing dataset...")
        
        # Load datasets
        self.train_dataset, self.test_dataset = load_and_prepare_dataset()
        
        # Create data loaders
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=4,
            pin_memory=True
        )
        
        logger.info(f"Train loader: {len(self.train_loader)} batches")
        logger.info(f"Test loader: {len(self.test_loader)} batches")
        
    def setup_optimizer_and_scheduler(self):
        """Setup optimizer and learning rate scheduler."""
        logger.info("Setting up optimizer and scheduler...")
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )
        
        # Calculate total training steps
        total_steps = len(self.train_loader) * NUM_EPOCHS
        
        # Scheduler with warmup
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=WARMUP_STEPS,
            num_training_steps=total_steps
        )
        
        logger.info(f"Total training steps: {total_steps}")
        logger.info(f"Warmup steps: {WARMUP_STEPS}")
        
    def setup_accelerator(self):
        """Setup accelerator for distributed training."""
        logger.info("Setting up accelerator...")
        
        # Prepare model, optimizer, and data loaders for accelerator
        self.model, self.optimizer, self.train_loader, self.test_loader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.test_loader
        )
        
    def train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        # Progress bar
        progress_bar = tqdm(
            self.train_loader, 
            desc=f"Epoch {epoch+1}/{NUM_EPOCHS}",
            leave=False
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            with self.accelerator.accumulate(self.model):
                # Forward pass
                pixel_values = batch["pixel_values"]
                labels = batch["labels"]
                
                # Prepare labels for the model
                # RT-DETR expects labels in a specific format
                model_labels = []
                for label in labels:
                    model_labels.append({
                        'labels': label['labels'],
                        'boxes': label['boxes']
                    })
                
                outputs = self.model(pixel_values=pixel_values, labels=model_labels)
                loss = outputs.loss
                
                # Backward pass
                self.accelerator.backward(loss)
                
                # Gradient clipping
                if MAX_GRAD_NORM > 0:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
                
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                
                # Update metrics
                total_loss += loss.item()
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
                })
                
                # Log to tensorboard
                if USE_TENSORBOARD and batch_idx % LOGGING_STEPS == 0:
                    global_step = epoch * num_batches + batch_idx
                    self.writer.add_scalar('Train/Loss', loss.item(), global_step)
                    self.writer.add_scalar('Train/LearningRate', self.scheduler.get_last_lr()[0], global_step)
        
        avg_loss = total_loss / num_batches
        logger.info(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        return avg_loss
    
    def evaluate(self, epoch: int) -> dict:
        """
        Evaluate the model on test set.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        logger.info("Evaluating model...")
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating", leave=False):
                pixel_values = batch["pixel_values"]
                labels = batch["labels"]
                
                # Prepare labels for the model
                model_labels = []
                for label in labels:
                    model_labels.append({
                        'labels': label['labels'],
                        'boxes': label['boxes']
                    })
                
                # Forward pass
                outputs = self.model(pixel_values=pixel_values, labels=model_labels)
                
                # Compute loss
                loss = outputs.loss
                total_loss += loss.item()
                
                # Process predictions
                predictions = self.processor.post_process_object_detection(
                    outputs, 
                    threshold=CONFIDENCE_THRESHOLD
                )
                
                # Store predictions and targets for metrics computation
                for pred, target in zip(predictions, labels):
                    all_predictions.append({
                        'boxes': pred['boxes'],
                        'scores': pred['scores'],
                        'labels': pred['labels']
                    })
                    all_targets.append({
                        'boxes': target['boxes'],
                        'labels': target['labels']
                    })
        
        # Compute metrics
        metrics = compute_coco_metrics(all_predictions, all_targets)
        avg_loss = total_loss / len(self.test_loader)
        
        # Log metrics
        logger.info(f"Evaluation Results:")
        logger.info(f"  Test Loss: {avg_loss:.4f}")
        logger.info(f"  mAP: {metrics.get('mAP', 0):.4f}")
        logger.info(f"  mAP@0.5: {metrics.get('mAP_50', 0):.4f}")
        
        # Log to tensorboard
        if USE_TENSORBOARD:
            self.writer.add_scalar('Eval/Loss', avg_loss, epoch)
            self.writer.add_scalar('Eval/mAP', metrics.get('mAP', 0), epoch)
            self.writer.add_scalar('Eval/mAP@0.5', metrics.get('mAP_50', 0), epoch)
        
        return {
            'loss': avg_loss,
            **metrics
        }
    
    def save_model(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint."""
        if self.accelerator.is_main_process:
            # Save regular checkpoint
            checkpoint_path = CHECKPOINT_DIR / f"checkpoint_epoch_{epoch+1}.pt"
            save_checkpoint(
                self.model.module if hasattr(self.model, 'module') else self.model,
                self.optimizer,
                epoch,
                metrics['loss'],
                metrics,
                checkpoint_path
            )
            
            # Save best model
            if is_best:
                best_path = CHECKPOINT_DIR / "best_model.pt"
                save_checkpoint(
                    self.model.module if hasattr(self.model, 'module') else self.model,
                    self.optimizer,
                    epoch,
                    metrics['loss'],
                    metrics,
                    best_path
                )
                
                # Save model for inference
                model_path = MODEL_DIR / "best_model"
                model_path.mkdir(exist_ok=True)
                
                self.model.module.save_pretrained(model_path)
                self.processor.save_pretrained(model_path)
                
                logger.info(f"Best model saved with mAP: {metrics.get('mAP', 0):.4f}")
    
    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        start_time = time.time()
        
        # Setup all components
        self.setup_model()
        self.setup_data()
        self.setup_optimizer_and_scheduler()
        self.setup_accelerator()
        
        # Training loop
        for epoch in range(NUM_EPOCHS):
            self.current_epoch = epoch
            
            # Train for one epoch
            train_loss = self.train_epoch(epoch)
            
            # Evaluate
            if epoch % EVAL_STEPS == 0 or epoch == NUM_EPOCHS - 1:
                metrics = self.evaluate(epoch)
                
                # Check if this is the best model
                current_map = metrics.get('mAP', 0)
                is_best = current_map > self.best_map
                
                if is_best:
                    self.best_map = current_map
                
                # Save model
                self.save_model(epoch, metrics, is_best)
                
                # Update training history
                self.training_history['train_loss'].append(train_loss)
                self.training_history['test_loss'].append(metrics['loss'])
                self.training_history['mAP'].append(current_map)
                self.training_history['learning_rate'].append(self.scheduler.get_last_lr()[0])
                
                logger.info(f"Epoch {epoch+1} completed - Best mAP: {self.best_map:.4f}")
            
            # Early stopping check
            if epoch > EARLY_STOPPING_PATIENCE:
                recent_maps = self.training_history['mAP'][-EARLY_STOPPING_PATIENCE:]
                if all(map_val <= self.best_map for map_val in recent_maps):
                    logger.info("Early stopping triggered")
                    break
        
        # Save final training history
        history_path = OUTPUT_DIR / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        # Close tensorboard writer
        if USE_TENSORBOARD:
            self.writer.close()
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time/3600:.2f} hours")
        logger.info(f"Best mAP achieved: {self.best_map:.4f}")


def main():
    """Main function to run training."""
    logger.info("=" * 50)
    logger.info("RT-DETR v2 Trash Detection Training")
    logger.info("=" * 50)
    
    # Create trainer and start training
    trainer = Trainer()
    trainer.train()
    
    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
