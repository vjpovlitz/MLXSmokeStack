# Copyright © 2024 MLX Vision Contributors

"""
Data Module

Data loading and preprocessing utilities for computer vision:
- Dataset classes for common formats (COCO, YOLO, etc.)
- Roboflow integration for seamless dataset import
- Data augmentation and preprocessing pipelines
- Efficient data loading optimized for MLX
"""

from .datasets import COCODataset, YOLODataset, RoboflowDataset
from .augmentations import Compose, RandomHorizontalFlip, RandomResize, Normalize
from .preprocessing import resize_image, normalize_image, pad_image

__all__ = [
    # Dataset classes
    "COCODataset",
    "YOLODataset", 
    "RoboflowDataset",
    
    # Augmentation transforms
    "Compose",
    "RandomHorizontalFlip",
    "RandomResize",
    "Normalize",
    
    # Preprocessing utilities
    "resize_image",
    "normalize_image", 
    "pad_image",
]