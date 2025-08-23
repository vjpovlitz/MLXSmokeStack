# Copyright © 2024 MLX Vision Contributors

"""
Data Module

Data loading and preprocessing utilities for computer vision:
- Dataset classes for common formats (COCO, YOLO, etc.)
- Roboflow integration for seamless dataset import
- Data augmentation and preprocessing pipelines
- Efficient data loading optimized for MLX
"""

from .roboflow import RoboflowDataset, RoboflowAutoAnnotator

__all__ = [
    # Dataset classes
    "RoboflowDataset",
    "RoboflowAutoAnnotator",
]