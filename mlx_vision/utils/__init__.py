# Copyright © 2024 MLX Vision Contributors

"""
Utilities Module

General utilities for computer vision tasks:
- Visualization tools for bounding boxes and masks
- Metric computation (mAP, IoU, etc.)
- Model conversion utilities
- Performance benchmarking tools
"""

from .visualization import draw_boxes, draw_masks, visualize_predictions
from .metrics import compute_map, compute_iou_matrix, evaluate_detection
from .conversion import convert_from_pytorch, convert_to_coreml
from .benchmark import benchmark_model, profile_inference

__all__ = [
    # Visualization
    "draw_boxes",
    "draw_masks",
    "visualize_predictions",
    
    # Metrics
    "compute_map",
    "compute_iou_matrix", 
    "evaluate_detection",
    
    # Conversion
    "convert_from_pytorch",
    "convert_to_coreml",
    
    # Benchmarking
    "benchmark_model",
    "profile_inference",
]