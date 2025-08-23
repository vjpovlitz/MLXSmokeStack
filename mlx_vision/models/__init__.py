# Copyright © 2024 MLX Vision Contributors

"""
Models Module

Computer vision models optimized for MLX:
- Object detection models (YOLO variants)
- Segmentation models (Mask R-CNN, U-Net)
- Backbone networks (ResNet, EfficientNet)
- Feature pyramid networks (FPN)
"""

from .detection import YOLOv8, YOLOHead, DetectionModel
from .backbones import ResNetBackbone, EfficientNetBackbone
from .necks import FeaturePyramidNetwork, PathAggregationNetwork

__all__ = [
    # Detection models
    "YOLOv8",
    "YOLOHead", 
    "DetectionModel",
    
    # Backbone networks
    "ResNetBackbone",
    "EfficientNetBackbone",
    
    # Feature pyramid networks
    "FeaturePyramidNetwork",
    "PathAggregationNetwork",
]