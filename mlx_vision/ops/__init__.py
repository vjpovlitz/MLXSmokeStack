# Copyright © 2024 MLX Vision Contributors

"""
Vision Operations Module

Core computer vision operations optimized for MLX:
- Bounding box operations (IoU, NMS, transforms)
- ROI operations (ROI pooling, ROI align)
- Anchor generation for detection models
- Spatial operations and utilities
"""

from .bbox_utils import bbox_iou, bbox_transform, bbox_clip, box_area
from .nms import nms, nms_fast, nms_compiled, batched_nms, soft_nms
from .roi_ops import roi_pool, roi_align
from .anchor_gen import generate_anchors, AnchorGenerator

__all__ = [
    # Bounding box operations
    "bbox_iou",
    "bbox_transform", 
    "bbox_clip",
    "box_area",
    
    # Non-maximum suppression
    "nms",
    "nms_fast",
    "nms_compiled", 
    "batched_nms",
    "soft_nms",
    
    # ROI operations
    "roi_pool",
    "roi_align",
    
    # Anchor generation
    "generate_anchors",
    "AnchorGenerator",
]