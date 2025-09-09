# Copyright © 2024 MLX Vision Contributors

"""
Bounding Box Utilities

Core bounding box operations optimized for MLX:
- IoU (Intersection over Union) computation
- Box transformations and coordinate conversions
- Box clipping and area calculation
"""

from typing import Union
import mlx.core as mx
from ..utils import validate_boxes, PerformanceMonitor


def box_area(boxes: mx.array) -> mx.array:
    """
    Compute the area of bounding boxes.
    
    Args:
        boxes: Array of shape (..., 4) representing boxes in [x1, y1, x2, y2] format
        
    Returns:
        Areas of shape (...,)
    """
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def bbox_iou(boxes1: mx.array, boxes2: mx.array) -> mx.array:
    """
    Compute Intersection over Union (IoU) between two sets of boxes.
    
    Optimized for MLX with vectorized operations leveraging unified memory.
    
    Args:
        boxes1: Array of shape (N, 4) representing first set of boxes
        boxes2: Array of shape (M, 4) representing second set of boxes
        Both in format [x1, y1, x2, y2]
        
    Returns:
        IoU matrix of shape (N, M)
        
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.ops as ops
        >>> boxes1 = mx.array([[0, 0, 10, 10], [5, 5, 15, 15]])
        >>> boxes2 = mx.array([[0, 0, 5, 5], [10, 10, 20, 20]])
        >>> iou = ops.bbox_iou(boxes1, boxes2)
        
    Raises:
        ValidationError: If input boxes are invalid
    """
    # Input validation
    validate_boxes(boxes1, "boxes1")
    validate_boxes(boxes2, "boxes2")
    
    with PerformanceMonitor("IoU computation"):
        area1 = box_area(boxes1)  # (N,)
        area2 = box_area(boxes2)  # (M,)
        
        # Compute intersection
        # Expand dimensions for broadcasting: boxes1 (N, 1, 4), boxes2 (1, M, 4)
        boxes1_expanded = boxes1[:, None, :]  # (N, 1, 4)
        boxes2_expanded = boxes2[None, :, :]  # (1, M, 4)
        
        # Get intersection coordinates
        x1 = mx.maximum(boxes1_expanded[..., 0], boxes2_expanded[..., 0])  # (N, M)
        y1 = mx.maximum(boxes1_expanded[..., 1], boxes2_expanded[..., 1])  # (N, M)
        x2 = mx.minimum(boxes1_expanded[..., 2], boxes2_expanded[..., 2])  # (N, M)
        y2 = mx.minimum(boxes1_expanded[..., 3], boxes2_expanded[..., 3])  # (N, M)
        
        # Compute intersection area
        intersection = mx.maximum(x2 - x1, 0) * mx.maximum(y2 - y1, 0)  # (N, M)
        
        # Compute union area
        union = area1[:, None] + area2[None, :] - intersection  # (N, M)
        
        # Compute IoU, handle division by zero
        iou = intersection / mx.maximum(union, 1e-10)
        
        return iou


def bbox_transform(boxes: mx.array, deltas: mx.array) -> mx.array:
    """
    Apply deltas to boxes for regression-based detection.
    
    Args:
        boxes: Array of shape (N, 4) representing boxes in [x1, y1, x2, y2] format
        deltas: Array of shape (N, 4) representing [dx, dy, dw, dh] transformations
        
    Returns:
        Transformed boxes of shape (N, 4)
    """
    # Convert to center coordinates and dimensions
    x1, y1, x2, y2 = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    w = x2 - x1
    h = y2 - y1
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    
    # Extract deltas
    dx, dy, dw, dh = deltas[..., 0], deltas[..., 1], deltas[..., 2], deltas[..., 3]
    
    # Apply transformations
    pred_cx = cx + dx * w
    pred_cy = cy + dy * h
    pred_w = w * mx.exp(dw)
    pred_h = h * mx.exp(dh)
    
    # Convert back to x1, y1, x2, y2
    pred_x1 = pred_cx - 0.5 * pred_w
    pred_y1 = pred_cy - 0.5 * pred_h
    pred_x2 = pred_cx + 0.5 * pred_w
    pred_y2 = pred_cy + 0.5 * pred_h
    
    return mx.stack([pred_x1, pred_y1, pred_x2, pred_y2], axis=-1)


def bbox_clip(boxes: mx.array, img_shape: Union[tuple, mx.array]) -> mx.array:
    """
    Clip boxes to image boundaries.
    
    Args:
        boxes: Array of shape (..., 4) representing boxes in [x1, y1, x2, y2] format
        img_shape: Image shape as (height, width) tuple or array
        
    Returns:
        Clipped boxes of same shape as input
    """
    if isinstance(img_shape, tuple):
        h, w = img_shape
    else:
        h, w = img_shape[0], img_shape[1]
        
    # Clip coordinates
    x1 = mx.clip(boxes[..., 0], 0, w)
    y1 = mx.clip(boxes[..., 1], 0, h) 
    x2 = mx.clip(boxes[..., 2], 0, w)
    y2 = mx.clip(boxes[..., 3], 0, h)
    
    return mx.stack([x1, y1, x2, y2], axis=-1)


# Optimized implementations using MLX function transforms
@mx.compile  # JIT compile for performance
def _bbox_iou_compiled(boxes1: mx.array, boxes2: mx.array) -> mx.array:
    """JIT-compiled version of bbox_iou for maximum performance."""
    return bbox_iou(boxes1, boxes2)


# Vectorized batch processing
def batched_bbox_iou(boxes1: mx.array, boxes2: mx.array) -> mx.array:
    """
    Compute IoU for batches of boxes using vmap.
    
    Args:
        boxes1: Array of shape (B, N, 4) 
        boxes2: Array of shape (B, M, 4)
        
    Returns:
        IoU matrices of shape (B, N, M)
    """
    # Use vmap for vectorized batch processing
    return mx.vmap(bbox_iou)(boxes1, boxes2)