# Copyright © 2024 MLX Vision Contributors

"""
Non-Maximum Suppression (NMS) Operations

Efficient NMS implementations optimized for MLX, leveraging:
- Unified memory for zero-copy operations
- Metal acceleration for GPU computation
- Function transforms for optimization
"""

from typing import Optional, Union
import mlx.core as mx
from .bbox_utils import bbox_iou
from ..utils import (
    validate_boxes, 
    validate_scores, 
    validate_matching_lengths, 
    validate_threshold,
    PerformanceMonitor
)


def nms(boxes: mx.array, scores: mx.array, iou_threshold: float = 0.5) -> mx.array:
    """
    Non-Maximum Suppression for object detection.
    
    Optimized MLX implementation using vectorized operations for maximum performance.
    
    Args:
        boxes: Array of shape (N, 4) representing boxes in [x1, y1, x2, y2] format
        scores: Array of shape (N,) representing confidence scores
        iou_threshold: IoU threshold for suppression (default: 0.5)
        
    Returns:
        Indices of kept boxes as array of shape (K,) where K <= N
        
    Raises:
        ValidationError: If inputs are invalid
    """
    # Comprehensive input validation
    with PerformanceMonitor("NMS validation"):
        validate_boxes(boxes, "boxes")
        validate_scores(scores, "scores")  
        validate_matching_lengths(boxes, scores)
        validate_threshold(iou_threshold, "iou_threshold", 0.0, 1.0)
        
        # Early return for empty inputs
        if len(boxes) == 0:
            return mx.array([], dtype=mx.int32)
    
    # Main NMS algorithm with performance monitoring  
    with PerformanceMonitor("NMS algorithm"):
        # Sort by scores in descending order
        sorted_indices = mx.argsort(scores)[::-1]
        sorted_boxes = boxes[sorted_indices]
        
        # Use iterative approach for MLX compatibility while minimizing Python overhead
        keep_list = []
        n = len(sorted_boxes)
        
        # Track which boxes have been processed
        suppressed = mx.zeros(n, dtype=mx.bool_)
        
        for i in range(n):
            if suppressed[i]:
                continue
                
            # Keep this box
            keep_list.append(i)
            
            # Compare current box with remaining boxes in batch
            if i < n - 1:
                current_box = sorted_boxes[i:i+1]  # (1, 4)
                remaining_boxes = sorted_boxes[i+1:]  # (N-i-1, 4)
                
                # Compute IoU with all remaining boxes at once
                ious = bbox_iou(current_box, remaining_boxes).flatten()  # (N-i-1,)
                
                # Mark boxes with high IoU as suppressed
                suppress_mask = ious > iou_threshold
                
                # Update suppressed array for remaining indices
                remaining_indices = mx.arange(i+1, n)
                new_suppressed_values = suppressed[remaining_indices] | suppress_mask
                
                # Reconstruct the suppressed array
                suppressed = mx.concatenate([
                    suppressed[:i+1], 
                    new_suppressed_values
                ])
        
        # Convert to original indices
        if len(keep_list) == 0:
            return mx.array([], dtype=mx.int32)
        
        keep_indices = mx.array(keep_list, dtype=mx.int32)
        return sorted_indices[keep_indices]


def batched_nms(
    boxes: mx.array, 
    scores: mx.array, 
    labels: mx.array,
    iou_threshold: float = 0.5
) -> mx.array:
    """
    Batched Non-Maximum Suppression with class-wise processing.
    
    Applies NMS separately for each class to avoid suppression between different classes.
    
    Args:
        boxes: Array of shape (N, 4) representing boxes in [x1, y1, x2, y2] format
        scores: Array of shape (N,) representing confidence scores
        labels: Array of shape (N,) representing class labels
        iou_threshold: IoU threshold for suppression (default: 0.5)
        
    Returns:
        Indices of kept boxes as array of shape (K,) where K <= N
        
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.ops as ops
        >>> boxes = mx.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]])
        >>> scores = mx.array([0.9, 0.8, 0.7])
        >>> labels = mx.array([0, 0, 1])  # Two classes
        >>> keep = ops.batched_nms(boxes, scores, labels, iou_threshold=0.5)
    """
    if len(boxes) == 0:
        return mx.array([], dtype=mx.int32)
    
    # Get unique labels
    unique_labels = mx.unique(labels)
    
    keep_indices = []
    
    for label in unique_labels:
        # Get indices for current class
        class_mask = labels == label
        class_indices = mx.where(class_mask)[0]
        
        if len(class_indices) == 0:
            continue
            
        # Extract boxes and scores for current class
        class_boxes = boxes[class_indices]
        class_scores = scores[class_indices]
        
        # Apply NMS for this class
        class_keep = nms(class_boxes, class_scores, iou_threshold)
        
        # Convert back to original indices
        if len(class_keep) > 0:
            keep_indices.extend(class_indices[class_keep].tolist())
    
    return mx.array(keep_indices, dtype=mx.int32)


@mx.compile  # JIT compile for maximum performance
def nms_compiled(boxes: mx.array, scores: mx.array, iou_threshold: float = 0.5) -> mx.array:
    """
    JIT-compiled version of NMS for maximum performance.
    
    Use this for repeated inference where JIT compilation overhead is amortized.
    """
    return nms(boxes, scores, iou_threshold)


def nms_fast(boxes: mx.array, scores: mx.array, iou_threshold: float = 0.5) -> mx.array:
    """
    Fastest NMS implementation using aggressive vectorization.
    
    This version trades some memory for speed by computing IoU matrix upfront.
    Use when you have sufficient memory and need maximum speed.
    """
    # Input validation
    if len(boxes) == 0:
        return mx.array([], dtype=mx.int32)
        
    if len(boxes) == 1:
        return mx.array([0], dtype=mx.int32)
    
    # Sort by scores 
    sorted_indices = mx.argsort(scores)[::-1]
    sorted_boxes = boxes[sorted_indices]
    
    # Compute full IoU matrix (memory intensive but fast)
    iou_matrix = bbox_iou(sorted_boxes, sorted_boxes)
    
    # Create upper triangular mask (avoid self-comparison and duplicates)
    n = len(sorted_boxes)
    triu_mask = mx.triu(mx.ones((n, n)), k=1).astype(mx.bool_)
    
    # Find overlapping pairs
    iou_mask = iou_matrix > iou_threshold
    overlap_pairs = mx.logical_and(iou_mask, triu_mask)
    
    # Find boxes to suppress (any box that overlaps with a higher-scored box)
    suppress_indices = mx.any(overlap_pairs, axis=0)
    
    # Keep boxes that are not suppressed
    keep_mask = mx.logical_not(suppress_indices)
    
    # Convert boolean mask to indices
    keep_indices = []
    for i, keep in enumerate(keep_mask.tolist()):
        if keep:
            keep_indices.append(i)
    
    if len(keep_indices) == 0:
        return mx.array([], dtype=mx.int32)
    
    keep_indices = mx.array(keep_indices, dtype=mx.int32)
    return sorted_indices[keep_indices]


def soft_nms(
    boxes: mx.array, 
    scores: mx.array, 
    sigma: float = 0.5,
    iou_threshold: float = 0.3,
    score_threshold: float = 0.1
) -> tuple[mx.array, mx.array]:
    """
    Soft Non-Maximum Suppression.
    
    Instead of completely removing overlapping boxes, reduces their scores
    based on IoU overlap, leading to better detection recall.
    
    Args:
        boxes: Array of shape (N, 4) representing boxes in [x1, y1, x2, y2] format
        scores: Array of shape (N,) representing confidence scores
        sigma: Gaussian parameter for score decay (default: 0.5)
        iou_threshold: IoU threshold for applying soft suppression (default: 0.3)
        score_threshold: Minimum score threshold to keep boxes (default: 0.1)
        
    Returns:
        Tuple of (kept_indices, updated_scores)
        
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.ops as ops
        >>> boxes = mx.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]])
        >>> scores = mx.array([0.9, 0.8, 0.7])
        >>> keep, new_scores = ops.soft_nms(boxes, scores)
    """
    if len(boxes) == 0:
        return mx.array([], dtype=mx.int32), mx.array([])
    
    # Sort by scores in descending order
    sorted_indices = mx.argsort(scores)[::-1]
    sorted_scores = mx.array(scores[sorted_indices])  # Create new array
    sorted_boxes = boxes[sorted_indices]
    
    kept_indices = []
    current_scores = sorted_scores
    
    for i in range(len(sorted_boxes)):
        if current_scores[i] < score_threshold:
            continue
            
        kept_indices.append(int(sorted_indices[i]))
        
        # Compute IoU with remaining boxes
        if i < len(sorted_boxes) - 1:
            current_box = sorted_boxes[i:i+1]
            remaining_boxes = sorted_boxes[i+1:]
            
            ious = bbox_iou(current_box, remaining_boxes).flatten()
            
            # Apply soft suppression: decay scores based on IoU
            decay = mx.exp(-ious**2 / sigma)
            
            # Only apply decay to boxes with IoU > threshold
            suppress_mask = ious > iou_threshold
            decay = mx.where(suppress_mask, decay, 1.0)
            
            # Update scores for remaining boxes (create new array)
            remaining_scores = current_scores[i+1:] * decay
            current_scores = mx.concatenate([
                current_scores[:i+1], 
                remaining_scores
            ])
    
    kept_indices = mx.array(kept_indices, dtype=mx.int32) if kept_indices else mx.array([], dtype=mx.int32)
    final_scores = current_scores[kept_indices] if len(kept_indices) > 0 else mx.array([])
    
    return kept_indices, final_scores


# Utility functions for different NMS variants
def class_agnostic_nms(
    boxes: mx.array,
    scores: mx.array, 
    max_output_boxes: int = 100,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.1
) -> mx.array:
    """
    Class-agnostic NMS with output size limit.
    
    Args:
        boxes: Array of shape (N, 4)
        scores: Array of shape (N,)
        max_output_boxes: Maximum number of boxes to return
        iou_threshold: IoU threshold for suppression
        score_threshold: Minimum score threshold
        
    Returns:
        Indices of kept boxes, up to max_output_boxes
    """
    # Filter by score threshold first
    valid_mask = scores >= score_threshold
    if not mx.any(valid_mask):
        return mx.array([], dtype=mx.int32)
    
    valid_indices = mx.where(valid_mask)[0]
    valid_boxes = boxes[valid_indices]
    valid_scores = scores[valid_indices]
    
    # Apply NMS
    keep = nms(valid_boxes, valid_scores, iou_threshold)
    
    # Limit output size
    if len(keep) > max_output_boxes:
        # Keep top scoring boxes
        keep_scores = valid_scores[keep]
        top_indices = mx.argsort(keep_scores)[::-1][:max_output_boxes]
        keep = keep[top_indices]
    
    return valid_indices[keep]