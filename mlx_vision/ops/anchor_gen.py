# Copyright © 2024 MLX Vision Contributors

"""
Anchor Generation for Object Detection

Generate anchor boxes for object detection models:
- Multi-scale anchor generation
- Aspect ratio variations
- Feature pyramid network (FPN) support
- Optimized for MLX with efficient memory usage
"""

from typing import List, Optional, Tuple, Union
import mlx.core as mx
from mlx.nn.layers.base import Module


def generate_anchors(
    base_size: int = 16,
    ratios: List[float] = [0.5, 1.0, 2.0],
    scales: List[float] = [8, 16, 32],
    anchor_stride: int = 16
) -> mx.array:
    """
    Generate base anchor boxes for a single feature map location.
    
    Args:
        base_size: Base anchor size in pixels
        ratios: List of aspect ratios (width/height)
        scales: List of scale multipliers
        anchor_stride: Stride between anchor centers
        
    Returns:
        Base anchors of shape (num_anchors, 4) in [x1, y1, x2, y2] format
        
    Example:
        >>> import mlx_vision.ops as ops
        >>> anchors = ops.generate_anchors(base_size=16, ratios=[0.5, 1.0, 2.0])
        >>> print(anchors.shape)  # (9, 4) for 3 ratios × 3 scales
    """
    num_ratios = len(ratios)
    num_scales = len(scales)
    num_anchors = num_ratios * num_scales
    
    anchors = mx.zeros((num_anchors, 4))
    
    anchor_idx = 0
    for scale in scales:
        for ratio in ratios:
            # Compute width and height
            area = (base_size * scale) ** 2
            w = mx.sqrt(area / ratio)
            h = w * ratio
            
            # Center the anchor at origin
            x1 = -w / 2
            y1 = -h / 2
            x2 = w / 2
            y2 = h / 2
            
            anchors = anchors.at[anchor_idx, :].set(mx.array([x1, y1, x2, y2]))
            anchor_idx += 1
    
    return anchors


def generate_anchor_grid(
    feature_size: Tuple[int, int],
    base_anchors: mx.array,
    anchor_stride: int
) -> mx.array:
    """
    Generate dense grid of anchors for a feature map.
    
    Args:
        feature_size: Feature map size as (height, width)
        base_anchors: Base anchors of shape (num_base_anchors, 4)
        anchor_stride: Stride between anchor centers in input image
        
    Returns:
        Grid anchors of shape (H * W * num_base_anchors, 4)
    """
    feat_h, feat_w = feature_size
    num_base_anchors = base_anchors.shape[0]
    
    # Generate grid centers
    shift_x = mx.arange(feat_w) * anchor_stride
    shift_y = mx.arange(feat_h) * anchor_stride
    shift_xx, shift_yy = mx.meshgrid(shift_x, shift_y, indexing='xy')
    
    # Flatten and stack shifts
    shifts = mx.stack([
        shift_xx.flatten(),
        shift_yy.flatten(), 
        shift_xx.flatten(),
        shift_yy.flatten()
    ], axis=1)  # Shape: (H*W, 4)
    
    # Broadcast anchors to all grid positions
    # shifts: (H*W, 1, 4), base_anchors: (1, num_base_anchors, 4)
    all_anchors = shifts[:, None, :] + base_anchors[None, :, :]
    all_anchors = all_anchors.reshape((-1, 4))  # (H*W*num_base_anchors, 4)
    
    return all_anchors


class AnchorGenerator(Module):
    """
    Anchor generator for object detection models.
    
    Generates multi-scale, multi-aspect-ratio anchors for feature pyramids.
    Supports different configurations for each feature level.
    
    Example:
        >>> import mlx.nn as nn
        >>> import mlx_vision.ops as ops
        >>> 
        >>> anchor_gen = ops.AnchorGenerator(
        ...     sizes=[[32], [64], [128], [256], [512]],
        ...     ratios=[[0.5, 1.0, 2.0]] * 5,
        ...     strides=[4, 8, 16, 32, 64]
        ... )
        >>> 
        >>> feature_maps = [mx.random.normal((1, 64, 64, 256)),  # P3
        ...                 mx.random.normal((1, 32, 32, 256)),  # P4
        ...                 mx.random.normal((1, 16, 16, 256)),  # P5
        ...                 mx.random.normal((1, 8, 8, 256)),    # P6
        ...                 mx.random.normal((1, 4, 4, 256))]   # P7
        >>> 
        >>> anchors = anchor_gen(feature_maps)
    """
    
    def __init__(
        self,
        sizes: List[List[int]] = [[32, 64, 128, 256, 512]],
        ratios: List[List[float]] = [[0.5, 1.0, 2.0]],
        strides: List[int] = [4, 8, 16, 32, 64],
        offset: float = 0.5
    ):
        """
        Initialize anchor generator.
        
        Args:
            sizes: Anchor sizes for each feature level
            ratios: Aspect ratios for each feature level  
            strides: Feature strides for each level
            offset: Offset for anchor centers (0.5 for center of pixels)
        """
        super().__init__()
        
        self.sizes = sizes
        self.ratios = ratios
        self.strides = strides
        self.offset = offset
        
        # Generate base anchors for each level
        self.base_anchors = []
        for level_sizes, level_ratios in zip(sizes, ratios):
            level_anchors = []
            for size in level_sizes:
                for ratio in level_ratios:
                    # Compute width and height
                    area = size ** 2
                    w = mx.sqrt(area / ratio)
                    h = w * ratio
                    
                    # Center at origin
                    x1 = -w / 2
                    y1 = -h / 2  
                    x2 = w / 2
                    y2 = h / 2
                    
                    level_anchors.append([x1, y1, x2, y2])
            
            self.base_anchors.append(mx.array(level_anchors))
    
    def __call__(self, feature_maps: List[mx.array]) -> List[mx.array]:
        """
        Generate anchors for feature pyramid.
        
        Args:
            feature_maps: List of feature maps, each of shape (B, H, W, C)
            
        Returns:
            List of anchor arrays, one per feature level
        """
        anchors_per_level = []
        
        for level, feature_map in enumerate(feature_maps):
            _, feat_h, feat_w, _ = feature_map.shape
            stride = self.strides[level]
            base_anchors = self.base_anchors[level]
            
            # Generate anchor grid for this level
            level_anchors = self._generate_level_anchors(
                (feat_h, feat_w), base_anchors, stride
            )
            anchors_per_level.append(level_anchors)
        
        return anchors_per_level
    
    def _generate_level_anchors(
        self,
        feature_size: Tuple[int, int],
        base_anchors: mx.array, 
        stride: int
    ) -> mx.array:
        """Generate anchors for a single feature level."""
        feat_h, feat_w = feature_size
        
        # Generate grid coordinates
        shift_x = (mx.arange(feat_w) + self.offset) * stride
        shift_y = (mx.arange(feat_h) + self.offset) * stride
        shift_xx, shift_yy = mx.meshgrid(shift_x, shift_y, indexing='xy')
        
        # Create shifts for all coordinates
        shifts = mx.stack([
            shift_xx.flatten(),
            shift_yy.flatten(),
            shift_xx.flatten(), 
            shift_yy.flatten()
        ], axis=1)  # Shape: (H*W, 4)
        
        # Broadcast base anchors to all positions
        all_anchors = shifts[:, None, :] + base_anchors[None, :, :]
        all_anchors = all_anchors.reshape((-1, 4))
        
        return all_anchors
    
    def num_anchors_per_level(self) -> List[int]:
        """Get number of anchors per feature level."""
        return [len(base_anchors) for base_anchors in self.base_anchors]


# Utility functions for anchor-based detectors
def assign_anchors_to_gt(
    anchors: mx.array,
    gt_boxes: mx.array,
    pos_iou_threshold: float = 0.7,
    neg_iou_threshold: float = 0.3
) -> Tuple[mx.array, mx.array]:
    """
    Assign ground truth boxes to anchors for training.
    
    Args:
        anchors: Anchor boxes of shape (N, 4)
        gt_boxes: Ground truth boxes of shape (M, 4)  
        pos_iou_threshold: IoU threshold for positive matches
        neg_iou_threshold: IoU threshold for negative matches
        
    Returns:
        Tuple of (assigned_gt_indices, labels) where:
        - assigned_gt_indices: shape (N,) with GT indices (-1 for no match)
        - labels: shape (N,) with 1=positive, 0=negative, -1=ignore
    """
    from .bbox_utils import bbox_iou
    
    if len(gt_boxes) == 0:
        return (
            mx.full((len(anchors),), -1, dtype=mx.int32),
            mx.zeros((len(anchors),), dtype=mx.int32)
        )
    
    # Compute IoU between all anchors and GT boxes
    ious = bbox_iou(anchors, gt_boxes)  # Shape: (N, M)
    
    # Find best GT box for each anchor
    max_ious = mx.max(ious, axis=1)  # Shape: (N,)
    argmax_ious = mx.argmax(ious, axis=1)  # Shape: (N,)
    
    # Initialize labels: -1 (ignore), 0 (negative), 1 (positive)
    labels = mx.full((len(anchors),), -1, dtype=mx.int32)
    
    # Assign negatives (below neg_threshold)
    neg_mask = max_ious < neg_iou_threshold
    labels = mx.where(neg_mask, 0, labels)
    
    # Assign positives (above pos_threshold)
    pos_mask = max_ious >= pos_iou_threshold
    labels = mx.where(pos_mask, 1, labels)
    
    # Also assign highest IoU anchor for each GT box as positive
    max_ious_per_gt = mx.max(ious, axis=0)  # Shape: (M,)
    for gt_idx in range(len(gt_boxes)):
        highest_iou_anchors = mx.where(ious[:, gt_idx] == max_ious_per_gt[gt_idx])[0]
        for anchor_idx in highest_iou_anchors:
            labels = labels.at[anchor_idx].set(1)
            argmax_ious = argmax_ious.at[anchor_idx].set(gt_idx)
    
    # Set assigned GT indices (-1 for negatives and ignores)
    assigned_gt_indices = mx.where(labels == 1, argmax_ious, -1)
    
    return assigned_gt_indices, labels


def filter_anchors_by_visibility(
    anchors: mx.array,
    image_shape: Tuple[int, int],
    min_size: int = 1
) -> mx.array:
    """
    Filter out anchors that are too small or outside image bounds.
    
    Args:
        anchors: Anchor boxes of shape (N, 4)
        image_shape: Image dimensions as (height, width)
        min_size: Minimum anchor size in pixels
        
    Returns:
        Boolean mask of shape (N,) indicating valid anchors
    """
    img_h, img_w = image_shape
    
    # Check if anchors are within image bounds
    x1, y1, x2, y2 = anchors[:, 0], anchors[:, 1], anchors[:, 2], anchors[:, 3]
    
    valid_x = (x1 >= 0) & (x2 < img_w)
    valid_y = (y1 >= 0) & (y2 < img_h)
    within_bounds = valid_x & valid_y
    
    # Check minimum size
    widths = x2 - x1
    heights = y2 - y1
    min_size_mask = (widths >= min_size) & (heights >= min_size)
    
    return within_bounds & min_size_mask