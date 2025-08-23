# Copyright © 2024 MLX Vision Contributors

"""
Region of Interest (ROI) Operations

ROI pooling and alignment operations for object detection models:
- ROI Pooling: Extract fixed-size features from variable-size regions
- ROI Align: Bilinear interpolation-based ROI extraction (more accurate)
- Optimized for MLX with efficient memory usage and Metal acceleration
"""

from typing import Tuple, Union
import mlx.core as mx


def roi_pool(
    features: mx.array,
    rois: mx.array, 
    output_size: Union[int, Tuple[int, int]],
    spatial_scale: float = 1.0
) -> mx.array:
    """
    ROI Pooling operation for object detection.
    
    Extracts fixed-size feature maps from variable-size regions of interest.
    Uses max pooling within each ROI bin.
    
    Args:
        features: Feature map of shape (B, H, W, C) where B is batch size
        rois: ROIs of shape (N, 5) in format [batch_idx, x1, y1, x2, y2]
        output_size: Output spatial size as int or (height, width) tuple  
        spatial_scale: Scale factor between input coordinates and feature map
        
    Returns:
        Pooled features of shape (N, output_H, output_W, C)
        
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.ops as ops
        >>> features = mx.random.normal((2, 32, 32, 256))  # Batch of 2
        >>> rois = mx.array([[0, 0, 0, 16, 16], [1, 8, 8, 24, 24]])  # 2 ROIs
        >>> pooled = ops.roi_pool(features, rois, output_size=7)
    """
    if isinstance(output_size, int):
        pool_h = pool_w = output_size
    else:
        pool_h, pool_w = output_size
    
    batch_size, feat_h, feat_w, channels = features.shape
    num_rois = rois.shape[0]
    
    # Scale ROIs to feature map coordinates
    scaled_rois = rois.copy()
    scaled_rois = scaled_rois.at[:, 1:].multiply(spatial_scale)
    
    pooled_features = mx.zeros((num_rois, pool_h, pool_w, channels))
    
    for roi_idx in range(num_rois):
        batch_idx = int(scaled_rois[roi_idx, 0])
        x1, y1, x2, y2 = scaled_rois[roi_idx, 1:5]
        
        # Clip to feature map bounds
        x1 = mx.clip(x1, 0, feat_w - 1)
        y1 = mx.clip(y1, 0, feat_h - 1)  
        x2 = mx.clip(x2, 0, feat_w - 1)
        y2 = mx.clip(y2, 0, feat_h - 1)
        
        roi_w = mx.maximum(x2 - x1, 1.0)
        roi_h = mx.maximum(y2 - y1, 1.0)
        
        # Compute bin size
        bin_w = roi_w / pool_w
        bin_h = roi_h / pool_h
        
        # Extract features for this ROI
        roi_features = mx.zeros((pool_h, pool_w, channels))
        
        for ph in range(pool_h):
            for pw in range(pool_w):
                # Compute pooling region bounds
                start_h = int(y1 + ph * bin_h)
                end_h = int(y1 + (ph + 1) * bin_h)
                start_w = int(x1 + pw * bin_w)  
                end_w = int(x1 + (pw + 1) * bin_w)
                
                # Ensure valid bounds
                start_h = mx.clip(start_h, 0, feat_h)
                end_h = mx.clip(end_h, 0, feat_h)
                start_w = mx.clip(start_w, 0, feat_w)
                end_w = mx.clip(end_w, 0, feat_w)
                
                # Extract region and apply max pooling
                if end_h > start_h and end_w > start_w:
                    region = features[batch_idx, start_h:end_h, start_w:end_w, :]
                    pooled_val = mx.max(region, axis=(0, 1))
                else:
                    pooled_val = mx.zeros(channels)
                
                roi_features = roi_features.at[ph, pw, :].set(pooled_val)
        
        pooled_features = pooled_features.at[roi_idx].set(roi_features)
    
    return pooled_features


def roi_align(
    features: mx.array,
    rois: mx.array,
    output_size: Union[int, Tuple[int, int]], 
    spatial_scale: float = 1.0,
    sampling_ratio: int = 2
) -> mx.array:
    """
    ROI Align operation for object detection.
    
    More accurate than ROI pooling, uses bilinear interpolation to extract
    features at precise floating-point locations.
    
    Args:
        features: Feature map of shape (B, H, W, C)
        rois: ROIs of shape (N, 5) in format [batch_idx, x1, y1, x2, y2]
        output_size: Output spatial size as int or (height, width) tuple
        spatial_scale: Scale factor between input coordinates and feature map
        sampling_ratio: Number of sampling points per bin (if -1, use adaptive)
        
    Returns:
        Aligned features of shape (N, output_H, output_W, C)
        
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.ops as ops
        >>> features = mx.random.normal((2, 32, 32, 256))
        >>> rois = mx.array([[0, 0, 0, 16, 16], [1, 8, 8, 24, 24]])
        >>> aligned = ops.roi_align(features, rois, output_size=7, sampling_ratio=2)
    """
    if isinstance(output_size, int):
        pool_h = pool_w = output_size
    else:
        pool_h, pool_w = output_size
        
    batch_size, feat_h, feat_w, channels = features.shape
    num_rois = rois.shape[0]
    
    # Scale ROIs to feature map coordinates  
    scaled_rois = rois.copy()
    scaled_rois = scaled_rois.at[:, 1:].multiply(spatial_scale)
    
    aligned_features = mx.zeros((num_rois, pool_h, pool_w, channels))
    
    for roi_idx in range(num_rois):
        batch_idx = int(scaled_rois[roi_idx, 0])
        x1, y1, x2, y2 = scaled_rois[roi_idx, 1:5]
        
        roi_w = mx.maximum(x2 - x1, 1.0)
        roi_h = mx.maximum(y2 - y1, 1.0)
        
        # Compute bin size
        bin_w = roi_w / pool_w
        bin_h = roi_h / pool_h
        
        # Adaptive sampling ratio
        if sampling_ratio <= 0:
            roi_bin_grid_h = int(mx.ceil(roi_h / pool_h))
            roi_bin_grid_w = int(mx.ceil(roi_w / pool_w))
        else:
            roi_bin_grid_h = roi_bin_grid_w = sampling_ratio
            
        # Extract features for this ROI
        roi_features = mx.zeros((pool_h, pool_w, channels))
        
        for ph in range(pool_h):
            for pw in range(pool_w):
                # Compute bin bounds (continuous coordinates)
                start_h = y1 + ph * bin_h
                start_w = x1 + pw * bin_w
                
                # Sample points within this bin
                samples = mx.zeros(channels)
                count = 0
                
                for iy in range(roi_bin_grid_h):
                    for ix in range(roi_bin_grid_w):
                        # Compute sampling point
                        y = start_h + (iy + 0.5) * bin_h / roi_bin_grid_h
                        x = start_w + (ix + 0.5) * bin_w / roi_bin_grid_w
                        
                        # Skip if outside feature map
                        if y < 0 or y >= feat_h or x < 0 or x >= feat_w:
                            continue
                            
                        # Bilinear interpolation
                        interpolated = _bilinear_interpolate(
                            features[batch_idx], x, y, feat_h, feat_w
                        )
                        samples = samples + interpolated
                        count += 1
                
                # Average the samples
                if count > 0:
                    roi_features = roi_features.at[ph, pw, :].set(samples / count)
        
        aligned_features = aligned_features.at[roi_idx].set(roi_features)
    
    return aligned_features


def _bilinear_interpolate(
    feature_map: mx.array,
    x: float, 
    y: float,
    height: int,
    width: int
) -> mx.array:
    """
    Bilinear interpolation for ROI Align.
    
    Args:
        feature_map: Feature map of shape (H, W, C)
        x, y: Continuous coordinates to sample
        height, width: Feature map dimensions
        
    Returns:
        Interpolated feature vector of shape (C,)
    """
    # Get integer coordinates
    x1 = int(mx.floor(x))
    x2 = min(x1 + 1, width - 1)
    y1 = int(mx.floor(y))
    y2 = min(y1 + 1, height - 1)
    
    # Get fractional parts
    fx = x - x1
    fy = y - y1
    
    # Ensure coordinates are within bounds
    x1 = max(0, x1)
    x2 = min(width - 1, x2)
    y1 = max(0, y1) 
    y2 = min(height - 1, y2)
    
    # Get corner values
    v11 = feature_map[y1, x1, :]  # Top-left
    v12 = feature_map[y2, x1, :]  # Bottom-left
    v21 = feature_map[y1, x2, :]  # Top-right
    v22 = feature_map[y2, x2, :]  # Bottom-right
    
    # Bilinear interpolation
    top = v11 * (1 - fx) + v21 * fx
    bottom = v12 * (1 - fx) + v22 * fx
    result = top * (1 - fy) + bottom * fy
    
    return result


@mx.compile  # JIT compile for performance
def _roi_align_compiled(
    features: mx.array,
    rois: mx.array, 
    output_size: Union[int, Tuple[int, int]],
    spatial_scale: float = 1.0,
    sampling_ratio: int = 2
) -> mx.array:
    """JIT-compiled version of ROI align for maximum performance."""
    return roi_align(features, rois, output_size, spatial_scale, sampling_ratio)


# Utility functions for ROI operations
def generate_roi_grid(rois: mx.array, grid_size: Tuple[int, int]) -> mx.array:
    """
    Generate grid points within ROIs for feature sampling.
    
    Args:
        rois: ROIs of shape (N, 5) 
        grid_size: Grid dimensions as (height, width)
        
    Returns:
        Grid points of shape (N, grid_H, grid_W, 2) with (x, y) coordinates
    """
    grid_h, grid_w = grid_size
    num_rois = rois.shape[0]
    
    grid_points = mx.zeros((num_rois, grid_h, grid_w, 2))
    
    for roi_idx in range(num_rois):
        x1, y1, x2, y2 = rois[roi_idx, 1:5]
        
        # Create grid coordinates
        x_coords = mx.linspace(x1, x2, grid_w)
        y_coords = mx.linspace(y1, y2, grid_h)
        
        # Create meshgrid
        xx, yy = mx.meshgrid(x_coords, y_coords, indexing='xy')
        
        grid_points = grid_points.at[roi_idx, :, :, 0].set(xx)
        grid_points = grid_points.at[roi_idx, :, :, 1].set(yy)
    
    return grid_points