# Copyright © 2024 MLX Vision Contributors

"""
Utilities Module

General utilities for computer vision tasks:
- Input validation and error handling
- Performance monitoring
- Visualization tools for bounding boxes and masks
- Metric computation (mAP, IoU, etc.)
- Model conversion utilities
- Performance benchmarking tools
"""

from .validation import (
    # Exceptions
    MLXVisionError,
    ValidationError, 
    ShapeError,
    ValueRangeError,
    
    # Validation functions
    validate_boxes,
    validate_scores,
    validate_matching_lengths,
    validate_threshold,
    validate_image_array,
    
    # Utility functions
    safe_array_operation,
    check_memory_usage,
    PerformanceMonitor
)

__all__ = [
    # Exceptions
    'MLXVisionError',
    'ValidationError', 
    'ShapeError',
    'ValueRangeError',
    
    # Validation functions
    'validate_boxes',
    'validate_scores',
    'validate_matching_lengths', 
    'validate_threshold',
    'validate_image_array',
    
    # Utility functions
    'safe_array_operation',
    'check_memory_usage',
    'PerformanceMonitor'
]