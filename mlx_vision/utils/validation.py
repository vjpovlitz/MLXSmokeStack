# Copyright © 2024 MLX Vision Contributors

"""
Input Validation and Error Handling Utilities

Comprehensive validation functions for MLX Vision operations:
- Bounding box validation
- Array shape and type validation  
- Performance monitoring and error recovery
"""

from typing import Optional, Union, Tuple, List
import mlx.core as mx
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLXVisionError(Exception):
    """Base exception for MLX Vision errors."""
    pass


class ValidationError(MLXVisionError):
    """Raised when input validation fails."""
    pass


class ShapeError(ValidationError):
    """Raised when array shapes are incompatible."""
    pass


class ValueRangeError(ValidationError):
    """Raised when values are outside expected ranges."""
    pass


def validate_boxes(boxes: mx.array, name: str = "boxes") -> None:
    """
    Validate bounding box format and values.
    
    Args:
        boxes: Array of shape (N, 4) in [x1, y1, x2, y2] format
        name: Name of the parameter for error messages
        
    Raises:
        ValidationError: If boxes are invalid
    """
    if not isinstance(boxes, mx.array):
        raise ValidationError(f"{name} must be an MLX array, got {type(boxes)}")
    
    if boxes.ndim != 2:
        raise ShapeError(f"{name} must be 2D, got shape {boxes.shape}")
    
    if boxes.shape[1] != 4:
        raise ShapeError(f"{name} must have 4 coordinates per box, got {boxes.shape[1]}")
    
    if boxes.shape[0] == 0:
        logger.warning(f"{name} is empty")
        return
    
    # Check for valid coordinates (x2 > x1, y2 > y1)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    
    invalid_width = mx.any(x2 <= x1)
    invalid_height = mx.any(y2 <= y1)
    
    if invalid_width or invalid_height:
        raise ValueRangeError(f"{name} contain invalid coordinates (x2 <= x1 or y2 <= y1)")
    
    # Check for reasonable coordinate values (not NaN or infinite)
    if mx.any(mx.isnan(boxes)) or mx.any(mx.isinf(boxes)):
        raise ValueRangeError(f"{name} contain NaN or infinite values")


def validate_scores(scores: mx.array, name: str = "scores") -> None:
    """
    Validate confidence scores.
    
    Args:
        scores: Array of shape (N,) with confidence scores
        name: Name of the parameter for error messages
        
    Raises:
        ValidationError: If scores are invalid
    """
    if not isinstance(scores, mx.array):
        raise ValidationError(f"{name} must be an MLX array, got {type(scores)}")
    
    if scores.ndim != 1:
        raise ShapeError(f"{name} must be 1D, got shape {scores.shape}")
    
    if scores.shape[0] == 0:
        logger.warning(f"{name} is empty")
        return
    
    # Check for NaN or infinite values
    if mx.any(mx.isnan(scores)) or mx.any(mx.isinf(scores)):
        raise ValueRangeError(f"{name} contain NaN or infinite values")
    
    # Check if scores are in reasonable range
    min_score = float(mx.min(scores))
    max_score = float(mx.max(scores))
    
    if min_score < 0.0 or max_score > 1.0:
        logger.warning(f"{name} outside [0,1] range: [{min_score:.3f}, {max_score:.3f}]")


def validate_matching_lengths(
    boxes: mx.array, 
    scores: mx.array, 
    labels: Optional[mx.array] = None
) -> None:
    """
    Validate that boxes, scores, and optional labels have matching lengths.
    
    Args:
        boxes: Bounding boxes array
        scores: Confidence scores array
        labels: Optional class labels array
        
    Raises:
        ValidationError: If lengths don't match
    """
    n_boxes = boxes.shape[0]
    n_scores = scores.shape[0]
    
    if n_boxes != n_scores:
        raise ValidationError(
            f"Number of boxes ({n_boxes}) must match number of scores ({n_scores})"
        )
    
    if labels is not None:
        n_labels = labels.shape[0]
        if n_boxes != n_labels:
            raise ValidationError(
                f"Number of boxes ({n_boxes}) must match number of labels ({n_labels})"
            )


def validate_threshold(threshold: float, name: str, min_val: float = 0.0, max_val: float = 1.0) -> None:
    """
    Validate threshold values.
    
    Args:
        threshold: Threshold value to validate
        name: Name of the threshold for error messages
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        
    Raises:
        ValidationError: If threshold is invalid
    """
    if not isinstance(threshold, (int, float)):
        raise ValidationError(f"{name} must be a number, got {type(threshold)}")
    
    if threshold < min_val or threshold > max_val:
        raise ValueRangeError(
            f"{name} must be in range [{min_val}, {max_val}], got {threshold}"
        )


def validate_image_array(image: mx.array, name: str = "image") -> None:
    """
    Validate image array format.
    
    Args:
        image: Image array of shape (H, W, C) or (B, H, W, C)
        name: Name of the parameter for error messages
        
    Raises:
        ValidationError: If image format is invalid
    """
    if not isinstance(image, mx.array):
        raise ValidationError(f"{name} must be an MLX array, got {type(image)}")
    
    if image.ndim not in [3, 4]:
        raise ShapeError(f"{name} must be 3D (H,W,C) or 4D (B,H,W,C), got shape {image.shape}")
    
    if image.ndim == 3 and image.shape[2] not in [1, 3, 4]:
        raise ShapeError(f"{name} channels must be 1, 3, or 4, got {image.shape[2]}")
    
    if image.ndim == 4 and image.shape[3] not in [1, 3, 4]:
        raise ShapeError(f"{name} channels must be 1, 3, or 4, got {image.shape[3]}")
    
    # Check for reasonable pixel values
    min_val = float(mx.min(image))
    max_val = float(mx.max(image))
    
    if min_val < -1.0 or max_val > 256.0:
        logger.warning(f"{name} has unusual pixel values: [{min_val:.1f}, {max_val:.1f}]")


def safe_array_operation(operation, *args, operation_name: str = "array operation", **kwargs):
    """
    Safely execute an array operation with error handling.
    
    Args:
        operation: Function to execute
        *args: Arguments to pass to the operation
        operation_name: Name for error logging
        **kwargs: Keyword arguments to pass to the operation
        
    Returns:
        Result of the operation
        
    Raises:
        MLXVisionError: If operation fails
    """
    try:
        result = operation(*args, **kwargs)
        
        # Validate result is not None
        if result is None:
            raise MLXVisionError(f"{operation_name} returned None")
        
        return result
        
    except Exception as e:
        logger.error(f"{operation_name} failed: {e}")
        raise MLXVisionError(f"{operation_name} failed: {str(e)}") from e


def check_memory_usage() -> dict:
    """
    Check current memory usage and return diagnostics.
    
    Returns:
        Dictionary with memory diagnostics
    """
    import psutil
    import gc
    
    # Force garbage collection
    gc.collect()
    
    # Get process memory info
    process = psutil.Process()
    memory_info = process.memory_info()
    
    return {
        'rss_mb': memory_info.rss / 1024 / 1024,  # Resident Set Size
        'vms_mb': memory_info.vms / 1024 / 1024,  # Virtual Memory Size
        'memory_percent': process.memory_percent(),
    }


# Context manager for performance monitoring
class PerformanceMonitor:
    """Context manager for monitoring operation performance."""
    
    def __init__(self, operation_name: str, log_slow_operations: bool = True):
        self.operation_name = operation_name
        self.log_slow_operations = log_slow_operations
        self.start_time = None
        self.duration = None
    
    def __enter__(self):
        import time
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        import time
        self.duration = time.time() - self.start_time
        
        # Log slow operations (>100ms)
        if self.log_slow_operations and self.duration > 0.1:
            logger.warning(f"Slow operation: {self.operation_name} took {self.duration*1000:.1f}ms")
        
        # Log any exceptions
        if exc_type is not None:
            logger.error(f"{self.operation_name} failed after {self.duration*1000:.1f}ms: {exc_val}")
        
        return False  # Don't suppress exceptions