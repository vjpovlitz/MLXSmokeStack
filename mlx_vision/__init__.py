# Copyright © 2024 MLX Vision Contributors

"""
MLX Vision: Computer Vision Extensions for MLX

This package provides computer vision primitives and models optimized for MLX,
leveraging Apple Silicon's unified memory and Metal acceleration.

Core modules:
- ops: Vision operations (bbox, NMS, ROI pooling)
- models: Detection and segmentation models  
- data: Data loading and augmentation utilities
- transforms: Computer vision transforms
- utils: Utility functions
"""

from . import ops, models, data, transforms, utils

__version__ = "0.1.0"
__all__ = ["ops", "models", "data", "transforms", "utils"]