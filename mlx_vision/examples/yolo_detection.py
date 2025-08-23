#!/usr/bin/env python3
# Copyright © 2024 MLX Vision Contributors

"""
YOLOv8 Object Detection Example

Demonstrates how to use YOLOv8 for object detection with MLX Vision.
Shows model creation, inference, and visualization of results.
"""

import mlx.core as mx
import numpy as np

# MLX Vision imports
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import YOLOv8
from ops import nms


def create_sample_image(height=640, width=640):
    """Create a sample image for testing."""
    # Create a synthetic image with some patterns
    image = mx.random.normal((height, width, 3)) * 50 + 128
    image = mx.clip(image, 0, 255)
    
    # Add some rectangular patterns to simulate objects
    # Object 1: Red rectangle
    image = image.at[100:200, 100:200, 0].set(255)  # Red channel
    image = image.at[100:200, 100:200, 1:].set(128)  # Other channels
    
    # Object 2: Blue rectangle  
    image = image.at[300:400, 300:400, 2].set(255)  # Blue channel
    image = image.at[300:400, 300:400, :2].set(128)  # Other channels
    
    return image


def main():
    """Main function demonstrating YOLOv8 usage."""
    print("MLX Vision - YOLOv8 Object Detection Example")
    print("=" * 50)
    
    # Model configuration
    num_classes = 80  # COCO classes
    input_size = 640
    
    print(f"Creating YOLOv8 model...")
    print(f"- Classes: {num_classes}")
    print(f"- Input size: {input_size}x{input_size}")
    
    # Create YOLOv8 model
    model = YOLOv8(
        num_classes=num_classes,
        input_size=input_size,
        backbone='efficientnet_b0',
        use_depthwise=False
    )
    
    # Initialize model parameters
    print("Initializing model parameters...")
    mx.eval(model.parameters())
    
    # Count parameters
    param_count = sum(
        param.size for param in mx.tree_flatten(model.parameters())[0]
    )
    print(f"Model parameters: {param_count:,}")
    
    # Create sample input
    print("\nPreparing sample input...")
    batch_size = 2
    sample_images = mx.stack([
        create_sample_image(input_size, input_size),
        create_sample_image(input_size, input_size)
    ])
    
    print(f"Input shape: {sample_images.shape}")
    print(f"Input dtype: {sample_images.dtype}")
    print(f"Input range: [{float(mx.min(sample_images)):.1f}, {float(mx.max(sample_images)):.1f}]")
    
    # Forward pass
    print("\nRunning inference...")
    
    try:
        # Get raw predictions
        raw_predictions = model(sample_images)
        
        print(f"Raw predictions from {len(raw_predictions)} feature levels:")
        for i, pred in enumerate(raw_predictions):
            stride = model.strides[i]
            cls_shape = pred['cls_pred'].shape
            reg_shape = pred['reg_pred'].shape  
            obj_shape = pred['obj_pred'].shape
            
            print(f"  Level {i} (stride {stride}):")
            print(f"    Classification: {cls_shape}")
            print(f"    Regression: {reg_shape}")
            print(f"    Objectness: {obj_shape}")
        
        # Run inference with post-processing
        print("\nRunning inference with post-processing...")
        results = model.predict(
            sample_images,
            conf_threshold=0.25,
            iou_threshold=0.45,
            max_detections=100
        )
        
        print("\nDetection results:")
        for batch_idx in range(batch_size):
            boxes = results['boxes'][batch_idx]
            scores = results['scores'][batch_idx]
            labels = results['labels'][batch_idx]
            
            print(f"  Image {batch_idx}: {len(boxes)} detections")
            
            if len(boxes) > 0:
                print(f"    Boxes shape: {boxes.shape}")
                print(f"    Score range: [{float(mx.min(scores)):.3f}, {float(mx.max(scores)):.3f}]")
                print(f"    Unique labels: {mx.unique(labels).tolist()}")
                
                # Show top 3 detections
                top_indices = mx.argsort(scores)[::-1][:3]
                for i, idx in enumerate(top_indices):
                    if i >= len(boxes):
                        break
                    box = boxes[idx]
                    score = scores[idx]  
                    label = labels[idx]
                    print(f"      Detection {i+1}: class={int(label)}, "
                          f"score={float(score):.3f}, "
                          f"box=[{float(box[0]):.1f}, {float(box[1]):.1f}, "
                          f"{float(box[2]):.1f}, {float(box[3]):.1f}]")
            else:
                print("    No detections above threshold")
        
        print("\n✓ Inference completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test individual components
    print("\nTesting individual components...")
    
    # Test bounding box operations
    print("Testing bbox operations...")
    from ops import bbox_iou, box_area
    
    test_boxes1 = mx.array([[0, 0, 10, 10], [5, 5, 15, 15]])
    test_boxes2 = mx.array([[0, 0, 5, 5], [10, 10, 20, 20]])
    
    iou_matrix = bbox_iou(test_boxes1, test_boxes2)
    areas = box_area(test_boxes1)
    
    print(f"  IoU matrix shape: {iou_matrix.shape}")
    print(f"  Box areas: {areas.tolist()}")
    
    # Test NMS
    print("Testing NMS...")
    test_boxes = mx.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]])
    test_scores = mx.array([0.9, 0.8, 0.7])
    
    keep_indices = nms(test_boxes, test_scores, iou_threshold=0.5)
    print(f"  NMS kept {len(keep_indices)} out of {len(test_boxes)} boxes")
    print(f"  Kept indices: {keep_indices.tolist()}")
    
    print("\n✓ All tests completed successfully!")
    
    # Performance information
    print("\nPerformance Notes:")
    print("- Model uses Metal acceleration when available")
    print("- Unified memory reduces data copying overhead") 
    print("- JIT compilation improves repeated inference speed")
    print("- Lazy evaluation minimizes memory usage")
    
    print(f"\nModel ready for deployment!")


if __name__ == "__main__":
    main()