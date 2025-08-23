#!/usr/bin/env python3

"""
Debug script to test individual MLX Vision operations
"""

import mlx.core as mx
import numpy as np

# Test basic MLX operations
print("Testing basic MLX operations...")

# Test bbox_iou
print("\n=== Testing bbox_iou ===")
from ops.bbox_utils import bbox_iou, box_area

boxes1 = mx.array([
    [0, 0, 10, 10],
    [5, 5, 15, 15],
])

boxes2 = mx.array([
    [0, 0, 5, 5],
    [10, 10, 20, 20],
])

print(f"boxes1: {boxes1}")
print(f"boxes2: {boxes2}")

# Test areas
areas1 = box_area(boxes1)
areas2 = box_area(boxes2)
print(f"areas1: {areas1}")
print(f"areas2: {areas2}")

# Test IoU
iou = bbox_iou(boxes1, boxes2)
print(f"IoU matrix: {iou}")

# Manual IoU calculation for verification
# Box1[0] = [0,0,10,10], Box2[0] = [0,0,5,5]
# Intersection = [0,0,5,5] -> area = 25
# Union = 100 + 25 - 25 = 100
# IoU = 25/100 = 0.25
print(f"Expected IoU[0,0]: 0.25, Got: {float(iou[0,0])}")

# Test where function
print("\n=== Testing where function ===")
mask = mx.array([True, False, True, False])
print(f"mask: {mask}")

# Try different MLX where syntax
try:
    indices = mx.argmax(mask.astype(mx.int32))
    print(f"argmax approach: {indices}")
except Exception as e:
    print(f"argmax failed: {e}")

# Test array indexing patterns
print("\n=== Testing array operations ===")
arr = mx.array([1, 2, 3, 4, 5])
print(f"Original array: {arr}")

# Test different indexing approaches
try:
    # Test boolean indexing
    mask = mx.array([True, False, True, False, True])
    filtered = arr[mask]
    print(f"Boolean indexing: {filtered}")
except Exception as e:
    print(f"Boolean indexing failed: {e}")

# Test array modification
try:
    # Create mutable copy
    arr_copy = arr + 0  # Force evaluation and copy
    print(f"Array copy: {arr_copy}")
except Exception as e:
    print(f"Array copy failed: {e}")

print("\nDone!")