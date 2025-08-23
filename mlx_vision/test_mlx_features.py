#!/usr/bin/env python3

"""
Test MLX-specific features and syntax
"""

import mlx.core as mx
import numpy as np

print("Testing MLX features...")

# Test where functionality
print("\n=== Testing MLX where alternatives ===")
mask = mx.array([True, False, True, False, True])
arr = mx.array([10, 20, 30, 40, 50])

print(f"mask: {mask}")
print(f"arr: {arr}")

# Method 1: Use nonzero (if available)
try:
    indices = mx.nonzero(mask)[0]
    print(f"nonzero method: {indices}")
except Exception as e:
    print(f"nonzero failed: {e}")

# Method 2: Manual approach with arange
try:
    all_indices = mx.arange(len(mask))
    # This won't work with boolean indexing, need alternative
    print(f"all_indices: {all_indices}")
except Exception as e:
    print(f"arange approach failed: {e}")

# Test array modification patterns
print("\n=== Testing array modification ===")
arr = mx.zeros((3, 4))
print(f"Initial array: {arr}")

# Test if .at syntax works
try:
    # Try the JAX-style syntax
    new_arr = arr.at[0, :].set(mx.array([1, 2, 3, 4]))
    print(f"JAX-style modification worked: {new_arr}")
except Exception as e:
    print(f"JAX-style failed: {e}")

# Try direct assignment approach
try:
    arr_copy = arr.copy() if hasattr(arr, 'copy') else arr + 0
    # Direct assignment might not work, need to create new array
    row = mx.array([1, 2, 3, 4])
    rows = [row if i == 0 else arr[i] for i in range(3)]
    new_arr = mx.stack(rows)
    print(f"Manual reconstruction: {new_arr}")
except Exception as e:
    print(f"Manual approach failed: {e}")

# Test conditional operations
print("\n=== Testing conditional operations ===")
scores = mx.array([0.9, 0.7, 0.8, 0.6])
threshold = 0.75

# Test comparison
mask = scores >= threshold
print(f"scores >= {threshold}: {mask}")

# Test argmax/argsort
sorted_indices = mx.argsort(scores)[::-1]
print(f"sorted indices (desc): {sorted_indices}")

print("\nDone!")