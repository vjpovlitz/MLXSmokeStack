# Copyright © 2024 MLX Vision Contributors

"""
Test Core Vision Operations

Tests for bbox_utils, nms, roi_ops, and anchor_gen modules.
"""

import unittest
import mlx.core as mx
import numpy as np

# Import our modules
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ops import bbox_iou, bbox_transform, bbox_clip, box_area
from ops import nms, batched_nms, soft_nms
from ops import roi_pool, roi_align  
from ops import generate_anchors, AnchorGenerator


class TestBBoxUtils(unittest.TestCase):
    """Test bounding box utilities."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Test boxes in [x1, y1, x2, y2] format
        self.boxes1 = mx.array([
            [0, 0, 10, 10],
            [5, 5, 15, 15],
            [20, 20, 30, 30]
        ])
        
        self.boxes2 = mx.array([
            [0, 0, 5, 5],
            [10, 10, 20, 20],
            [25, 25, 35, 35]
        ])
    
    def test_box_area(self):
        """Test box area computation."""
        areas = box_area(self.boxes1)
        expected = mx.array([100, 100, 100])  # All 10x10 boxes
        
        # Convert to numpy for testing
        np.testing.assert_array_almost_equal(np.array(areas), np.array(expected))
    
    def test_bbox_iou(self):
        """Test IoU computation."""
        iou_matrix = bbox_iou(self.boxes1, self.boxes2)
        
        # Check shape
        self.assertEqual(iou_matrix.shape, (3, 3))
        
        # Check known IoU values
        # Box1[0] vs Box2[0]: overlap area = 25, union = 100, IoU = 25/100 = 0.25
        expected_iou_00 = 0.25
        self.assertAlmostEqual(float(iou_matrix[0, 0]), expected_iou_00, places=5)
        
        # Box1[2] vs Box2[2]: overlap area = 25, union = 175, IoU = 25/175  
        expected_iou_22 = 25.0 / 175.0
        self.assertAlmostEqual(float(iou_matrix[2, 2]), expected_iou_22, places=5)
        
        # Non-overlapping boxes should have IoU = 0
        self.assertAlmostEqual(float(iou_matrix[0, 2]), 0.0, places=5)
    
    def test_bbox_transform(self):
        """Test bounding box transformation."""
        # Test with identity transformation
        deltas = mx.zeros((3, 4))  # No transformation
        transformed = bbox_transform(self.boxes1, deltas)
        
        # Should be close to original boxes
        np.testing.assert_array_almost_equal(np.array(transformed), np.array(self.boxes1), decimal=3)
    
    def test_bbox_clip(self):
        """Test bounding box clipping."""
        # Boxes that exceed image boundaries
        large_boxes = mx.array([
            [-5, -5, 15, 15],  # Extends outside
            [10, 10, 250, 250]  # Way outside
        ])
        
        img_shape = (224, 224)  # H, W
        clipped = bbox_clip(large_boxes, img_shape)
        
        # Check that all coordinates are within bounds
        self.assertTrue(mx.all(clipped >= 0))
        self.assertTrue(mx.all(clipped[:, [0, 2]] <= img_shape[1]))  # x coords <= width
        self.assertTrue(mx.all(clipped[:, [1, 3]] <= img_shape[0]))  # y coords <= height


class TestNMS(unittest.TestCase):
    """Test Non-Maximum Suppression operations."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Overlapping boxes with different scores
        self.boxes = mx.array([
            [0, 0, 10, 10],    # High score
            [1, 1, 11, 11],    # Medium score, high overlap with box 0
            [20, 20, 30, 30],  # Low score, no overlap
            [2, 2, 12, 12]     # Lowest score, high overlap with box 0
        ])
        
        self.scores = mx.array([0.9, 0.7, 0.8, 0.6])
        self.labels = mx.array([0, 0, 1, 0])  # Classes
    
    def test_nms_basic(self):
        """Test basic NMS functionality."""
        keep = nms(self.boxes, self.scores, iou_threshold=0.5)
        
        # Should keep highest scoring box and non-overlapping box
        # Box 0 (score 0.9) and Box 2 (score 0.8) should be kept
        expected_keep = [0, 2]  # Indices sorted by original order
        
        self.assertEqual(len(keep), 2)
        self.assertIn(0, keep)  # Highest scoring overlapping box
        self.assertIn(2, keep)  # Non-overlapping box
    
    def test_batched_nms(self):
        """Test batched NMS with class labels."""
        keep = batched_nms(self.boxes, self.scores, self.labels, iou_threshold=0.5)
        
        # Should keep boxes from different classes separately
        # Class 0: boxes 0, 1, 3 -> should keep box 0 (highest score)
        # Class 1: box 2 -> should keep box 2
        self.assertGreaterEqual(len(keep), 2)
        self.assertIn(0, keep)  # Best box from class 0
        self.assertIn(2, keep)  # Only box from class 1
    
    def test_soft_nms(self):
        """Test Soft NMS functionality."""
        keep, new_scores = soft_nms(self.boxes, self.scores, sigma=0.5)
        
        # Soft NMS should keep more boxes but with reduced scores
        self.assertGreaterEqual(len(keep), 2)
        self.assertLessEqual(len(keep), len(self.boxes))
        
        # Scores should be non-increasing
        sorted_scores = mx.sort(new_scores)[::-1]
        mx.testing.assert_array_equal(sorted_scores, new_scores)


class TestROIOps(unittest.TestCase):
    """Test ROI operations."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Feature map: batch=1, height=32, width=32, channels=256
        self.features = mx.random.normal((1, 32, 32, 256))
        
        # ROIs: [batch_idx, x1, y1, x2, y2]
        self.rois = mx.array([
            [0, 0, 0, 16, 16],    # Top-left quarter
            [0, 16, 16, 32, 32]   # Bottom-right quarter  
        ])
    
    def test_roi_pool(self):
        """Test ROI pooling operation."""
        pooled = roi_pool(self.features, self.rois, output_size=7, spatial_scale=1.0)
        
        # Check output shape
        expected_shape = (2, 7, 7, 256)  # (num_rois, pool_h, pool_w, channels)
        self.assertEqual(pooled.shape, expected_shape)
        
        # Check that output values are reasonable (not NaN or infinite)
        self.assertTrue(mx.all(mx.isfinite(pooled)))
    
    def test_roi_align(self):
        """Test ROI align operation."""
        aligned = roi_align(
            self.features, self.rois, 
            output_size=7, 
            spatial_scale=1.0,
            sampling_ratio=2
        )
        
        # Check output shape
        expected_shape = (2, 7, 7, 256)
        self.assertEqual(aligned.shape, expected_shape)
        
        # Check that output values are reasonable
        self.assertTrue(mx.all(mx.isfinite(aligned)))


class TestAnchorGeneration(unittest.TestCase):
    """Test anchor generation utilities."""
    
    def test_generate_anchors(self):
        """Test basic anchor generation."""
        anchors = generate_anchors(
            base_size=16,
            ratios=[0.5, 1.0, 2.0],
            scales=[8, 16, 32]
        )
        
        # Should generate 3 ratios × 3 scales = 9 anchors
        self.assertEqual(anchors.shape, (9, 4))
        
        # Check that anchors are centered at origin
        centers_x = (anchors[:, 0] + anchors[:, 2]) / 2
        centers_y = (anchors[:, 1] + anchors[:, 3]) / 2
        
        mx.testing.assert_array_almost_equal(centers_x, mx.zeros_like(centers_x))
        mx.testing.assert_array_almost_equal(centers_y, mx.zeros_like(centers_y))
    
    def test_anchor_generator(self):
        """Test AnchorGenerator class."""
        anchor_gen = AnchorGenerator(
            sizes=[[32], [64], [128]],
            ratios=[[0.5, 1.0, 2.0]] * 3,
            strides=[8, 16, 32]
        )
        
        # Mock feature maps
        feature_maps = [
            mx.random.normal((1, 32, 32, 256)),  # Stride 8
            mx.random.normal((1, 16, 16, 256)),  # Stride 16
            mx.random.normal((1, 8, 8, 256))     # Stride 32
        ]
        
        anchors_per_level = anchor_gen(feature_maps)
        
        # Should generate anchors for each level
        self.assertEqual(len(anchors_per_level), 3)
        
        # Check anchor counts per level
        # Level 0: 32×32 grid × 3 anchors = 3072
        # Level 1: 16×16 grid × 3 anchors = 768  
        # Level 2: 8×8 grid × 3 anchors = 192
        expected_counts = [32*32*3, 16*16*3, 8*8*3]
        
        for i, (anchors, expected_count) in enumerate(zip(anchors_per_level, expected_counts)):
            self.assertEqual(anchors.shape[0], expected_count)
            self.assertEqual(anchors.shape[1], 4)  # [x1, y1, x2, y2]


class TestPerformance(unittest.TestCase):
    """Test performance of core operations."""
    
    def test_iou_performance(self):
        """Test IoU computation performance with large arrays."""
        # Large number of boxes
        num_boxes = 1000
        boxes1 = mx.random.uniform(0, 100, (num_boxes, 4))
        boxes2 = mx.random.uniform(0, 100, (num_boxes, 4))
        
        # Ensure valid box format (x2 > x1, y2 > y1)
        boxes1 = mx.concatenate([
            boxes1[:, :2],
            boxes1[:, :2] + mx.abs(boxes1[:, 2:])
        ], axis=1)
        boxes2 = mx.concatenate([
            boxes2[:, :2], 
            boxes2[:, :2] + mx.abs(boxes2[:, 2:])
        ], axis=1)
        
        # Compute IoU (this tests that the operation completes without error)
        iou_matrix = bbox_iou(boxes1, boxes2)
        
        # Check output shape and validity
        self.assertEqual(iou_matrix.shape, (num_boxes, num_boxes))
        self.assertTrue(mx.all(iou_matrix >= 0))
        self.assertTrue(mx.all(iou_matrix <= 1))
    
    def test_nms_performance(self):
        """Test NMS performance with many boxes."""
        num_boxes = 500
        boxes = mx.random.uniform(0, 100, (num_boxes, 4))
        scores = mx.random.uniform(0, 1, (num_boxes,))
        
        # Ensure valid box format
        boxes = mx.concatenate([
            boxes[:, :2],
            boxes[:, :2] + mx.abs(boxes[:, 2:]) + 1  # Add 1 to ensure positive size
        ], axis=1)
        
        # Apply NMS
        keep = nms(boxes, scores, iou_threshold=0.5)
        
        # Check that result is valid
        self.assertLessEqual(len(keep), num_boxes)
        self.assertTrue(mx.all(keep >= 0))
        self.assertTrue(mx.all(keep < num_boxes))


if __name__ == '__main__':
    # Run tests with MLX evaluation
    mx.eval([])  # Initialize MLX
    unittest.main()