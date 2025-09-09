# Copyright © 2024 MLX Vision Contributors

"""
Loss Functions for Object Detection

Complete loss function implementations for YOLOv8 and other detection models:
- YOLOv8 loss with classification, objectness, and box regression losses
- Focal loss for classification
- IoU-based losses (IoU, GIoU, DIoU, CIoU)
- Label assignment and matching strategies
"""

from typing import Dict, List, Tuple, Optional
import mlx.core as mx
import mlx.nn as nn
from ..ops import bbox_iou
from ..utils import validate_boxes, validate_scores, PerformanceMonitor


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focal Loss = -α(1-p)^γ * log(p)
    
    Args:
        alpha: Weighting factor for rare class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: 'mean', 'sum' or 'none'
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def __call__(self, inputs: mx.array, targets: mx.array) -> mx.array:
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted logits of shape (N, C)
            targets: Ground truth labels of shape (N,) or (N, C) for one-hot
            
        Returns:
            Focal loss value
        """
        # Convert to probabilities
        probs = mx.softmax(inputs, axis=-1)
        
        # Handle one-hot or class index targets
        if targets.ndim == 1:
            # Class indices -> one-hot (simple approach)
            num_samples, num_classes = inputs.shape
            targets_one_hot = mx.zeros((num_samples, num_classes))
            
            # Build one-hot encoding row by row
            rows = []
            for i, label in enumerate(targets.tolist()):
                row = mx.zeros(num_classes)
                if 0 <= label < num_classes:
                    # Create new row with 1.0 at the correct position
                    row_list = [0.0] * num_classes
                    row_list[label] = 1.0
                    row = mx.array(row_list)
                rows.append(row)
            
            targets_one_hot = mx.stack(rows, axis=0) if rows else mx.zeros((0, num_classes))
        else:
            targets_one_hot = targets
        
        # Compute focal weight: (1 - p)^gamma
        focal_weight = mx.power(1.0 - probs, self.gamma)
        
        # Compute cross entropy: -log(p)
        log_probs = mx.log(mx.clip(probs, 1e-8, 1.0))
        ce_loss = -targets_one_hot * log_probs
        
        # Apply focal weight and alpha
        focal_loss = self.alpha * focal_weight * ce_loss
        
        # Sum over classes
        focal_loss = mx.sum(focal_loss, axis=-1)
        
        # Apply reduction
        if self.reduction == 'mean':
            return mx.mean(focal_loss)
        elif self.reduction == 'sum':
            return mx.sum(focal_loss)
        else:
            return focal_loss


class IoULoss(nn.Module):
    """
    IoU-based losses for bounding box regression.
    
    Supports multiple IoU variants:
    - IoU: Standard Intersection over Union
    - GIoU: Generalized IoU (considers enclosing box)
    - DIoU: Distance IoU (considers center point distance) 
    - CIoU: Complete IoU (considers overlap, distance, and aspect ratio)
    """
    
    def __init__(self, iou_type: str = 'ciou', eps: float = 1e-7):
        super().__init__()
        self.iou_type = iou_type.lower()
        self.eps = eps
        
        if self.iou_type not in ['iou', 'giou', 'diou', 'ciou']:
            raise ValueError(f"Unsupported IoU type: {iou_type}")
    
    def __call__(self, pred_boxes: mx.array, target_boxes: mx.array) -> mx.array:
        """
        Compute IoU-based loss.
        
        Args:
            pred_boxes: Predicted boxes (N, 4) in [x1, y1, x2, y2] format
            target_boxes: Target boxes (N, 4) in [x1, y1, x2, y2] format
            
        Returns:
            IoU loss value (1 - IoU)
        """
        validate_boxes(pred_boxes, "pred_boxes")
        validate_boxes(target_boxes, "target_boxes")
        
        if self.iou_type == 'iou':
            iou = self._compute_iou(pred_boxes, target_boxes)
        elif self.iou_type == 'giou':
            iou = self._compute_giou(pred_boxes, target_boxes)
        elif self.iou_type == 'diou':
            iou = self._compute_diou(pred_boxes, target_boxes)
        else:  # ciou
            iou = self._compute_ciou(pred_boxes, target_boxes)
        
        return 1.0 - iou
    
    def _compute_iou(self, boxes1: mx.array, boxes2: mx.array) -> mx.array:
        """Standard IoU computation."""
        # Intersection
        x1 = mx.maximum(boxes1[:, 0], boxes2[:, 0])
        y1 = mx.maximum(boxes1[:, 1], boxes2[:, 1])
        x2 = mx.minimum(boxes1[:, 2], boxes2[:, 2])
        y2 = mx.minimum(boxes1[:, 3], boxes2[:, 3])
        
        intersection = mx.maximum(x2 - x1, 0) * mx.maximum(y2 - y1, 0)
        
        # Union
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        union = area1 + area2 - intersection
        
        return intersection / (union + self.eps)
    
    def _compute_giou(self, boxes1: mx.array, boxes2: mx.array) -> mx.array:
        """Generalized IoU computation."""
        iou = self._compute_iou(boxes1, boxes2)
        
        # Enclosing box
        x1_enc = mx.minimum(boxes1[:, 0], boxes2[:, 0])
        y1_enc = mx.minimum(boxes1[:, 1], boxes2[:, 1])
        x2_enc = mx.maximum(boxes1[:, 2], boxes2[:, 2])
        y2_enc = mx.maximum(boxes1[:, 3], boxes2[:, 3])
        
        enc_area = (x2_enc - x1_enc) * (y2_enc - y1_enc)
        union = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1]) + \
                (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1]) - \
                mx.maximum(mx.minimum(boxes1[:, 2], boxes2[:, 2]) - mx.maximum(boxes1[:, 0], boxes2[:, 0]), 0) * \
                mx.maximum(mx.minimum(boxes1[:, 3], boxes2[:, 3]) - mx.maximum(boxes1[:, 1], boxes2[:, 1]), 0)
        
        giou = iou - (enc_area - union) / (enc_area + self.eps)
        return giou
    
    def _compute_ciou(self, boxes1: mx.array, boxes2: mx.array) -> mx.array:
        """Complete IoU computation."""
        iou = self._compute_iou(boxes1, boxes2)
        
        # Center points
        cx1 = (boxes1[:, 0] + boxes1[:, 2]) / 2
        cy1 = (boxes1[:, 1] + boxes1[:, 3]) / 2
        cx2 = (boxes2[:, 0] + boxes2[:, 2]) / 2
        cy2 = (boxes2[:, 1] + boxes2[:, 3]) / 2
        
        # Distance between centers
        center_dist = (cx1 - cx2)**2 + (cy1 - cy2)**2
        
        # Diagonal of enclosing box
        x1_enc = mx.minimum(boxes1[:, 0], boxes2[:, 0])
        y1_enc = mx.minimum(boxes1[:, 1], boxes2[:, 1])
        x2_enc = mx.maximum(boxes1[:, 2], boxes2[:, 2])
        y2_enc = mx.maximum(boxes1[:, 3], boxes2[:, 3])
        diag_enc = (x2_enc - x1_enc)**2 + (y2_enc - y1_enc)**2
        
        # Aspect ratio penalty
        w1, h1 = boxes1[:, 2] - boxes1[:, 0], boxes1[:, 3] - boxes1[:, 1]
        w2, h2 = boxes2[:, 2] - boxes2[:, 0], boxes2[:, 3] - boxes2[:, 1]
        
        v = (4 / (mx.pi**2)) * mx.power(mx.arctan(w2/h2) - mx.arctan(w1/h1), 2)
        alpha = v / (1 - iou + v + self.eps)
        
        ciou = iou - center_dist / (diag_enc + self.eps) - alpha * v
        return ciou


class YOLOv8Loss(nn.Module):
    """
    Complete YOLOv8 loss function.
    
    Combines:
    1. Classification loss (Focal Loss or BCE)
    2. Objectness loss (BCE) 
    3. Box regression loss (CIoU)
    4. Label assignment strategy
    """
    
    def __init__(
        self,
        num_classes: int,
        use_focal_loss: bool = True,
        box_loss_weight: float = 7.5,
        cls_loss_weight: float = 0.5,
        obj_loss_weight: float = 1.0,
        iou_type: str = 'ciou'
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.box_loss_weight = box_loss_weight
        self.cls_loss_weight = cls_loss_weight
        self.obj_loss_weight = obj_loss_weight
        
        # Loss functions
        if use_focal_loss:
            self.cls_loss_fn = FocalLoss(alpha=0.25, gamma=1.5)
        else:
            self.cls_loss_fn = nn.losses.cross_entropy
            
        # Use standard cross entropy for objectness (converted to binary)  
        self.obj_loss_fn = lambda pred, target: mx.mean(-target * mx.log(mx.sigmoid(pred) + 1e-8) - (1 - target) * mx.log(1 - mx.sigmoid(pred) + 1e-8))
        self.box_loss_fn = IoULoss(iou_type=iou_type)
    
    def __call__(
        self, 
        predictions: List[Dict[str, mx.array]], 
        targets: List[Dict[str, mx.array]]
    ) -> Dict[str, mx.array]:
        """
        Compute YOLOv8 loss.
        
        Args:
            predictions: List of prediction dicts from different FPN levels
                Each dict contains: 'cls_pred', 'reg_pred', 'obj_pred', 'stride'
            targets: List of target dicts for each image in batch
                Each dict contains: 'boxes', 'labels', 'image_size'
                
        Returns:
            Dict with individual losses and total loss
        """
        with PerformanceMonitor("YOLOv8 loss computation"):
            batch_size = predictions[0]['cls_pred'].shape[0] if predictions else 1
            
            total_cls_loss = mx.array(0.0)
            total_obj_loss = mx.array(0.0)
            total_box_loss = mx.array(0.0)
            num_pos = mx.array(0.0)
            
            # Process each image in the batch
            for batch_idx in range(batch_size):
                if batch_idx >= len(targets):
                    continue
                    
                target = targets[batch_idx]
                gt_boxes = target['boxes']
                gt_labels = target['labels']
                
                if len(gt_boxes) == 0:
                    continue
                
                # Collect predictions from all FPN levels for this batch item
                all_pred_boxes = []
                all_pred_cls = []
                all_pred_obj = []
                
                for level_idx, pred in enumerate(predictions):
                    stride = pred['stride']
                    h, w = pred['cls_pred'].shape[1:3]
                    
                    # Create grid centers
                    grid_x, grid_y = mx.meshgrid(mx.arange(w), mx.arange(h), indexing='xy')
                    grid_centers = mx.stack([
                        (grid_x.flatten() + 0.5) * stride,
                        (grid_y.flatten() + 0.5) * stride
                    ], axis=1)
                    
                    # Get predictions for this batch item
                    cls_pred = pred['cls_pred'][batch_idx].reshape(-1, self.num_classes)
                    reg_pred = pred['reg_pred'][batch_idx].reshape(-1, 4) 
                    obj_pred = pred['obj_pred'][batch_idx].reshape(-1, 1)
                    
                    # Decode boxes (center + size format -> corner format)
                    # Apply sigmoid to ensure positive sizes
                    cx = grid_centers[:, 0] + mx.sigmoid(reg_pred[:, 0]) * stride
                    cy = grid_centers[:, 1] + mx.sigmoid(reg_pred[:, 1]) * stride 
                    w = mx.exp(mx.clip(reg_pred[:, 2], -10, 10)) * stride
                    h = mx.exp(mx.clip(reg_pred[:, 3], -10, 10)) * stride
                    
                    # Convert to corner format [x1, y1, x2, y2]
                    pred_boxes = mx.stack([
                        cx - w/2,  # x1
                        cy - h/2,  # y1
                        cx + w/2,  # x2
                        cy + h/2   # y2
                    ], axis=1)
                    
                    all_pred_boxes.append(pred_boxes)
                    all_pred_cls.append(cls_pred)
                    all_pred_obj.append(obj_pred)
                
                if not all_pred_boxes:
                    continue
                
                # Concatenate predictions from all levels
                pred_boxes = mx.concatenate(all_pred_boxes, axis=0)
                pred_cls = mx.concatenate(all_pred_cls, axis=0)
                pred_obj = mx.concatenate(all_pred_obj, axis=0)
                
                # Label assignment (simplified - assign to closest anchor)
                pos_mask, assigned_gt_idx = self._assign_targets(
                    pred_boxes, gt_boxes, gt_labels
                )
                
                num_pos_curr = mx.sum(pos_mask.astype(mx.float32))
                num_pos += num_pos_curr
                
                if num_pos_curr > 0:
                    # Positive samples (convert boolean mask to indices)
                    pos_indices = []
                    for i, is_pos in enumerate(pos_mask.tolist()):
                        if is_pos:
                            pos_indices.append(i)
                    
                    if pos_indices:
                        pos_indices = mx.array(pos_indices, dtype=mx.int32)
                        pos_pred_boxes = pred_boxes[pos_indices]
                        
                        # Get corresponding ground truth data
                        pos_gt_indices_list = []
                        for idx in pos_indices.tolist():
                            pos_gt_indices_list.append(int(assigned_gt_idx[idx]))
                        pos_gt_indices = mx.array(pos_gt_indices_list, dtype=mx.int32)
                        
                        pos_gt_boxes = gt_boxes[pos_gt_indices]
                        pos_pred_cls = pred_cls[pos_indices]
                        pos_gt_labels = gt_labels[pos_gt_indices]
                        
                        # Box regression loss
                        box_loss = mx.mean(self.box_loss_fn(pos_pred_boxes, pos_gt_boxes))
                        total_box_loss += box_loss
                        
                        # Classification loss  
                        cls_loss = self.cls_loss_fn(pos_pred_cls, pos_gt_labels)
                        total_cls_loss += cls_loss
                
                # Objectness loss (all anchors)
                obj_targets = pos_mask.astype(mx.float32)
                obj_loss = self.obj_loss_fn(pred_obj.flatten(), obj_targets)
                total_obj_loss += obj_loss
            
            # Normalize by number of positive samples
            num_pos = mx.maximum(num_pos, 1.0)
            
            total_cls_loss = total_cls_loss / num_pos * self.cls_loss_weight
            total_box_loss = total_box_loss / num_pos * self.box_loss_weight
            total_obj_loss = total_obj_loss / batch_size * self.obj_loss_weight
            
            total_loss = total_cls_loss + total_box_loss + total_obj_loss
            
            return {
                'total_loss': total_loss,
                'cls_loss': total_cls_loss,
                'box_loss': total_box_loss, 
                'obj_loss': total_obj_loss
            }
    
    def _assign_targets(
        self, 
        pred_boxes: mx.array, 
        gt_boxes: mx.array, 
        gt_labels: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """
        Simple label assignment strategy.
        
        Assigns each ground truth box to the closest predicted anchor.
        
        Returns:
            pos_mask: Boolean mask of positive anchors
            assigned_gt_idx: Index of assigned ground truth for each anchor
        """
        num_anchors = len(pred_boxes)
        num_gt = len(gt_boxes)
        
        if num_gt == 0:
            return mx.zeros(num_anchors, dtype=mx.bool_), mx.zeros(num_anchors, dtype=mx.int32)
        
        # Compute center distances between all anchors and ground truth boxes
        pred_centers = (pred_boxes[:, :2] + pred_boxes[:, 2:]) / 2  # (N, 2)
        gt_centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2  # (M, 2)
        
        # Distance matrix (N, M)
        distances = mx.sqrt(
            mx.sum((pred_centers[:, None, :] - gt_centers[None, :, :]) ** 2, axis=2)
        )
        
        # Assign each anchor to closest ground truth
        assigned_gt_idx = mx.argmin(distances, axis=1)
        min_distances = mx.min(distances, axis=1)
        
        # Consider anchors as positive if within threshold
        distance_threshold = 4.0  # pixels
        pos_mask = min_distances < distance_threshold
        
        return pos_mask, assigned_gt_idx


# Compiled version for performance
@mx.compile
def yolo_loss_compiled(
    predictions: List[Dict[str, mx.array]], 
    targets: List[Dict[str, mx.array]],
    loss_fn: YOLOv8Loss
) -> Dict[str, mx.array]:
    """JIT-compiled version of YOLO loss for maximum performance."""
    return loss_fn(predictions, targets)