# Copyright © 2024 MLX Vision Contributors

"""
Object Detection Models

YOLO-style detection models optimized for MLX:
- YOLOv8 architecture with modern improvements
- Flexible detection heads for different anchor strategies  
- Unified detection model interface
- Leverages MLX's Metal acceleration and unified memory
"""

from typing import Dict, List, Optional, Tuple, Union
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.base import Module

from .backbones import EfficientNetBackbone
from .necks import FeaturePyramidNetwork
from ..ops import AnchorGenerator, nms


class YOLOHead(Module):
    """
    YOLO detection head with anchor-free design.
    
    Predicts objectness, class probabilities, and bounding box coordinates
    directly without predefined anchors.
    """
    
    def __init__(
        self,
        num_classes: int,
        in_channels: int = 256,
        feat_channels: int = 256,
        stacked_convs: int = 3,
        use_depthwise: bool = False
    ):
        """
        Initialize YOLO detection head.
        
        Args:
            num_classes: Number of object classes
            in_channels: Input feature channels
            feat_channels: Feature channels in head
            stacked_convs: Number of stacked convolutions
            use_depthwise: Use depthwise separable convolutions
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.stacked_convs = stacked_convs
        
        # Build classification and regression branches
        self.cls_convs = []
        self.reg_convs = []
        
        for i in range(stacked_convs):
            conv_in_channels = in_channels if i == 0 else feat_channels
            
            if use_depthwise:
                # Depthwise separable convolution
                self.cls_convs.extend([
                    nn.Conv2d(conv_in_channels, conv_in_channels, 
                             kernel_size=3, padding=1, groups=conv_in_channels),
                    nn.Conv2d(conv_in_channels, feat_channels, kernel_size=1),
                    nn.BatchNorm(feat_channels),
                    nn.SiLU()
                ])
                self.reg_convs.extend([
                    nn.Conv2d(conv_in_channels, conv_in_channels,
                             kernel_size=3, padding=1, groups=conv_in_channels), 
                    nn.Conv2d(conv_in_channels, feat_channels, kernel_size=1),
                    nn.BatchNorm(feat_channels),
                    nn.SiLU()
                ])
            else:
                # Standard convolution
                self.cls_convs.extend([
                    nn.Conv2d(conv_in_channels, feat_channels, 
                             kernel_size=3, padding=1),
                    nn.BatchNorm(feat_channels),
                    nn.SiLU()
                ])
                self.reg_convs.extend([
                    nn.Conv2d(conv_in_channels, feat_channels,
                             kernel_size=3, padding=1),
                    nn.BatchNorm(feat_channels), 
                    nn.SiLU()
                ])
        
        # Output layers
        self.cls_out = nn.Conv2d(feat_channels, num_classes, kernel_size=1)
        self.reg_out = nn.Conv2d(feat_channels, 4, kernel_size=1)  # x, y, w, h
        self.obj_out = nn.Conv2d(feat_channels, 1, kernel_size=1)  # objectness
        
        # Convert lists to sequential modules
        self.cls_convs = nn.Sequential(*self.cls_convs)
        self.reg_convs = nn.Sequential(*self.reg_convs)
    
    def __call__(self, x: mx.array) -> Dict[str, mx.array]:
        """
        Forward pass of YOLO head.
        
        Args:
            x: Input features of shape (B, H, W, C)
            
        Returns:
            Dictionary with 'cls_pred', 'reg_pred', 'obj_pred' predictions
        """
        # Classification branch
        cls_feat = self.cls_convs(x)
        cls_pred = self.cls_out(cls_feat)
        
        # Regression branch  
        reg_feat = self.reg_convs(x)
        reg_pred = self.reg_out(reg_feat)
        obj_pred = self.obj_out(reg_feat)
        
        return {
            'cls_pred': cls_pred,  # (B, H, W, num_classes)
            'reg_pred': reg_pred,  # (B, H, W, 4)
            'obj_pred': obj_pred   # (B, H, W, 1)
        }


class YOLOv8(Module):
    """
    YOLOv8 object detection model optimized for MLX.
    
    Modern YOLO architecture with:
    - EfficientNet backbone for feature extraction
    - Feature Pyramid Network for multi-scale features
    - Anchor-free detection heads
    - Optimized for Apple Silicon with Metal acceleration
    
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.models as models
        >>> 
        >>> model = models.YOLOv8(num_classes=80, input_size=640)
        >>> mx.eval(model.parameters())
        >>> 
        >>> # Forward pass
        >>> x = mx.random.normal((1, 640, 640, 3))
        >>> predictions = model(x)
    """
    
    def __init__(
        self,
        num_classes: int = 80,
        input_size: int = 640,
        backbone: str = 'efficientnet_b0',
        neck_channels: int = 256,
        head_channels: int = 256,
        strides: List[int] = [8, 16, 32],
        use_depthwise: bool = False
    ):
        """
        Initialize YOLOv8 model.
        
        Args:
            num_classes: Number of object classes
            input_size: Input image size (square)
            backbone: Backbone architecture name
            neck_channels: FPN neck channels
            head_channels: Detection head channels
            strides: Feature map strides
            use_depthwise: Use depthwise separable convolutions
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.input_size = input_size
        self.strides = strides
        
        # Backbone network
        self.backbone = EfficientNetBackbone(
            variant=backbone,
            pretrained=False,
            features_only=True
        )
        
        # Feature Pyramid Network
        backbone_channels = self.backbone.feature_channels
        self.neck = FeaturePyramidNetwork(
            in_channels=backbone_channels[-3:],  # Use last 3 levels
            out_channels=neck_channels
        )
        
        # Detection heads for each feature level
        self.heads = []
        for _ in range(len(strides)):
            head = YOLOHead(
                num_classes=num_classes,
                in_channels=neck_channels,
                feat_channels=head_channels,
                use_depthwise=use_depthwise
            )
            self.heads.append(head)
    
    def __call__(self, x: mx.array) -> List[Dict[str, mx.array]]:
        """
        Forward pass of YOLOv8.
        
        Args:
            x: Input images of shape (B, H, W, 3)
            
        Returns:
            List of prediction dictionaries, one per feature level
        """
        # Extract backbone features
        backbone_features = self.backbone(x)
        
        # Apply feature pyramid network
        fpn_features = self.neck(backbone_features[-3:])  # Use last 3 levels
        
        # Apply detection heads
        predictions = []
        for i, (features, head) in enumerate(zip(fpn_features, self.heads)):
            level_pred = head(features)
            level_pred['stride'] = self.strides[i]
            predictions.append(level_pred)
        
        return predictions
    
    def predict(
        self,
        x: mx.array,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 300
    ) -> Dict[str, mx.array]:
        """
        Run inference with post-processing.
        
        Args:
            x: Input images of shape (B, H, W, 3)
            conf_threshold: Confidence threshold for filtering
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections per image
            
        Returns:
            Dictionary with 'boxes', 'scores', 'labels' for each image
        """
        # Get raw predictions
        raw_predictions = self(x)
        
        # Decode predictions to boxes and scores
        all_boxes = []
        all_scores = []
        all_labels = []
        
        batch_size = x.shape[0]
        
        for batch_idx in range(batch_size):
            boxes_per_image = []
            scores_per_image = []
            labels_per_image = []
            
            for level_idx, pred in enumerate(raw_predictions):
                stride = self.strides[level_idx]
                
                # Extract predictions for this batch item
                cls_pred = pred['cls_pred'][batch_idx]  # (H, W, num_classes)
                reg_pred = pred['reg_pred'][batch_idx]  # (H, W, 4)
                obj_pred = pred['obj_pred'][batch_idx]  # (H, W, 1)
                
                # Decode boxes and scores
                boxes, scores, labels = self._decode_predictions(
                    cls_pred, reg_pred, obj_pred, stride, conf_threshold
                )
                
                if len(boxes) > 0:
                    boxes_per_image.append(boxes)
                    scores_per_image.append(scores)
                    labels_per_image.append(labels)
            
            # Concatenate all levels
            if len(boxes_per_image) > 0:
                boxes_per_image = mx.concatenate(boxes_per_image, axis=0)
                scores_per_image = mx.concatenate(scores_per_image, axis=0)
                labels_per_image = mx.concatenate(labels_per_image, axis=0)
                
                # Apply NMS
                keep_indices = nms(boxes_per_image, scores_per_image, iou_threshold)
                
                # Limit number of detections
                if len(keep_indices) > max_detections:
                    # Keep top scoring detections
                    top_scores_indices = mx.argsort(scores_per_image[keep_indices])[::-1]
                    keep_indices = keep_indices[top_scores_indices[:max_detections]]
                
                all_boxes.append(boxes_per_image[keep_indices])
                all_scores.append(scores_per_image[keep_indices]) 
                all_labels.append(labels_per_image[keep_indices])
            else:
                # No detections for this image
                all_boxes.append(mx.zeros((0, 4)))
                all_scores.append(mx.zeros((0,)))
                all_labels.append(mx.zeros((0,), dtype=mx.int32))
        
        return {
            'boxes': all_boxes,
            'scores': all_scores,
            'labels': all_labels
        }
    
    def _decode_predictions(
        self,
        cls_pred: mx.array,
        reg_pred: mx.array, 
        obj_pred: mx.array,
        stride: int,
        conf_threshold: float
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Decode raw predictions to boxes, scores, and labels."""
        h, w, num_classes = cls_pred.shape
        
        # Create grid coordinates
        grid_x, grid_y = mx.meshgrid(mx.arange(w), mx.arange(h), indexing='xy')
        grid_x = grid_x.flatten()
        grid_y = grid_y.flatten()
        
        # Flatten predictions
        cls_pred = cls_pred.reshape(-1, num_classes)  # (H*W, num_classes)
        reg_pred = reg_pred.reshape(-1, 4)  # (H*W, 4)
        obj_pred = obj_pred.reshape(-1, 1)  # (H*W, 1)
        
        # Apply sigmoid to get probabilities
        cls_scores = mx.sigmoid(cls_pred)
        obj_scores = mx.sigmoid(obj_pred)
        
        # Compute final confidence scores
        conf_scores = cls_scores * obj_scores  # (H*W, num_classes)
        
        # Get best class and confidence for each grid cell
        best_scores = mx.max(conf_scores, axis=1)  # (H*W,)
        best_labels = mx.argmax(conf_scores, axis=1)  # (H*W,)
        
        # Filter by confidence threshold
        valid_mask = best_scores >= conf_threshold
        if not mx.any(valid_mask):
            return mx.zeros((0, 4)), mx.zeros((0,)), mx.zeros((0,), dtype=mx.int32)
        
        valid_indices = mx.where(valid_mask)[0]
        valid_scores = best_scores[valid_indices]
        valid_labels = best_labels[valid_indices]
        valid_reg = reg_pred[valid_indices]
        valid_grid_x = grid_x[valid_indices]
        valid_grid_y = grid_y[valid_indices]
        
        # Decode bounding boxes (center format to corner format)
        cx = (valid_grid_x + mx.sigmoid(valid_reg[:, 0])) * stride
        cy = (valid_grid_y + mx.sigmoid(valid_reg[:, 1])) * stride  
        w = mx.exp(valid_reg[:, 2]) * stride
        h = mx.exp(valid_reg[:, 3]) * stride
        
        # Convert to corner format
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        
        boxes = mx.stack([x1, y1, x2, y2], axis=1)
        
        return boxes, valid_scores, valid_labels


class DetectionModel(Module):
    """
    Generic detection model interface.
    
    Provides a unified interface for different detection architectures.
    """
    
    def __init__(self, backbone: Module, neck: Module, head: Module):
        """
        Initialize generic detection model.
        
        Args:
            backbone: Feature extraction backbone
            neck: Feature pyramid network
            head: Detection head
        """
        super().__init__()
        
        self.backbone = backbone
        self.neck = neck
        self.head = head
    
    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass."""
        features = self.backbone(x)
        fpn_features = self.neck(features)
        predictions = self.head(fpn_features)
        
        return predictions


# Import the complete loss function
from .losses import YOLOv8Loss, yolo_loss_compiled


# Training utilities for YOLO models
def create_yolo_loss(num_classes: int, **kwargs) -> YOLOv8Loss:
    """
    Create a YOLOv8 loss function.
    
    Args:
        num_classes: Number of object classes
        **kwargs: Additional loss configuration parameters
        
    Returns:
        Configured YOLOv8Loss instance
    """
    return YOLOv8Loss(num_classes=num_classes, **kwargs)


@mx.compile  # JIT compile for performance
def yolo_loss(
    predictions: List[Dict[str, mx.array]], 
    targets: List[Dict[str, mx.array]], 
    num_classes: int
) -> Dict[str, mx.array]:
    """
    Compute complete YOLOv8 loss.
    
    Args:
        predictions: List of prediction dictionaries from model forward pass
        targets: List of target dictionaries for each image
        num_classes: Number of object classes
        
    Returns:
        Dictionary with individual losses and total loss
    """
    loss_fn = YOLOv8Loss(num_classes=num_classes)
    return loss_fn(predictions, targets)


def load_yolo_weights(model: YOLOv8, weights_path: str) -> YOLOv8:
    """
    Load pre-trained YOLO weights.
    
    Args:
        model: YOLOv8 model instance
        weights_path: Path to weights file
        
    Returns:
        Model with loaded weights
    """
    # Load weights from file
    weights = mx.load(weights_path)
    
    # Update model parameters
    model.load_weights(weights)
    
    return model