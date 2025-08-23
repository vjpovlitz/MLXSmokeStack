# Copyright © 2024 MLX Vision Contributors

"""
Backbone Networks

Feature extraction backbones optimized for MLX:
- EfficientNet variants with modern architectures
- ResNet family for robust feature extraction
- Feature extraction utilities
- Optimized for Apple Silicon with Metal acceleration
"""

from typing import List, Optional, Tuple
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.base import Module


class ConvBNAct(Module):
    """Convolution + BatchNorm + Activation block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        activation: str = 'swish'
    ):
        super().__init__()
        
        if padding is None:
            padding = kernel_size // 2
            
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False
        )
        self.bn = nn.BatchNorm(out_channels)
        
        if activation == 'swish':
            self.act = nn.SiLU()
        elif activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'relu6':
            self.act = lambda x: mx.clip(nn.ReLU()(x), 0, 6)
        else:
            self.act = nn.Identity()
    
    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class DepthwiseSeparableConv(Module):
    """Depthwise separable convolution block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        activation: str = 'swish'
    ):
        super().__init__()
        
        if padding is None:
            padding = kernel_size // 2
            
        # Depthwise convolution
        self.depthwise = ConvBNAct(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            activation=activation
        )
        
        # Pointwise convolution
        self.pointwise = ConvBNAct(
            in_channels, out_channels,
            kernel_size=1,
            activation=activation
        )
    
    def __call__(self, x: mx.array) -> mx.array:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SqueezeExcitation(Module):
    """Squeeze-and-Excitation block for channel attention."""
    
    def __init__(self, in_channels: int, squeeze_ratio: float = 0.25):
        super().__init__()
        
        squeeze_channels = max(1, int(in_channels * squeeze_ratio))
        
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, 1),
            nn.SiLU(),
            nn.Conv2d(squeeze_channels, in_channels, 1),
            nn.Sigmoid()
        )
    
    def __call__(self, x: mx.array) -> mx.array:
        # Global average pooling
        squeezed = mx.mean(x, axis=(1, 2), keepdims=True)  # (B, 1, 1, C)
        
        # Excitation
        excitation = self.excitation(squeezed)
        
        # Scale input features
        return x * excitation


class MBConvBlock(Module):
    """Mobile Inverted Bottleneck Convolution block (MBConv)."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        expand_ratio: int = 6,
        se_ratio: float = 0.25,
        drop_rate: float = 0.0
    ):
        super().__init__()
        
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels
        self.drop_rate = drop_rate
        
        expanded_channels = in_channels * expand_ratio
        
        # Expansion phase
        if expand_ratio != 1:
            self.expand = ConvBNAct(in_channels, expanded_channels, kernel_size=1)
        else:
            self.expand = nn.Identity()
            
        # Depthwise convolution  
        self.depthwise = ConvBNAct(
            expanded_channels, expanded_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=expanded_channels
        )
        
        # Squeeze-and-excitation
        if se_ratio > 0:
            self.se = SqueezeExcitation(expanded_channels, se_ratio)
        else:
            self.se = nn.Identity()
            
        # Projection phase
        self.project = ConvBNAct(
            expanded_channels, out_channels,
            kernel_size=1,
            activation='none'
        )
        
        # Dropout for residual connection
        if drop_rate > 0:
            self.dropout = nn.Dropout(drop_rate)
        else:
            self.dropout = nn.Identity()
    
    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        
        # Expansion
        x = self.expand(x)
        
        # Depthwise
        x = self.depthwise(x)
        
        # Squeeze-and-excitation
        x = self.se(x)
        
        # Projection
        x = self.project(x)
        
        # Residual connection
        if self.use_residual:
            x = self.dropout(x)
            x = x + identity
            
        return x


class EfficientNetBackbone(Module):
    """
    EfficientNet backbone for object detection.
    
    Efficient and accurate convolutional neural networks with compound scaling.
    Optimized for MLX with Metal acceleration.
    
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.models as models
        >>> 
        >>> backbone = models.EfficientNetBackbone('efficientnet_b0')
        >>> mx.eval(backbone.parameters())
        >>> 
        >>> # Extract features
        >>> x = mx.random.normal((1, 224, 224, 3))
        >>> features = backbone(x)
        >>> print([f.shape for f in features])
    """
    
    def __init__(
        self,
        variant: str = 'efficientnet_b0',
        features_only: bool = False,
        pretrained: bool = False
    ):
        """
        Initialize EfficientNet backbone.
        
        Args:
            variant: EfficientNet variant ('efficientnet_b0' to 'efficientnet_b7')
            features_only: Return intermediate features for FPN
            pretrained: Load pre-trained ImageNet weights (not implemented)
        """
        super().__init__()
        
        self.variant = variant
        self.features_only = features_only
        
        # EfficientNet configurations
        configs = {
            'efficientnet_b0': {
                'width_mult': 1.0, 'depth_mult': 1.0, 'resolution': 224,
                'dropout_rate': 0.2
            },
            'efficientnet_b1': {
                'width_mult': 1.0, 'depth_mult': 1.1, 'resolution': 240,
                'dropout_rate': 0.2
            },
            'efficientnet_b2': {
                'width_mult': 1.1, 'depth_mult': 1.2, 'resolution': 260,
                'dropout_rate': 0.3
            },
            'efficientnet_b3': {
                'width_mult': 1.2, 'depth_mult': 1.4, 'resolution': 300,
                'dropout_rate': 0.3
            },
            'efficientnet_b4': {
                'width_mult': 1.4, 'depth_mult': 1.8, 'resolution': 380,
                'dropout_rate': 0.4
            },
        }
        
        if variant not in configs:
            raise ValueError(f"Unknown EfficientNet variant: {variant}")
            
        config = configs[variant]
        width_mult = config['width_mult']
        depth_mult = config['depth_mult']
        dropout_rate = config['dropout_rate']
        
        # Build network architecture
        self._build_network(width_mult, depth_mult, dropout_rate)
        
        # Feature channels for FPN
        self.feature_channels = [
            self._make_divisible(40 * width_mult),   # Stage 3
            self._make_divisible(112 * width_mult),  # Stage 5  
            self._make_divisible(320 * width_mult)   # Stage 7
        ]
    
    def _make_divisible(self, value: float, divisor: int = 8) -> int:
        """Make channel number divisible by divisor."""
        new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
        if new_value < 0.9 * value:
            new_value += divisor
        return int(new_value)
    
    def _build_network(self, width_mult: float, depth_mult: float, dropout_rate: float):
        """Build EfficientNet architecture."""
        
        # Stem convolution
        self.stem = ConvBNAct(3, self._make_divisible(32 * width_mult), 
                             kernel_size=3, stride=2)
        
        # MBConv blocks configuration (in_ch, out_ch, kernel, stride, expand_ratio, se_ratio, repeats)
        mbconv_configs = [
            (32, 16, 3, 1, 1, 0.25, 1),   # Stage 1
            (16, 24, 3, 2, 6, 0.25, 2),   # Stage 2  
            (24, 40, 5, 2, 6, 0.25, 2),   # Stage 3
            (40, 80, 3, 2, 6, 0.25, 3),   # Stage 4
            (80, 112, 5, 1, 6, 0.25, 3),  # Stage 5
            (112, 192, 5, 2, 6, 0.25, 4), # Stage 6
            (192, 320, 3, 1, 6, 0.25, 1)  # Stage 7
        ]
        
        # Build MBConv stages
        self.stages = []
        stage_idx = 0
        
        for in_ch, out_ch, kernel, stride, expand_ratio, se_ratio, repeats in mbconv_configs:
            # Apply width and depth multipliers
            in_channels = self._make_divisible(in_ch * width_mult)
            out_channels = self._make_divisible(out_ch * width_mult)
            num_repeats = max(1, round(repeats * depth_mult))
            
            # Build stage blocks
            stage_blocks = []
            for i in range(num_repeats):
                block_stride = stride if i == 0 else 1
                block_in_ch = in_channels if i == 0 else out_channels
                
                block = MBConvBlock(
                    block_in_ch, out_channels,
                    kernel_size=kernel,
                    stride=block_stride,
                    expand_ratio=expand_ratio,
                    se_ratio=se_ratio,
                    drop_rate=dropout_rate * stage_idx / 8  # Progressive dropout
                )
                stage_blocks.append(block)
            
            self.stages.append(nn.Sequential(*stage_blocks))
            stage_idx += 1
        
        # Head (for classification, not used in detection)
        if not self.features_only:
            self.head_conv = ConvBNAct(self._make_divisible(320 * width_mult), 
                                      self._make_divisible(1280 * width_mult),
                                      kernel_size=1)
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.dropout = nn.Dropout(dropout_rate)
            self.classifier = nn.Linear(self._make_divisible(1280 * width_mult), 1000)
    
    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass of EfficientNet."""
        # Stem
        x = self.stem(x)
        
        # Extract features from different stages
        features = []
        
        for i, stage in enumerate(self.stages):
            x = stage(x)
            
            # Collect features for FPN (stages 3, 5, 7)
            if self.features_only and i in [2, 4, 6]:
                features.append(x)
        
        if self.features_only:
            return features
        else:
            # Classification head
            x = self.head_conv(x)
            x = self.avgpool(x)
            x = x.reshape(x.shape[0], -1)  # Flatten
            x = self.dropout(x)
            x = self.classifier(x)
            return x


class ResNetBackbone(Module):
    """
    ResNet backbone for object detection.
    
    Residual networks with skip connections for stable training.
    """
    
    def __init__(
        self,
        depth: int = 50,
        features_only: bool = False,
        pretrained: bool = False
    ):
        """
        Initialize ResNet backbone.
        
        Args:
            depth: ResNet depth (18, 34, 50, 101, 152)
            features_only: Return intermediate features for FPN
            pretrained: Load pre-trained ImageNet weights (not implemented)
        """
        super().__init__()
        
        self.depth = depth
        self.features_only = features_only
        
        # ResNet configurations
        if depth == 18:
            layers = [2, 2, 2, 2]
            block = 'basic'
        elif depth == 34:
            layers = [3, 4, 6, 3] 
            block = 'basic'
        elif depth == 50:
            layers = [3, 4, 6, 3]
            block = 'bottleneck'
        elif depth == 101:
            layers = [3, 4, 23, 3]
            block = 'bottleneck'
        else:
            raise ValueError(f"Unsupported ResNet depth: {depth}")
        
        self._build_network(layers, block)
        
        # Feature channels for FPN
        if block == 'basic':
            self.feature_channels = [128, 256, 512]
        else:  # bottleneck
            self.feature_channels = [512, 1024, 2048]
    
    def _build_network(self, layers: List[int], block_type: str):
        """Build ResNet architecture."""
        # Placeholder implementation - would need full ResNet blocks
        # This is simplified for demonstration
        
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Build residual stages (simplified)
        self.stages = []
        in_channels = 64
        
        for i, num_layers in enumerate(layers):
            out_channels = 64 * (2 ** i)
            stride = 1 if i == 0 else 2
            
            # Simplified stage (would need proper ResNet blocks)
            stage = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                nn.BatchNorm(out_channels),
                nn.ReLU()
            )
            
            self.stages.append(stage)
            in_channels = out_channels
    
    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass of ResNet."""
        # Stem
        x = self.stem(x)
        
        # Extract features from stages
        features = []
        
        for i, stage in enumerate(self.stages):
            x = stage(x)
            
            # Collect features for FPN (last 3 stages)
            if self.features_only and i >= len(self.stages) - 3:
                features.append(x)
        
        if self.features_only:
            return features
        else:
            # Global average pooling and classification
            x = mx.mean(x, axis=(1, 2))  # Global average pooling
            return x


# Utility functions for backbones
def create_backbone(name: str, **kwargs) -> Module:
    """
    Create backbone network by name.
    
    Args:
        name: Backbone name ('efficientnet_b0', 'resnet50', etc.)
        **kwargs: Additional arguments
        
    Returns:
        Backbone network module
    """
    if name.startswith('efficientnet'):
        return EfficientNetBackbone(variant=name, **kwargs)
    elif name.startswith('resnet'):
        depth = int(name.replace('resnet', ''))
        return ResNetBackbone(depth=depth, **kwargs)
    else:
        raise ValueError(f"Unknown backbone: {name}")


@mx.compile  # JIT compile for performance
def _backbone_forward(backbone: Module, x: mx.array) -> mx.array:
    """JIT-compiled backbone forward pass."""
    return backbone(x)