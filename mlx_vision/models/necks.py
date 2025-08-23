# Copyright © 2024 MLX Vision Contributors

"""
Feature Pyramid Networks (Necks)

Multi-scale feature fusion networks for object detection:
- Feature Pyramid Network (FPN) for top-down feature propagation
- Path Aggregation Network (PANet) for bidirectional feature flow
- Optimized for MLX with efficient memory usage and Metal acceleration
"""

from typing import List, Optional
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
        activation: str = 'relu'
    ):
        super().__init__()
        
        if padding is None:
            padding = kernel_size // 2
            
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )
        self.bn = nn.BatchNorm(out_channels)
        
        if activation == 'relu':
            self.act = nn.ReLU()
        elif activation == 'swish' or activation == 'silu':
            self.act = nn.SiLU()
        else:
            self.act = nn.Identity()
    
    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class FeaturePyramidNetwork(Module):
    """
    Feature Pyramid Network (FPN) for multi-scale feature fusion.
    
    Builds a feature pyramid with laterally connected feature maps
    from a backbone network. Enables detection at multiple scales.
    
    Paper: "Feature Pyramid Networks for Object Detection"
    
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.models as models
        >>> 
        >>> # Backbone features from different stages
        >>> features = [
        ...     mx.random.normal((1, 32, 32, 256)),  # C3
        ...     mx.random.normal((1, 16, 16, 512)),  # C4  
        ...     mx.random.normal((1, 8, 8, 1024))    # C5
        ... ]
        >>> 
        >>> fpn = models.FeaturePyramidNetwork([256, 512, 1024], out_channels=256)
        >>> pyramid_features = fpn(features)
        >>> print([f.shape for f in pyramid_features])
    """
    
    def __init__(
        self,
        in_channels: List[int],
        out_channels: int = 256,
        num_outs: Optional[int] = None,
        start_level: int = 0,
        end_level: int = -1,
        add_extra_convs: bool = False,
        relu_before_extra_convs: bool = False,
        no_norm_on_lateral: bool = False,
        activation: str = 'relu'
    ):
        """
        Initialize FPN.
        
        Args:
            in_channels: Input channels for each backbone level
            out_channels: Output channels for all FPN levels
            num_outs: Number of output feature levels
            start_level: Start level of backbone features to use
            end_level: End level of backbone features to use
            add_extra_convs: Add extra convolution layers for more levels
            relu_before_extra_convs: Apply ReLU before extra convolutions
            no_norm_on_lateral: Don't use normalization on lateral connections
            activation: Activation function to use
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.start_level = start_level
        self.end_level = end_level if end_level != -1 else self.num_ins
        self.add_extra_convs = add_extra_convs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        
        if num_outs is None:
            self.num_outs = self.end_level - self.start_level
        else:
            self.num_outs = num_outs
            
        # Lateral convolutions (reduce channel dimension)
        self.lateral_convs = []
        for i in range(self.start_level, self.end_level):
            if no_norm_on_lateral:
                lateral_conv = nn.Conv2d(in_channels[i], out_channels, kernel_size=1)
            else:
                lateral_conv = ConvBNAct(
                    in_channels[i], out_channels, 
                    kernel_size=1, activation=activation
                )
            self.lateral_convs.append(lateral_conv)
        
        # FPN convolutions (smooth upsampled features)
        self.fpn_convs = []
        for _ in range(self.start_level, self.end_level):
            fpn_conv = ConvBNAct(
                out_channels, out_channels,
                kernel_size=3, activation=activation
            )
            self.fpn_convs.append(fpn_conv)
        
        # Extra convolutions for additional levels
        if self.add_extra_convs:
            self.extra_convs = []
            extra_in_channels = in_channels[-1] if self.relu_before_extra_convs else out_channels
            
            for i in range(self.num_outs - len(self.lateral_convs)):
                if i == 0 and self.relu_before_extra_convs:
                    extra_conv = ConvBNAct(
                        extra_in_channels, out_channels,
                        kernel_size=3, stride=2, activation=activation
                    )
                else:
                    extra_conv = ConvBNAct(
                        out_channels, out_channels,
                        kernel_size=3, stride=2, activation=activation
                    )
                self.extra_convs.append(extra_conv)
    
    def __call__(self, inputs: List[mx.array]) -> List[mx.array]:
        """
        Forward pass of FPN.
        
        Args:
            inputs: List of backbone feature maps
            
        Returns:
            List of FPN feature maps
        """
        assert len(inputs) == len(self.in_channels)
        
        # Build lateral connections
        laterals = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            laterals.append(lateral_conv(inputs[i + self.start_level]))
        
        # Build top-down path
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            # Upsample higher level features
            upsampled = self._upsample(laterals[i], laterals[i - 1].shape[1:3])
            laterals[i - 1] = laterals[i - 1] + upsampled
        
        # Build outputs
        outs = []
        for i in range(used_backbone_levels):
            outs.append(self.fpn_convs[i](laterals[i]))
        
        # Add extra levels
        if self.add_extra_convs:
            if self.relu_before_extra_convs:
                # Use original backbone features for first extra level
                source = inputs[-1]
            else:
                # Use FPN features for first extra level
                source = outs[-1]
            
            for i, extra_conv in enumerate(self.extra_convs):
                if i == 0:
                    outs.append(extra_conv(source))
                else:
                    outs.append(extra_conv(outs[-1]))
        
        return outs
    
    def _upsample(self, x: mx.array, target_size: tuple) -> mx.array:
        """Upsample feature map to target size."""
        # Simple bilinear upsampling (MLX doesn't have native interpolate yet)
        # This is a simplified version - in practice would need proper interpolation
        target_h, target_w = target_size
        _, current_h, current_w, _ = x.shape
        
        if current_h == target_h and current_w == target_w:
            return x
            
        # For now, use simple repeat-based upsampling
        # In production, would implement proper bilinear interpolation
        scale_h = target_h // current_h
        scale_w = target_w // current_w
        
        # Repeat along spatial dimensions
        x = mx.repeat(x, scale_h, axis=1)
        x = mx.repeat(x, scale_w, axis=2)
        
        # Crop to exact target size if needed
        if x.shape[1] > target_h:
            x = x[:, :target_h, :, :]
        if x.shape[2] > target_w:
            x = x[:, :, :target_w, :]
            
        return x


class PathAggregationNetwork(Module):
    """
    Path Aggregation Network (PANet) for enhanced feature fusion.
    
    Extends FPN with additional bottom-up path aggregation to
    shorten information path between low and high level features.
    
    Paper: "Path Aggregation Network for Instance Segmentation"
    
    Example:
        >>> import mlx.core as mx
        >>> import mlx_vision.models as models
        >>> 
        >>> features = [
        ...     mx.random.normal((1, 32, 32, 256)),
        ...     mx.random.normal((1, 16, 16, 512)), 
        ...     mx.random.normal((1, 8, 8, 1024))
        ... ]
        >>> 
        >>> panet = models.PathAggregationNetwork([256, 512, 1024])
        >>> enhanced_features = panet(features)
    """
    
    def __init__(
        self,
        in_channels: List[int],
        out_channels: int = 256,
        num_outs: Optional[int] = None,
        start_level: int = 0,
        end_level: int = -1,
        add_extra_convs: bool = False,
        activation: str = 'relu'
    ):
        """
        Initialize PANet.
        
        Args:
            in_channels: Input channels for each backbone level
            out_channels: Output channels for all levels
            num_outs: Number of output feature levels
            start_level: Start level of backbone features
            end_level: End level of backbone features
            add_extra_convs: Add extra convolution layers
            activation: Activation function
        """
        super().__init__()
        
        # Build FPN first
        self.fpn = FeaturePyramidNetwork(
            in_channels=in_channels,
            out_channels=out_channels,
            num_outs=num_outs,
            start_level=start_level,
            end_level=end_level,
            add_extra_convs=add_extra_convs,
            activation=activation
        )
        
        self.out_channels = out_channels
        self.num_outs = self.fpn.num_outs
        
        # Bottom-up path aggregation convolutions
        self.pafpn_convs = []
        for _ in range(self.num_outs - 1):  # No conv for highest level
            pafpn_conv = ConvBNAct(
                out_channels, out_channels,
                kernel_size=3, activation=activation
            )
            self.pafpn_convs.append(pafpn_conv)
    
    def __call__(self, inputs: List[mx.array]) -> List[mx.array]:
        """
        Forward pass of PANet.
        
        Args:
            inputs: List of backbone feature maps
            
        Returns:
            List of enhanced feature maps
        """
        # Get FPN features
        fpn_outs = self.fpn(inputs)
        
        # Bottom-up path aggregation
        for i in range(len(fpn_outs) - 1):
            # Downsample and add
            downsampled = self._downsample(fpn_outs[i])
            fpn_outs[i + 1] = fpn_outs[i + 1] + downsampled
            fpn_outs[i + 1] = self.pafpn_convs[i](fpn_outs[i + 1])
        
        return fpn_outs
    
    def _downsample(self, x: mx.array) -> mx.array:
        """Downsample feature map by 2x."""
        # Simple max pooling downsampling
        return mx.max_pool2d(x, kernel_size=3, stride=2, padding=1)


class BiFPN(Module):
    """
    Bidirectional Feature Pyramid Network (BiFPN).
    
    Efficiently fuses multi-scale features with learnable weights
    and bidirectional cross-scale connections.
    
    Paper: "EfficientDet: Scalable and Efficient Object Detection"
    """
    
    def __init__(
        self,
        in_channels: List[int],
        out_channels: int = 256,
        num_outs: int = 5,
        stack: int = 1,
        epsilon: float = 1e-4
    ):
        """
        Initialize BiFPN.
        
        Args:
            in_channels: Input channels for each backbone level
            out_channels: Output channels for all levels
            num_outs: Number of output feature levels
            stack: Number of BiFPN layers to stack
            epsilon: Epsilon for numerical stability
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_outs = num_outs
        self.stack = stack
        self.epsilon = epsilon
        
        # Input projection layers to match channel dimensions
        self.input_convs = []
        for in_ch in in_channels:
            conv = ConvBNAct(in_ch, out_channels, kernel_size=1)
            self.input_convs.append(conv)
        
        # Weighted feature fusion
        # Each fusion point needs learnable weights
        self.w1 = mx.ones((num_outs - 1,))  # Top-down weights
        self.w2 = mx.ones((num_outs - 1,))  # Bottom-up weights
        
        # BiFPN blocks
        self.bifpn_blocks = []
        for _ in range(stack):
            block_convs = []
            for _ in range(2 * (num_outs - 1)):  # 2 paths, num_outs-1 connections each
                conv = ConvBNAct(out_channels, out_channels, kernel_size=3)
                block_convs.append(conv)
            self.bifpn_blocks.append(block_convs)
    
    def __call__(self, inputs: List[mx.array]) -> List[mx.array]:
        """
        Forward pass of BiFPN.
        
        Args:
            inputs: List of backbone feature maps
            
        Returns:
            List of fused feature maps
        """
        # Project input features to same channel dimension
        features = []
        for i, (x, conv) in enumerate(zip(inputs, self.input_convs)):
            features.append(conv(x))
        
        # Extend to required number of levels with extra convolutions
        while len(features) < self.num_outs:
            # Add downsampled version of last feature
            last_feat = features[-1]
            downsampled = mx.max_pool2d(last_feat, kernel_size=3, stride=2, padding=1)
            features.append(downsampled)
        
        # Apply BiFPN blocks
        for block_convs in self.bifpn_blocks:
            features = self._bifpn_forward(features, block_convs)
        
        return features
    
    def _bifpn_forward(self, features: List[mx.array], convs: List) -> List[mx.array]:
        """Single BiFPN block forward pass."""
        # This is a simplified version of BiFPN
        # Full implementation would include proper weighted fusion
        
        # Top-down path
        for i in range(len(features) - 2, -1, -1):
            upsampled = self._upsample(features[i + 1], features[i].shape[1:3])
            features[i] = convs[i](features[i] + upsampled)
        
        # Bottom-up path
        for i in range(1, len(features)):
            downsampled = self._downsample(features[i - 1])
            features[i] = convs[len(features) - 1 + i - 1](features[i] + downsampled)
        
        return features
    
    def _upsample(self, x: mx.array, target_size: tuple) -> mx.array:
        """Upsample feature map."""
        # Simplified upsampling - would use proper interpolation in practice
        target_h, target_w = target_size
        _, current_h, current_w, _ = x.shape
        
        if current_h == target_h and current_w == target_w:
            return x
            
        scale_h = target_h // current_h
        scale_w = target_w // current_w
        
        x = mx.repeat(x, scale_h, axis=1)
        x = mx.repeat(x, scale_w, axis=2)
        
        # Crop to exact size
        return x[:, :target_h, :target_w, :]
    
    def _downsample(self, x: mx.array) -> mx.array:
        """Downsample feature map."""
        return mx.max_pool2d(x, kernel_size=3, stride=2, padding=1)


# Utility functions for neck modules
def create_fpn_neck(
    backbone_channels: List[int],
    out_channels: int = 256,
    neck_type: str = 'fpn'
) -> Module:
    """
    Create FPN-style neck by type.
    
    Args:
        backbone_channels: Input channels from backbone
        out_channels: Output channels
        neck_type: Type of neck ('fpn', 'panet', 'bifpn')
        
    Returns:
        Neck module
    """
    if neck_type == 'fpn':
        return FeaturePyramidNetwork(backbone_channels, out_channels)
    elif neck_type == 'panet':
        return PathAggregationNetwork(backbone_channels, out_channels)
    elif neck_type == 'bifpn':
        return BiFPN(backbone_channels, out_channels)
    else:
        raise ValueError(f"Unknown neck type: {neck_type}")


@mx.compile  # JIT compile for performance
def _fpn_forward(fpn: Module, features: List[mx.array]) -> List[mx.array]:
    """JIT-compiled FPN forward pass."""
    return fpn(features)