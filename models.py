"""
Temporal Convolutional Network Models for Volume Expansion Prediction
Implements TCN and Transformer-based architectures for sequential prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class TemporalBlock(nn.Module):
    """
    Temporal Convolutional Block with residual connections
    """
    
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 dilation: int = 1,
                 dropout: float = 0.2):
        """
        Args:
            in_channels: Input channels
            out_channels: Output channels
            kernel_size: Convolution kernel size
            dilation: Dilation rate
            dropout: Dropout rate
        """
        super(TemporalBlock, self).__init__()
        
        # Causal padding: (kernel_size - 1) * dilation
        padding = (kernel_size - 1) * dilation
        
        # Two dilated convolutions
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation
        )
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Residual connection
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        
        # Weight initialization
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        nn.init.kaiming_normal_(self.conv1.weight)
        nn.init.kaiming_normal_(self.conv2.weight)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, in_channels, sequence_length]
        
        Returns:
            Output tensor [batch_size, out_channels, sequence_length]
        """
        residual = x
        
        # First convolution
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        # Second convolution
        out = self.conv2(out)
        out = self.bn2(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        # Causal padding removal
        if out.size(2) > x.size(2):
            out = out[:, :, :x.size(2)]
        
        # Residual connection
        if self.residual is not None:
            residual = self.residual(residual)
        
        out = out + residual
        
        return out


class TemporalConvolutionalNetwork(nn.Module):
    """
    Temporal Convolutional Network for volume expansion prediction
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 4,
                 kernel_size: int = 3,
                 dropout: float = 0.2,
                 output_dim: int = 1):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_layers: Number of TCN layers
            kernel_size: Convolution kernel size
            dropout: Dropout rate
            output_dim: Output dimension (volume)
        """
        super(TemporalConvolutionalNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Temporal blocks with exponentially increasing dilation
        self.temporal_blocks = nn.ModuleList()
        for i in range(num_layers):
            dilation = 2 ** i
            in_channels = hidden_dim if i == 0 else hidden_dim
            self.temporal_blocks.append(
                TemporalBlock(
                    in_channels, hidden_dim, kernel_size, dilation, dropout
                )
            )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, sequence_length, input_dim]
        
        Returns:
            Volume predictions [batch_size, sequence_length, output_dim]
        """
        batch_size, seq_len, input_dim = x.size()
        
        # Project input
        x = self.input_proj(x)  # [batch_size, seq_len, hidden_dim]
        
        # Transpose for convolution: [batch_size, hidden_dim, seq_len]
        x = x.transpose(1, 2)
        
        # Temporal convolutions
        for block in self.temporal_blocks:
            x = block(x)
        
        # Transpose back: [batch_size, seq_len, hidden_dim]
        x = x.transpose(1, 2)
        
        # Output projection
        output = self.output_proj(x)  # [batch_size, seq_len, output_dim]
        
        return output


class TransformerVolumePredictor(nn.Module):
    """
    Transformer-based volume expansion predictor
    Alternative architecture using attention mechanisms
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int = 128,
                 num_layers: int = 4,
                 num_heads: int = 8,
                 dropout: float = 0.2,
                 output_dim: int = 1):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            output_dim: Output dimension
        """
        super(TransformerVolumePredictor, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, sequence_length, input_dim]
        
        Returns:
            Volume predictions [batch_size, sequence_length, output_dim]
        """
        # Project input
        x = self.input_proj(x)  # [batch_size, seq_len, hidden_dim]
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoding
        x = self.transformer(x)  # [batch_size, seq_len, hidden_dim]
        
        # Output projection
        output = self.output_proj(x)  # [batch_size, seq_len, output_dim]
        
        return output


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class VolumeExpansionPredictor(nn.Module):
    """
    Combined model with physics-informed constraints
    """
    
    def __init__(self,
                 base_model: nn.Module,
                 use_physics_constraints: bool = True):
        """
        Args:
            base_model: Base TCN or Transformer model
            use_physics_constraints: Apply physics-informed constraints
        """
        super(VolumeExpansionPredictor, self).__init__()
        
        self.base_model = base_model
        self.use_physics_constraints = use_physics_constraints
    
    def forward(self, x: torch.Tensor, base_volume: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with optional physics constraints
        
        Args:
            x: Input features [batch_size, seq_len, input_dim]
            base_volume: Base volume for constraint [batch_size, 1]
        
        Returns:
            Volume predictions [batch_size, seq_len, 1]
        """
        predictions = self.base_model(x)
        
        # Apply physics constraints: volume should be monotonically increasing
        # (or at least non-decreasing during lithiation)
        if self.use_physics_constraints and self.training:
            # Ensure monotonicity
            for i in range(1, predictions.size(1)):
                predictions[:, i, :] = torch.maximum(
                    predictions[:, i, :],
                    predictions[:, i-1, :]
                )
        
        return predictions
    
    def compute_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute loss with physics-informed regularization
        
        Args:
            predictions: Model predictions [batch_size, seq_len, 1]
            targets: Ground truth volumes [batch_size, seq_len]
        
        Returns:
            Combined loss
        """
        # MSE loss
        mse_loss = F.mse_loss(predictions.squeeze(-1), targets)
        
        # Physics regularization: smoothness constraint
        if self.use_physics_constraints:
            # Penalize large second derivatives (smooth expansion)
            diff1 = predictions[:, 1:, :] - predictions[:, :-1, :]
            diff2 = diff1[:, 1:, :] - diff1[:, :-1, :]
            smoothness_loss = torch.mean(diff2 ** 2)
            
            return mse_loss + 0.1 * smoothness_loss
        
        return mse_loss

