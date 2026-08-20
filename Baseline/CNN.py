import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(69)

class SensorEncoder(nn.Module):
    """
    1D-CNN encoder for inertial sensor data.
    Input: [batch, 9, 128]  (9 signals, 128 timesteps each)
    Output: [batch, 128]    (128-dim embedding)
    """

    def __init__(self, input_channels=9, output_dim=128):
        super().__init__()

        # BLOCK 1: Conv + BatchNorm + ReLU + Pool
        # Task: Conv1d with 9 input channels, 64 output channels, kernel size 5
        self.conv1 = nn.Conv1d(9, 64, 5)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)

        # BLOCK 2: Conv + BatchNorm + ReLU + Pool
        # Task: Conv1d with 64 input channels, 128 output channels, kernel size 5
        self.conv2 = nn.Conv1d(64, 128, 5)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)

        # BLOCK 3: Conv + BatchNorm + ReLU (no pool after this one)
        # Task: Conv1d with 128 input channels, 128 output channels, kernel size 5
        self.conv3 = nn.Conv1d(128, 128, 5)
        self.bn3 = nn.BatchNorm1d(128)
        
        # Global average pooling converts [batch, 128, T] -> [batch, 128, 1]
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        """
        x: [batch, 9, 128]
        Returns: [batch, 128]
        """

        # BLOCK 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # BLOCK 2: You write this (follow the same pattern as BLOCK 1)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # BLOCK 3: You write this (same pattern but NO pool after)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)

        # Global pool + squeeze to get [batch, 128]
        x = self.global_pool(x)
        x = x.squeeze(-1)

        return x


