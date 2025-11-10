import torch
import torch.nn as nn
from .causal_convs import CausalConv1D


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(ResidualBlock1D, self).__init__()
        self.conv1 = CausalConv1D(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=None)
        self.act1 = nn.LeakyReLU(0.1)
        self.conv2 = CausalConv1D(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=None)
        self.act2 = nn.LeakyReLU(0.1)

        self.residual_connection = (
            nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x):
        residual = self.residual_connection(x)
        out = self.conv1(x)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.act2(out)
        return out + residual


class AuxiliaryEncoder(nn.Module):
    def __init__(self, in_channels=80, hidden_sizes=[128, 128, 128, 16], kernel_size=3):
        super(AuxiliaryEncoder, self).__init__()
        layers = []
        current_channels = in_channels
        for h in hidden_sizes:
            layers.append(ResidualBlock1D(current_channels, h, kernel_size))
            current_channels = h
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x)