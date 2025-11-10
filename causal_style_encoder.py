
import torch
import torch.nn as nn

class CausalStyleEncoder(nn.Module):
    def __init__(self, in_channels=80, style_dim=256, kernel_sizes=[3, 3, 3], dilation=[1, 2, 4]):
        super(CausalStyleEncoder, self).__init__()
        layers = []
        current_channels = in_channels
        for i in range(len(kernel_sizes)):
            layers.append(nn.Conv1d(
                in_channels=current_channels,
                out_channels=style_dim,
                kernel_size=kernel_sizes[i],
                dilation=dilation[i],
                padding=(kernel_sizes[i] - 1) * dilation[i]
            ))
            layers.append(nn.ReLU())
            current_channels = style_dim
        self.causal_conv = nn.Sequential(*layers)

    def forward(self, mel):
        # mel: (B, T, mel_bins) → transpose to (B, mel_bins, T)
        x = mel.transpose(1, 2)
        x = self.causal_conv(x)  # (B, style_dim, T)
        x = x.transpose(1, 2)    # (B, T, style_dim)
        return x
