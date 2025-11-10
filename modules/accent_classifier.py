import torch
import torch.nn as nn
import torch.nn.functional as F
# from pytorch_revgrad import RevGrad


class GradientReversalLayer(torch.autograd.Function):
    """
    Implements Gradient Reversal Layer (GRL) for adversarial training.
    GRL inverts gradients during backpropagation.
    """
    @staticmethod
    def forward(ctx, x, alpha=1.0):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GRL(nn.Module):
    """
    A wrapper around the Gradient Reversal Layer (GRL).
    """
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalLayer.apply(x, self.alpha)


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, stride=1):
        super(ResidualBlock, self).__init__()
        # For causal convolutions, use padding = (kernel_size - 1) * dilation
        # Here, assuming dilation=1 for simplicity.
        padding = (kernel_size - 1)  
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.relu1 = nn.LeakyReLU()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, stride=1, padding=padding)
        self.relu2 = nn.LeakyReLU()
        self.downsample = None
        if stride > 1:
            self.downsample = nn.Conv1d(channels, channels, kernel_size=1, stride=stride)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv2(out)
        if self.downsample is not None:
            residual = self.downsample(residual)
        out += residual
        out = self.relu2(out)
        return out


class AccentClassifier(nn.Module):
    """
    Accent Classifier using a bidirectional LSTM and 4 convolutional residual blocks.
    The architecture is:
      - A bidirectional LSTM with hidden size 256 per direction (output dimension 512)
      - A projection layer from 512 to 256 channels
      - 4 residual conv blocks with channel size 256 and downsampling strides of 4, 2, 2, and 2
      - Global average pooling over time
      - A final linear layer to predict num_accents classes
    """
    def __init__(self, input_dim=256, num_accents=2):
        super(AccentClassifier, self).__init__()
        # Bidirectional LSTM: input_dim -> 256 per direction, so output dim = 512
        self.bi_lstm = nn.LSTM(input_size=input_dim, hidden_size=256, num_layers=1, batch_first=True, bidirectional=True)
        # Project LSTM output (512) to 256 channels
        self.proj = nn.Conv1d(512, 256, kernel_size=1)
        # 4 residual blocks with strides: 4, 2, 2, 2
        self.res_block1 = ResidualBlock(256, kernel_size=3, stride=4)
        self.res_block2 = ResidualBlock(256, kernel_size=3, stride=2)
        self.res_block3 = ResidualBlock(256, kernel_size=3, stride=2)
        self.res_block4 = ResidualBlock(256, kernel_size=3, stride=2)
        # Final classifier
        self.classifier = nn.Linear(256, num_accents)

    def forward(self, x):
        """
        x: Tensor of shape (B, T, D) (content representation per time step)
        Returns: logits of shape (B, num_accents)
        """
        # Pass through bidirectional LSTM; output shape: (B, T, 512)
        lstm_out, _ = self.bi_lstm(x)
        # Permute to (B, 512, T) for conv layers
        lstm_out = lstm_out.transpose(1, 2)
        # Project to 256 channels: (B, 256, T)
        
        print("LSTM output shape:", lstm_out.shape)
        
        proj_out = self.proj(lstm_out)
        
        print("Projection output shape:", proj_out.shape)
        
        # Pass through residual blocks sequentially
        out = self.res_block1(proj_out)  # downsample by 4
        out = self.res_block2(out)       # downsample by 2
        out = self.res_block3(out)       # downsample by 2
        out = self.res_block4(out)       # downsample by 2
        print("Residual block output shape:", out.shape)
        # Global average pooling over time dimension
        pooled = torch.mean(out, dim=2)  # (B, 256)
        # Final classification
        logits = self.classifier(pooled) # (B, num_accents)
        return logits


# Full Model: Content Encoder + GRL + Accent Classifier (Adversarial)
class AdversarialAccentModel(nn.Module):
    def __init__(self, output_dim=256, num_accents=2, grl_alpha=1.0):
        super(AdversarialAccentModel, self).__init__()
        self.grl = GRL(alpha=grl_alpha)  # Now using the local GRL class
        self.accent_classifier = AccentClassifier(input_dim=output_dim, num_accents=num_accents)

    def forward(self, x):
        # x is expected to be of shape (B, T, D)
        # We perform time-average to get utterance-level representation
        x_avg = x.mean(dim=1)  # (B, D)
        x_rev = self.grl(x_avg)
        logits = self.accent_classifier(x_rev.unsqueeze(1))  # AccentClassifier expects (B, T, D), here T=1
        return logits.squeeze(1)

if __name__ == '__main__':
    # Test the AccentClassifier and AdversarialAccentModel
    batch_size = 16
    seq_len = 100
    input_dim = 512
    # Create dummy input for AccentClassifier: (B, T, D)
    dummy_input = torch.randn(batch_size, seq_len, input_dim)

    classifier = AccentClassifier(input_dim=input_dim, num_accents=2)
    logits = classifier(dummy_input)
    print('AccentClassifier output shape:', logits.shape)  # Expected: (B, 2)

    adv_classifier = AdversarialAccentModel(output_dim=input_dim, num_accents=2, grl_alpha=1.0)
    adv_logits = adv_classifier(dummy_input)
    print('AdversarialAccentModel output shape:', adv_logits.shape)  # Expected: (B, 2)


# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class GradientReversalLayer(torch.autograd.Function):
#     """
#     Implements Gradient Reversal Layer (GRL) for adversarial training.
#     GRL inverts gradients during backpropagation.
#     """

#     @staticmethod
#     def forward(ctx, x, alpha=1.0):
#         ctx.alpha = alpha
#         return x.clone()

#     @staticmethod
#     def backward(ctx, grad_output):
#         return grad_output.neg() * ctx.alpha, None

# class GRL(nn.Module):
#     """
#     A wrapper around the Gradient Reversal Layer (GRL).
#     """
#     def __init__(self, alpha=1.0):
#         super().__init__()
#         self.alpha = alpha

#     def forward(self, x):
#         return GradientReversalLayer.apply(x, self.alpha)

# class AccentClassifier(nn.Module):
#     """
#     Accent Classifier predicts the accent from content representation.
#     """
#     def __init__(self, input_dim=256, num_accents=5):
#         super().__init__()
#         self.model = nn.Sequential(
#             nn.Linear(input_dim, 128),
#             nn.ReLU(),
#             nn.Linear(128, num_accents)  # Output num_accents classes
#         )

#     def forward(self, x):
#         return self.model(x)


# # Full Model: Content Encoder + GRL + Accent Classifier
# class AdversarialAccentModel(nn.Module):
#     def __init__(self, output_dim=256, num_accents=5, grl_alpha=1.0):
#         super().__init__()
#         self.grl = GRL(alpha=grl_alpha)
#         self.accent_classifier = AccentClassifier(output_dim, num_accents)

#     def forward(self, x):
#         x_avg = x.mean(dim=1)
#         reversed_features = self.grl(x_avg)  # Reverse gradients for adversarial learning
#         accent_pred = self.accent_classifier(reversed_features)  # Predict accent
#         return accent_pred
