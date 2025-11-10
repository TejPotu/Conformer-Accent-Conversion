import torch
import torch.nn as nn
import torch.nn.functional as F


# Loss Function (Cross Entropy for Accent Classification)
def accent_classification_loss(accent_pred, accent_labels):
    """
    Computes the accent classification loss (Cross Entropy Loss).
    """
    return F.cross_entropy(accent_pred, accent_labels)


def accent_modeling_loss(Yaug_mel, Ytarget_hat, Yaux_hat, target_accent_mask):
    """
    Computes the L1 loss for accent modeling.

    Args:
        Yaug_mel (torch.Tensor): Augmented Mel-Spectrogram (Ground Truth), shape (batch, time, freq)
        Ytarget_hat (torch.Tensor): Predicted Target Accent Spectrogram, shape (batch, time, freq)
        Yaux_hat (torch.Tensor): Predicted Auxiliary Spectrogram, shape (batch, time, freq)
        target_accent_mask (torch.Tensor): Binary mask (1 for target-accent data, 0 otherwise), shape (batch,)

    Returns:
        torch.Tensor: Total accent modeling loss (scalar)
    """
    
    # Compute L1 loss for target-accent data
    target_loss = F.l1_loss(Ytarget_hat, Yaug_mel, reduction='none')  # (batch, time, freq)
    target_loss = target_loss.mean(dim=(1, 2))  # Reduce across time and frequency
    target_loss = (target_loss * target_accent_mask).mean()  # Apply mask & average over batch

    # Compute L1 loss for all data
    aux_loss = F.l1_loss(Yaux_hat, Yaug_mel, reduction='mean')  # Full batch average loss

    # Final loss
    L_accent = target_loss + aux_loss
    return L_accent