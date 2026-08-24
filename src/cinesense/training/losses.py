from __future__ import annotations


def build_loss(name: str, gamma_positive: float = 0.0, gamma_negative: float = 4.0, clip: float = 0.05):
    try:
        import torch
        from torch import nn
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for training losses.") from exc

    if name == "bce":
        return nn.BCEWithLogitsLoss()

    class FocalLoss(nn.Module):
        def __init__(self, gamma: float = 2.0):
            super().__init__()
            self.gamma = gamma

        def forward(self, logits, targets):
            bce = functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            probabilities = torch.sigmoid(logits)
            pt = probabilities * targets + (1 - probabilities) * (1 - targets)
            return (((1 - pt) ** self.gamma) * bce).mean()

    class AsymmetricLoss(nn.Module):
        def forward(self, logits, targets):
            probabilities = torch.sigmoid(logits)
            positive = probabilities
            negative = 1.0 - probabilities
            if clip > 0:
                negative = (negative + clip).clamp(max=1.0)
            positive_loss = targets * torch.log(positive.clamp(min=1e-8))
            negative_loss = (1 - targets) * torch.log(negative.clamp(min=1e-8))
            pt = positive * targets + negative * (1 - targets)
            gamma = gamma_positive * targets + gamma_negative * (1 - targets)
            weight = torch.pow(1.0 - pt, gamma)
            return -(weight * (positive_loss + negative_loss)).mean()

    if name == "focal":
        return FocalLoss(gamma=2.0)
    if name == "asymmetric":
        return AsymmetricLoss()
    raise ValueError(f"Unknown loss: {name}")

