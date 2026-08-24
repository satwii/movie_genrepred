from __future__ import annotations


def _torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for CineSense models.") from exc
    return torch, nn


try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = object


if torch is not None:
    class Projection(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, dropout: float):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, output_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            return self.net(x)


    class SingleModalityMLP(nn.Module):
        def __init__(self, input_dim: int, num_labels: int, projection_dim: int = 256, hidden_dim: int = 128, dropout: float = 0.3):
            super().__init__()
            self.encoder = Projection(input_dim, projection_dim, dropout)
            self.classifier = nn.Sequential(
                nn.Linear(projection_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
            )

        def forward(self, image, text):
            x = text if text is not None else image
            return self.classifier(self.encoder(x))


    class ConcatFusion(nn.Module):
        def __init__(self, image_dim: int, text_dim: int, num_labels: int, projection_dim: int = 256, hidden_dim: int = 128, dropout: float = 0.3):
            super().__init__()
            self.image_projection = Projection(image_dim, projection_dim, dropout)
            self.text_projection = Projection(text_dim, projection_dim, dropout)
            self.classifier = nn.Sequential(
                nn.Linear(projection_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
            )

        def forward(self, image, text):
            visual = self.image_projection(image)
            semantic = self.text_projection(text)
            return self.classifier(torch.cat([visual, semantic], dim=1))


    class GatedFusion(nn.Module):
        def __init__(self, image_dim: int, text_dim: int, num_labels: int, projection_dim: int = 256, hidden_dim: int = 128, dropout: float = 0.3):
            super().__init__()
            self.image_projection = Projection(image_dim, projection_dim, dropout)
            self.text_projection = Projection(text_dim, projection_dim, dropout)
            self.gate = nn.Linear(projection_dim * 2, projection_dim)
            self.classifier = nn.Sequential(
                nn.Linear(projection_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_labels),
            )
            self.last_gate = None

        def forward(self, image, text, return_gate: bool = False):
            visual = self.image_projection(image)
            semantic = self.text_projection(text)
            gate = torch.sigmoid(self.gate(torch.cat([visual, semantic], dim=1)))
            fused = gate * visual + (1.0 - gate) * semantic
            logits = self.classifier(fused)
            if return_gate:
                return logits, gate
            self.last_gate = gate.detach()
            return logits
else:
    class SingleModalityMLP:
        pass

    class ConcatFusion:
        pass

    class GatedFusion:
        pass


def build_model(
    architecture: str,
    image_dim: int,
    text_dim: int,
    num_labels: int,
    projection_dim: int = 256,
    hidden_dim: int = 128,
    dropout: float = 0.3,
):
    _torch()
    kwargs = dict(num_labels=num_labels, projection_dim=projection_dim, hidden_dim=hidden_dim, dropout=dropout)
    if architecture == "text":
        return SingleModalityMLP(text_dim, **kwargs)
    if architecture == "image":
        return SingleModalityMLP(image_dim, **kwargs)
    if architecture == "concat":
        return ConcatFusion(image_dim, text_dim, **kwargs)
    if architecture == "gated":
        return GatedFusion(image_dim, text_dim, **kwargs)
    raise ValueError(f"Unknown architecture: {architecture}")

