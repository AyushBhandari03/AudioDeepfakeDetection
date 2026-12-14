
import torch
import torch.nn as nn


class GASNetBranchPooling(nn.Module):
    # [B, T, 256] -> [B, 256]

    def __init__(self, feature_dim=256):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, features, mask=None):
        if features.ndim != 3:
            raise ValueError(
                "Expected [batch, time, features]"
            )

        if features.shape[-1] != (
            self.attention[0].in_features
        ):
            raise ValueError(
                "Unexpected feature dimension"
            )

        scores = self.attention(features).squeeze(-1)

        if mask is not None:
            if mask.shape != scores.shape:
                raise ValueError(
                    "Mask must have shape [B, T]"
                )

            mask = mask.to(
                device=scores.device,
                dtype=torch.bool
            )

            if not mask.any(dim=1).all():
                raise ValueError(
                    "Every sample needs a valid frame"
                )

            scores = scores.masked_fill(
                ~mask,
                torch.finfo(scores.dtype).min
            )

        weights = torch.softmax(
            scores,
            dim=1
        )

        pooled = torch.sum(
            features * weights.unsqueeze(-1),
            dim=1
        )

        return pooled
