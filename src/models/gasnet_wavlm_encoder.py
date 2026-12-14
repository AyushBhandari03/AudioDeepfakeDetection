
import torch
import torch.nn as nn

from transformers import WavLMModel


class WeightedLayerAggregation(nn.Module):
    def __init__(self, num_layers=24):
        super().__init__()

        self.layer_weights = nn.Parameter(
            torch.zeros(num_layers)
        )

    def forward(self, features):
        # [B, 24, T, 1024] -> [B, T, 1024]
        weights = torch.softmax(
            self.layer_weights, dim=0
        )

        return torch.einsum(
            "l,bltd->btd",
            weights,
            features
        )


class GASNetWavLMEncoder(nn.Module):
    MODEL_NAME = "microsoft/wavlm-large"

    def __init__(self, output_dim=256):
        super().__init__()

        self.backbone = WavLMModel.from_pretrained(
            self.MODEL_NAME
        )

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        self.backbone.eval()

        self.aggregation = WeightedLayerAggregation(
            num_layers=24
        )

        self.projection = nn.Sequential(
            nn.Linear(1024, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )

    def train(self, mode=True):
        super().train(mode)

        # backbone stays in eval
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract_layer_features(self, waveform):
        # [B, samples] -> [B, 24, T, 1024]
        outputs = self.backbone(
            input_values=waveform,
            output_hidden_states=True
        )

        # hidden_states = embedding output + 24 layers
        hidden_states = outputs.hidden_states

        if len(hidden_states) != 25:
            raise RuntimeError(
                "Expected 25 hidden states, got "
                f"{len(hidden_states)}"
            )

        layer_features = torch.stack(
            hidden_states[1:],
            dim=1
        )

        return layer_features

    def forward_from_features(self, layer_features):
        # train from cached features, skips wavlm
        aggregated = self.aggregation(
            layer_features
        )

        return self.projection(aggregated)

    def forward(self, waveform):
        features = self.extract_layer_features(
            waveform
        )

        return self.forward_from_features(features)
