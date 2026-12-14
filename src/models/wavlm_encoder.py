import torch
import torch.nn as nn


class WeightedLayerAggregation(nn.Module):
    def __init__(self, num_layers=13):
        super().__init__()

        self.layer_weights = nn.Parameter(
            torch.zeros(num_layers)
        )

    def forward(self, hidden_states):
        weights = torch.softmax(self.layer_weights, dim=0)

        # [13, B, T, 768]
        stacked = torch.stack(hidden_states, dim=0)

        aggregated = torch.einsum(
            "l,lbtd->btd",
            weights,
            stacked
        )

        return aggregated
class WavLMFeatureProjection(nn.Module):
    def __init__(self, input_dim=768, output_dim=256):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU()
        )

    def forward(self, features):
        return self.projection(features)

from transformers import WavLMModel


class WavLMEncoder(nn.Module):
    def __init__(
        self,
        model_name="microsoft/wavlm-base-plus",
        output_dim=256
    ):
        super().__init__()

        self.wavlm = WavLMModel.from_pretrained(model_name)

        # freeze wavlm
        for param in self.wavlm.parameters():
            param.requires_grad = False

        self.aggregator = WeightedLayerAggregation(
            num_layers=self.wavlm.config.num_hidden_layers + 1
        )

        self.projection = WavLMFeatureProjection(
            input_dim=self.wavlm.config.hidden_size,
            output_dim=output_dim
        )

    def forward(self, waveform):
        self.wavlm.eval()

        with torch.no_grad():
            outputs = self.wavlm(
                input_values=waveform,
                output_hidden_states=True
            )

        features = self.aggregator(outputs.hidden_states)

        features = self.projection(features)

        return features