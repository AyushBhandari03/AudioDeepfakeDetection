import torch
import torch.nn as nn


class WeightedLayerAggregation(nn.Module):
    def __init__(self, num_layers=13):
        super().__init__()

        # One learnable weight for each WavLM hidden state
        self.layer_weights = nn.Parameter(
            torch.zeros(num_layers)
        )

    def forward(self, hidden_states):
        # Convert weights into probabilities
        weights = torch.softmax(self.layer_weights, dim=0)

        # Stack hidden states: [13, B, T, 768]
        stacked = torch.stack(hidden_states, dim=0)

        # Weighted sum across all 13 layers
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

        # Pretrained speech feature extractor
        self.wavlm = WavLMModel.from_pretrained(model_name)

        # Freeze pretrained WavLM parameters
        for param in self.wavlm.parameters():
            param.requires_grad = False

        # Trainable feature aggregation
        self.aggregator = WeightedLayerAggregation(
            num_layers=self.wavlm.config.num_hidden_layers + 1
        )

        # Trainable projection into common feature space
        self.projection = WavLMFeatureProjection(
            input_dim=self.wavlm.config.hidden_size,
            output_dim=output_dim
        )

    def forward(self, waveform):
        # Keep frozen WavLM in evaluation mode
        self.wavlm.eval()

        # Extract hidden states without WavLM gradients
        with torch.no_grad():
            outputs = self.wavlm(
                input_values=waveform,
                output_hidden_states=True
            )

        # Combine the hidden states using learned weights
        features = self.aggregator(outputs.hidden_states)

        # Project to common GRRF-Net feature dimension
        features = self.projection(features)

        return features