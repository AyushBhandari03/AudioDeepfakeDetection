
import torch

from transformers import WavLMConfig

from src.models.gasnet_wavlm_encoder import (
    WeightedLayerAggregation
)


def main():
    config = WavLMConfig(
        hidden_size=1024,
        num_hidden_layers=24
    )

    assert config.hidden_size == 1024
    assert config.num_hidden_layers == 24

    # fake 24 layers, 10 frames
    features = torch.randn(
        2, 24, 10, 1024
    )

    aggregation = WeightedLayerAggregation(
        num_layers=24
    )

    output = aggregation(features)

    assert output.shape == (2, 10, 1024)
    assert torch.isfinite(output).all()

    weights = torch.softmax(
        aggregation.layer_weights, dim=0
    )

    assert torch.allclose(
        weights.sum(),
        torch.tensor(1.0)
    )

    print("Transformer layers:", 24)
    print("Hidden dimension:", 1024)
    print("Aggregation output:", output.shape)
    print("Aggregation weights:", weights.shape)
    print("Configuration test passed!")


if __name__ == "__main__":
    main()
