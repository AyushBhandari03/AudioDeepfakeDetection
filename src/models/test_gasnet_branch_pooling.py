
import torch

from src.models.gasnet_branch_pooling import (
    GASNetBranchPooling
)


def main():
    torch.manual_seed(42)

    pool = GASNetBranchPooling(
        feature_dim=256
    )

    # fake logmel and lfcc outputs
    logmel_features = torch.randn(
        2, 199, 256,
        requires_grad=True
    )

    lfcc_features = torch.randn(
        2, 199, 256,
        requires_grad=True
    )

    logmel_embedding = pool(logmel_features)
    lfcc_embedding = pool(lfcc_features)

    assert logmel_embedding.shape == (2, 256)
    assert lfcc_embedding.shape == (2, 256)

    loss = (
        logmel_embedding.square().mean()
        + lfcc_embedding.square().mean()
    )

    loss.backward()

    assert logmel_features.grad is not None
    assert lfcc_features.grad is not None

    print(
        "Log-Mel embedding:",
        logmel_embedding.shape
    )

    print(
        "LFCC embedding:",
        lfcc_embedding.shape
    )

    print("Backward pass: PASSED")

    mask = torch.ones(
        2, 199,
        dtype=torch.bool
    )

    mask[:, -20:] = False

    masked_embedding = pool(
        logmel_features.detach(),
        mask=mask
    )

    assert masked_embedding.shape == (2, 256)
    assert torch.isfinite(masked_embedding).all()

    print(
        "Masked embedding:",
        masked_embedding.shape
    )

    print("Attention masking: PASSED")
    print(
        "\nGAS-Net branch pooling test passed!"
    )


if __name__ == "__main__":
    main()
