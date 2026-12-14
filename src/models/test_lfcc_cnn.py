import torch

from src.models.lfcc_cnn import LFCCCNNEncoder

model = LFCCCNNEncoder(
    output_dim=256,
    target_frames=199
)

model.eval()

waveform = torch.randn(1, 64000)

with torch.no_grad():
    features = model(waveform)

print("Input shape:", waveform.shape)
print("Output shape:", features.shape)
print("Output dtype:", features.dtype)
print("Contains NaN or Inf:", not torch.isfinite(features).all().item())

assert features.shape == (1, 199, 256)
assert features.dtype == torch.float32
assert torch.isfinite(features).all()

print("LFCC CNN encoder test passed!")