import torch

from src.models.log_mel_resnet import LogMelResNetEncoder

model = LogMelResNetEncoder(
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
assert torch.isfinite(features).all()

print("Log-Mel ResNet-18 test passed!")