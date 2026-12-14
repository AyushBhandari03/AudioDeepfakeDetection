import torch

from src.models.lfcc_extractor import LFCCExtractor

extractor = LFCCExtractor(
    sample_rate=16000,
    n_lfcc=20
)

waveforms = torch.randn(2, 64000)

with torch.no_grad():
    features = extractor(waveforms)

print("Input shape:", waveforms.shape)
print("Output shape:", features.shape)
print("Output dtype:", features.dtype)
print("Contains NaN or Inf:", not torch.isfinite(features).all().item())

assert features.shape == (2, 3, 20, 401)
assert features.dtype == torch.float32
assert torch.isfinite(features).all()

print("LFCC extraction test passed!")