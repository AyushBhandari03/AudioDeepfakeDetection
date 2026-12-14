import torch
from src.models.log_mel_extractor import LogMelExtractor

extractor = LogMelExtractor(
    sample_rate=16000,
    n_mels=80
)

waveforms = torch.randn(2, 64000)

with torch.no_grad():
    log_mel = extractor(waveforms)

print("Input shape:", waveforms.shape)
print("Output shape:", log_mel.shape)
print("Output dtype:", log_mel.dtype)
print("Contains NaN or Inf:", not torch.isfinite(log_mel).all().item())

assert log_mel.shape == (2, 1, 80, 401)
assert torch.isfinite(log_mel).all()

print("Log-Mel extraction test passed!")