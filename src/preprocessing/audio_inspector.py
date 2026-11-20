import soundfile as sf
import numpy as np
file_path = "data/sample.wav"
waveform, sample_rate = sf.read(file_path)

print("Waveform shape:", waveform.shape)
print("Sample rate:", sample_rate)

duration = waveform.shape[0] / sample_rate
print("Duration (seconds):", duration)

if waveform.ndim == 1:
    channels = 1
else:
    channels = waveform.shape[1]

print("Number of channels:", channels)

print(waveform.dtype)
print("Min value:", np.min(waveform))
print("Max value:", np.max(waveform))