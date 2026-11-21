import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

def convert_to_mono(waveform):
    if waveform.ndim == 1:
        return waveform
    else:
        return np.mean(waveform, axis=1)

def resample_audio(waveform, original_sr, target_sr):
    if original_sr == target_sr:
        return waveform
    else:
        gcd = np.gcd(original_sr, target_sr)
        up = target_sr // gcd
        down = original_sr // gcd
        resampled_waveform = resample_poly(waveform, up, down, axis=0)
        return resampled_waveform

def normalize_audio(waveform):
    max_val = np.max(np.abs(waveform))
    if max_val > 0:
        return waveform / max_val
    else:
        return waveform

if __name__ == "__main__":
    file_path = "data/sample.wav"
    waveform, sample_rate = sf.read(file_path)

    mono_waveform = convert_to_mono(waveform)

    print("Original shape:", waveform.shape)
    print("Mono shape:", mono_waveform.shape)

    print("Original sample rate:", sample_rate)
    print("Mono sample rate:", sample_rate)


    target_sample_rate = 16000
    resampled_waveform = resample_audio(
        mono_waveform, 
        sample_rate, 
        target_sample_rate
    )

    print("Resampled shape:", resampled_waveform.shape)
    print("Resampled sample rate:", target_sample_rate)

    resampled_duration = resampled_waveform.shape[0] / target_sample_rate
    print("Resampled duration (seconds):", resampled_duration)

    normalized_waveform = normalize_audio(resampled_waveform)
    print("Normalized waveform min value:", np.min(normalized_waveform))
    print("Normalized waveform max value:", np.max(normalized_waveform))

    final_waveform = normalized_waveform.astype(np.float32)
    print("Converted waveform dtype:", final_waveform.dtype)
    print("Converted waveform min value:", np.min(final_waveform))
    print("Converted waveform max value:", np.max(final_waveform))
    print("Final waveform shape:", final_waveform.shape)
