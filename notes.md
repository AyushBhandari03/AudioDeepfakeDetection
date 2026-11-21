## Module 1 — Task 1.1: Project Setup and GitHub

### Q1. What is the difference between Git and GitHub? Can Git work without GitHub?
**Answer:** Git is a distributed version control system that tracks changes in files and maintains project history. GitHub is a cloud-based platform for hosting Git repositories and collaborating with developers.

Yes, Git works independently of GitHub. Git commits are stored locally, and GitHub is only required when using it as a remote hosting service.

### Q2. Why do we use virtual environments in Python projects?
**Answer:** Virtual environments isolate project dependencies, allowing different projects to use different versions of the same library without conflicts.

For example, one project may require NumPy 1.x while another requires NumPy 2.x. Separate virtual environments allow both to work independently.

Virtual environments also simplify dependency management and improve reproducibility.

### Q3. Why might a Python ML project run on Windows but fail in Google Colab? How would you debug it?
**Answer:** A project may fail because of differences in operating systems, library versions, installed dependencies, file paths, available files, hardware or memory.

To debug:
1. Read the error traceback.
2. Check required packages and their versions.
3. Verify dataset and configuration file paths.
4. Check whether CPU/GPU selection is correct.
5. Check available memory and resources.
6. Fix the identified problem and rerun the affected code.

Using consistent dependencies, portable paths and modular code helps reduce these problems.

## Module 1 — Task 1.2: Audio Loading and Inspection

### Q1. What is the sampling rate of an audio signal, and what does a sampling rate of 16 kHz mean?

**Answer:**

Sampling rate is the number of audio samples recorded or processed per second.

A sampling rate of 16 kHz means that **16,000 samples are recorded per second per channel**.

For example, if we record 5 seconds of mono audio at 16 kHz:

Number of samples = Sampling Rate × Duration

= 16,000 × 5 = 80,000 samples

Sampling rate is important because pretrained speech models typically require audio at a specific sampling rate.

### Q2. Suppose an audio recording contains 96,000 samples at a sampling rate of 48,000 Hz. What is its duration, and how would you calculate it programmatically?

**Answer:**

The duration of an audio recording is calculated using:

Duration = Number of audio frames / Sampling Rate

= 96,000 / 48,000

= **2 seconds**

Python implementation:

```python
duration = waveform.shape[0] / sample_rate
print("Duration:", duration)
```

Here:
- `waveform.shape[0]` gives the number of audio frames.
- `sample_rate` gives the number of samples per second.
- Dividing them gives the duration in seconds.

For multichannel audio, the number of channels does not change the duration.

### Q3. Your pretrained speech model expects mono audio at 16 kHz, but the user uploads stereo audio recorded at 44.1 kHz. What problems could occur, and what preprocessing steps are necessary?

**Answer:**

Passing incompatible audio directly to the model may cause incorrect predictions, shape mismatches, or errors during feature extraction.

Two problems exist:

1. **Channel mismatch:** The model expects mono audio, but the input has two channels.
2. **Sampling-rate mismatch:** The model expects 16 kHz audio, but the recording has a sampling rate of 44.1 kHz.

**Required preprocessing:**

1. Load the audio file.
2. Convert stereo audio to mono, commonly by averaging the two channels.
3. Resample the waveform from 44,100 Hz to 16,000 Hz using a proper resampling algorithm.
4. Convert the waveform into the format and data type expected by the pretrained model, such as a one-dimensional `float32` array.
5. Pass the processed waveform to the model.

**Important:** Changing the sampling-rate variable from 44,100 to 16,000 does not actually resample the audio. We must transform the waveform itself.

These steps ensure the audio meets the model's input requirements.

## Module 1 — Task 1.3: Audio Standardization

### Q1. What is the difference between stereo and mono audio? Why do we convert stereo to mono?

**Answer:**

Stereo audio contains two channels (left and right), whereas mono audio contains only one channel.

A common way to convert stereo to mono is to calculate the average of the two channels:

Mono = (Left + Right) / 2

We convert stereo audio to mono because our planned WavLM model expects a single-channel waveform.

Mono conversion and normalization are different operations. Mono conversion changes the number of channels, whereas normalization changes the amplitude scale.

### Q2. An audio recording has a sampling rate of 48,000 Hz and a duration of 6 seconds. After resampling to 16,000 Hz, how many samples will it contain? Will its duration change?

**Answer:**

Number of samples = Sampling rate × Duration

Original samples = 48,000 × 6 = 288,000

Resampled samples = 16,000 × 6 = **96,000**

The duration remains **6 seconds** because resampling changes the number of samples per second without changing the intended playback duration.

Proper resampling also uses filtering to reduce aliasing.

### Q3. What happens when we apply peak normalization to a waveform containing only zeros? How can we prevent the problem?

**Answer:**

A silent waveform has a maximum absolute amplitude of zero.

Peak normalization divides each sample by the maximum absolute amplitude. For a silent waveform, this would cause division by zero, producing invalid values (`NaN`).

We prevent this by checking whether the maximum absolute amplitude is greater than zero before dividing.

If the maximum amplitude is zero, we return the original waveform unchanged.

## Module 1 — Task 1.4: Audio Visualization

### Q1. What is the difference between an audio waveform and a spectrogram?

**Answer:**

A waveform represents how the amplitude of an audio signal changes over time.

- X-axis: Time (seconds)
- Y-axis: Amplitude

A spectrogram represents how the frequency components of an audio signal change over time.

- X-axis: Time (seconds)
- Y-axis: Frequency (Hz)
- Color intensity: Magnitude or strength of frequency components

A waveform helps us observe signal amplitude, while a spectrogram helps us analyze the frequency content of audio over time.

### Q2. What is the Short-Time Fourier Transform (STFT), and why is it used instead of a single Fourier Transform?

**Answer:**

The Short-Time Fourier Transform divides an audio signal into short, usually overlapping segments and applies a Fourier Transform to each segment.

A single Fourier Transform identifies the frequencies present in the entire recording but does not show when individual frequencies occur.

STFT provides both time and frequency information, allowing us to analyze how the frequency content changes throughout a recording.

The STFT magnitude can be visualized as a spectrogram.

### Q3. What do `nperseg` and `noverlap` mean in STFT? What happens when `nperseg` increases from 512 to 1024?

**Answer:**

`nperseg` specifies the number of audio samples in each STFT segment.

`noverlap` specifies how many samples consecutive segments share.

The hop length is calculated as:

Hop length = nperseg − noverlap

For `nperseg=512` and `noverlap=256`:

Hop length = 512 − 256 = 256 samples.

Increasing `nperseg` from 512 to 1024 generally improves frequency resolution because the analysis uses a longer audio segment.

However, it reduces time localization, making it harder to identify exactly when a short sound event occurs.

This is known as the **time-frequency resolution trade-off**.
