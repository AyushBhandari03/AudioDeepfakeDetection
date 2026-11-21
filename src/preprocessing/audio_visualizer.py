import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import stft
from audio_preprocessor import convert_to_mono

def plot_waveform(waveform, sample_rate):
    plt.figure(figsize=(10, 4))
    time_axis = np.arange(len(waveform)) / sample_rate
    plt.plot(time_axis, waveform)
    plt.title("Waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.show()

def plot_spectrogram(waveform, sample_rate):
    f, t, Zxx = stft(waveform, fs=sample_rate, nperseg=512, noverlap=256)
    plt.figure(figsize=(10, 4))
    plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud')
    plt.title("Spectrogram")
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")
    plt.colorbar(label="Magnitude")
    plt.show()



if __name__ == "__main__":
    file_path = "data/sample.wav"
    waveform, sample_rate = sf.read(file_path)
    waveform = convert_to_mono(waveform)
    plot_waveform(waveform, sample_rate)
    plot_spectrogram(waveform, sample_rate)