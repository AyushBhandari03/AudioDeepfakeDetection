
from pathlib import Path

import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset


class AudioDeepfakeDataset(Dataset):
    def __init__(self, metadata_path, audio_dir):
        self.metadata = pd.read_csv(metadata_path)
        self.audio_dir = Path(audio_dir)

        self.label_map = {
            "bonafide": 0,
            "spoof": 1
        }

        required_columns = {"audio_id", "label"}
        missing = required_columns - set(self.metadata.columns)

        if missing:
            raise ValueError(f"Missing metadata columns: {missing}")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]

        # Construct the audio file path
        audio_id = row["audio_id"]
        audio_path = self.audio_dir / f"{audio_id}.flac"

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        # Convert string label to numerical label
        label = self.label_map[row["label"]]

        # Load audio: shape [channels, samples]
        waveform, sample_rate = torchaudio.load(str(audio_path))
        if sample_rate != 16000:
            raise ValueError(
                f"Expected 16000 Hz, got {sample_rate} Hz "
                f"for {audio_path.name}"
            )

        # Convert stereo audio to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)
        else:
            waveform = waveform.squeeze(0)
        # Standardize audio to 4 seconds (at 16 kHz)
        waveform = self.fix_audio_length(waveform)
        # Return the waveform and its label
        return waveform, torch.tensor(label, dtype=torch.long)

    def fix_audio_length(self, waveform, target_length=64000):
        # Handle waveforms shorter than target_length.
        if waveform.shape[0] < target_length:
            padding = target_length - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        # Handle waveforms longer than target_length.
        elif waveform.shape[0] > target_length:
            waveform = waveform[:target_length]
        # Return the waveform unchanged if lengths match.
        else:
            pass
        return waveform

if __name__ == "__main__":
    dataset = AudioDeepfakeDataset(
        metadata_path="data/splits/train.csv",
        audio_dir="data/audio"
    )

    for length in [32000, 64000, 96000]:
        dummy_waveform = torch.randn(length)
        processed = dataset.fix_audio_length(dummy_waveform)

        print(f"Input: {length} → Output: {len(processed)}")
        assert len(processed) == 64000

    print("All tests passed!")