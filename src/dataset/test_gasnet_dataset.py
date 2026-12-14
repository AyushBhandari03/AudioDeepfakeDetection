
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch

from src.dataset.gasnet_dataset import GASNetDataset


def main():

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        audio_dir = root / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        # 8 kHz, 2 s, mono, real

        audio_1 = (
            torch.randn(16000) * 0.1
        ).numpy()

        sf.write(
            str(audio_dir / "sample_1.flac"),
            audio_1,
            samplerate=8000
        )

        # 16 kHz, 6 s, stereo, spoof

        audio_2 = (
            torch.randn(96000, 2) * 0.1
        ).numpy()

        sf.write(
            str(audio_dir / "sample_2.flac"),
            audio_2,
            samplerate=16000
        )

        metadata = pd.DataFrame([
            {
                "audio_id": "sample_1",
                "binary_label": 0,
                "generator_label": 0
            },
            {
                "audio_id": "sample_2",
                "binary_label": 1,
                "generator_label": 2
            }
        ])

        csv_path = root / "metadata.csv"
        metadata.to_csv(csv_path, index=False)

        # test 1: 4 s loading

        dataset = GASNetDataset(
            metadata_path=csv_path,
            audio_dir=audio_dir,
            sample_rate=16000,
            duration=4.0,
            random_crop=False
        )

        assert len(dataset) == 2

        expected_labels = [
            (0, 0),
            (1, 2)
        ]

        for i in range(len(dataset)):
            sample = dataset[i]

            waveform = sample["waveform"]

            assert waveform.shape == (64000,)
            assert waveform.dtype == torch.float32
            assert torch.isfinite(waveform).all()

            expected_binary, expected_generator = (
                expected_labels[i]
            )

            assert (
                sample["binary_label"].item()
                == expected_binary
            )

            assert (
                sample["generator_label"].item()
                == expected_generator
            )

            print(
                f"Sample {i + 1}:",
                sample["audio_id"],
                "| waveform:",
                tuple(waveform.shape),
                "| binary:",
                sample["binary_label"].item(),
                "| generator:",
                sample["generator_label"].item()
            )

        # test 2: resampling and padding

        genuine = dataset[0]["waveform"]

        # 2 s at 8 kHz -> 32000 samples at 16 kHz, rest is padding
        assert genuine.shape == (64000,)

        assert torch.allclose(
            genuine[32000:],
            torch.zeros(32000)
        )

        print("Resampling and padding: PASSED")

        # test 3: 1 s random crop

        short_dataset = GASNetDataset(
            metadata_path=csv_path,
            audio_dir=audio_dir,
            sample_rate=16000,
            duration=1.0,
            random_crop=True
        )

        short_sample = short_dataset[1]

        assert short_sample["waveform"].shape == (
            16000,
        )

        assert torch.isfinite(
            short_sample["waveform"]
        ).all()

        print(
            "1-second window:",
            tuple(short_sample["waveform"].shape)
        )

        print("Random cropping: PASSED")

        # test 4: dataloader

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=2,
            shuffle=False
        )

        batch = next(iter(loader))

        assert batch["waveform"].shape == (
            2, 64000
        )

        assert batch["binary_label"].shape == (2,)
        assert batch["generator_label"].shape == (2,)

        print(
            "DataLoader batch:",
            tuple(batch["waveform"].shape)
        )

        print("PyTorch DataLoader: PASSED")

        print(
            "\nGAS-Net dataset loader test passed!"
        )


if __name__ == "__main__":
    main()
