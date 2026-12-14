
import argparse
import os
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
import torchaudio

from transformers import WavLMModel


MODEL_NAME = "microsoft/wavlm-large"


def load_audio(path, duration=4.0):
    audio, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=True
    )

    waveform = torch.from_numpy(
        audio.mean(axis=1)
    )

    if sr != 16000:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=sr,
            new_freq=16000
        )

    target_length = int(16000 * duration)

    if waveform.numel() < target_length:
        waveform = torch.nn.functional.pad(
            waveform,
            (0, target_length - waveform.numel())
        )
    else:
        waveform = waveform[:target_length]

    return waveform.unsqueeze(0)


@torch.inference_mode()
def extract_features(model, waveform):
    outputs = model(
        input_values=waveform,
        output_hidden_states=True
    )

    hidden_states = outputs.hidden_states

    if len(hidden_states) != 25:
        raise RuntimeError(
            f"Expected 25 states, got {len(hidden_states)}"
        )

    # drop embedding output, keep the 24 layers
    # [1, 24, T, 1024]
    features = torch.stack(
        hidden_states[1:],
        dim=1
    )

    # mean over time
    # [24, 1024]
    features = features.mean(dim=2).squeeze(0)

    return features.to(
        device="cpu",
        dtype=torch.float16
    ).contiguous()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--duration",
        type=float,
        default=4.0
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.duration <= 0:
        raise ValueError("Duration must be positive")

    if args.limit < 0:
        raise ValueError("Limit cannot be negative")

    audio_dir = Path(args.audio_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = pd.read_csv(args.csv)

    if "audio_id" not in metadata.columns:
        raise ValueError(
            "CSV requires an audio_id column"
        )

    if metadata["audio_id"].isna().any():
        raise ValueError("Missing audio IDs")

    if metadata["audio_id"].duplicated().any():
        raise ValueError("Duplicate audio IDs")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "Use a Kaggle GPU for WavLM-Large caching"
        )

    print("Device:", device)

    model = WavLMModel.from_pretrained(
        MODEL_NAME
    ).to(device)

    model.eval()
    model.requires_grad_(False)

    # limit 0 = whole csv
    if args.limit > 0:
        metadata = metadata.head(args.limit)

    completed = 0
    skipped = 0
    failed = 0

    for index, row in enumerate(
        metadata.itertuples(index=False),
        start=1
    ):
        audio_id = str(row.audio_id)

        if (
            not audio_id
            or audio_id in {".", ".."}
            or Path(audio_id).name != audio_id
            or "/" in audio_id
            or "\\" in audio_id
        ):
            raise ValueError(
                f"Unsafe audio ID: {audio_id}"
            )

        audio_path = audio_dir / f"{audio_id}.flac"
        cache_path = output_dir / f"{audio_id}.pt"

        if cache_path.exists():
            try:
                cached = torch.load(
                    cache_path,
                    map_location="cpu",
                    weights_only=True
                )

                if (
                    isinstance(cached, torch.Tensor)
                    and cached.shape == (24, 1024)
                    and cached.dtype == torch.float16
                    and torch.isfinite(cached).all()
                ):
                    skipped += 1
                    continue

            except Exception:
                pass

        if not audio_path.exists():
            print("Missing:", audio_path)
            failed += 1
            continue

        try:
            waveform = load_audio(
                audio_path,
                duration=args.duration
            ).to(device)

            features = extract_features(
                model,
                waveform
            )

            if not torch.isfinite(features).all():
                raise ValueError(
                    "Non-finite features"
                )

            temporary_path = cache_path.with_suffix(
                ".pt.tmp"
            )

            torch.save(features, temporary_path)
            os.replace(temporary_path, cache_path)

            completed += 1

            print(
                f"[{index}/{len(metadata)}]",
                audio_id,
                "cached"
            )

        except Exception as exc:
            failed += 1
            print(
                f"[{index}/{len(metadata)}]",
                audio_id,
                "FAILED:",
                exc
            )

            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("\n=== Caching Summary ===")
    print("Completed:", completed)
    print("Skipped:", skipped)
    print("Failed:", failed)
    print("Output:", output_dir)


if __name__ == "__main__":
    main()
