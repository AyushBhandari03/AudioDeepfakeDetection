from pathlib import Path
from audio_dataset import AudioDeepfakeDataset

project_root = Path(__file__).resolve().parents[2]

metadata_path = project_root / "data" / "splits" / "train.csv"

# audio is not loaded here
audio_dir = project_root / "data" / "audio"

dataset = AudioDeepfakeDataset(
    metadata_path=metadata_path,
    audio_dir=audio_dir
)

print("Total recordings:", len(dataset))
print("First audio ID:", dataset.metadata.iloc[0]["audio_id"])
print("First label:", dataset.metadata.iloc[0]["label"])