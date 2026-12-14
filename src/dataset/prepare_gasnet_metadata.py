
from pathlib import Path
import pandas as pd


SPLIT_DIR = Path("data/splits")

GENERATOR_MAP = {
    "bonafide": 0,
    "A01": 1,
    "A02": 2,
    "A03": 3,
    "A04": 4,
    "A05": 5,
    "A06": 6,
    "A07": 7,
    "A08": 8,
}

LABEL_MAP = {
    "bonafide": 0,
    "spoof": 1,
}


def main():
    for split in ["train", "val", "test"]:
        input_path = SPLIT_DIR / f"{split}.csv"
        output_path = SPLIT_DIR / f"{split}_gasnet.csv"

        df = pd.read_csv(input_path)

        df["binary_label"] = df["label"].map(LABEL_MAP)
        df["generator_label"] = df["attack_id"].map(
            GENERATOR_MAP
        )

        if df[["binary_label", "generator_label"]].isna().any().any():
            raise ValueError(
                f"Unknown labels found in {split} split"
            )

        df["binary_label"] = df["binary_label"].astype(int)
        df["generator_label"] = df["generator_label"].astype(int)

        # binary and generator labels must agree
        assert (
            (df["binary_label"] == 0)
            == (df["generator_label"] == 0)
        ).all()

        df.to_csv(output_path, index=False)

        print(f"\n{split.upper()}: {len(df)} recordings")
        print("Saved:", output_path)
        print(
            "Generator labels:",
            sorted(df["generator_label"].unique().tolist())
        )

    print("\nGAS-Net metadata preparation passed!")


if __name__ == "__main__":
    main()
