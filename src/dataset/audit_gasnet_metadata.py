
from pathlib import Path

import pandas as pd


SPLIT_DIR = Path("data/splits")
SPLITS = ["train", "val", "test"]


def main():
    print("\n=== GAS-Net Dataset Metadata Audit ===")

    loaded = {}

    for name in SPLITS:
        path = SPLIT_DIR / f"{name}.csv"

        if not path.exists():
            print(f"\n{name.upper()}: FILE NOT FOUND")
            continue

        df = pd.read_csv(path)
        loaded[name] = df

        print(f"\n--- {name.upper()} ---")
        print("Rows:", len(df))
        print("Columns:", df.columns.tolist())
        print("Missing values:")
        print(df.isna().sum().to_dict())

        for column in df.columns:
            if any(
                term in column.lower()
                for term in [
                    "label",
                    "attack",
                    "speaker",
                    "generator"
                ]
            ):
                print(f"\n{column}:")
                counts = df[column].value_counts(
                    dropna=False
                )
                print(counts.head(20).to_string())

        print("\nFirst 3 rows:")
        print(df.head(3).to_string(index=False))

    # speaker overlap
    speaker_candidates = [
        "speaker_id",
        "SPEAKER_ID",
        "speaker"
    ]

    if len(loaded) == 3:
        common_columns = set.intersection(
            *(set(df.columns) for df in loaded.values())
        )

        speaker_column = next(
            (
                col for col in speaker_candidates
                if col in common_columns
            ),
            None
        )

        if speaker_column:
            print("\n--- SPEAKER OVERLAP ---")

            for a, b in [
                ("train", "val"),
                ("train", "test"),
                ("val", "test")
            ]:
                a_ids = set(
                    loaded[a][speaker_column].dropna()
                )
                b_ids = set(
                    loaded[b][speaker_column].dropna()
                )

                print(
                    f"{a} vs {b}:",
                    len(a_ids & b_ids),
                    "shared speakers"
                )

    print("\nMetadata audit completed.")


if __name__ == "__main__":
    main()
