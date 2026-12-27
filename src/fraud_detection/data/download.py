"""Fetch IEEE-CIS from Kaggle.

First accept the competition rules on kaggle.com and set up your Kaggle API token.
"""

import subprocess
import zipfile

from fraud_detection.config import load_config

COMPETITION = "ieee-fraud-detection"
FILES = ["train_transaction.csv", "train_identity.csv"]  # Kaggle's test files have no labels


def main() -> None:
    raw = load_config().data.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(raw)], check=True
    )
    with zipfile.ZipFile(raw / f"{COMPETITION}.zip") as archive:
        for name in FILES:
            archive.extract(name, raw)


if __name__ == "__main__":
    main()
