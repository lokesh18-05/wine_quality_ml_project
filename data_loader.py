from __future__ import annotations

from pathlib import Path
import io
import requests
import pandas as pd


DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv",
    "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
]


def _validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    expected = {
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
        "quality",
    }

    if not expected.issubset(set(df.columns)):
        missing = sorted(expected.difference(df.columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df


def download_dataset(data_dir: str | Path = "data") -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "winequality-red.csv"

    if csv_path.exists():
        return csv_path

    errors: list[str] = []

    # Direct CSV download
    try:
        response = requests.get(DATA_URLS[0], timeout=30)
        response.raise_for_status()
        csv_path.write_bytes(response.content)

        df = pd.read_csv(csv_path, sep=";")
        _validate_dataset(df)
        return csv_path
    except Exception as exc:
        errors.append(f"Direct CSV download failed: {exc}")
        if csv_path.exists():
            csv_path.unlink()

    # ZIP fallback
    try:
        import zipfile

        response = requests.get(DATA_URLS[1], timeout=30)
        response.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            matching = [
                name for name in archive.namelist()
                if name.lower().endswith("winequality-red.csv")
            ]

            if not matching:
                raise FileNotFoundError(
                    "winequality-red.csv was not found inside the downloaded archive."
                )

            with archive.open(matching[0]) as source:
                csv_path.write_bytes(source.read())

        df = pd.read_csv(csv_path, sep=";")
        _validate_dataset(df)
        return csv_path
    except Exception as exc:
        errors.append(f"ZIP download failed: {exc}")
        if csv_path.exists():
            csv_path.unlink()

    raise RuntimeError(
        "Unable to download the UCI Wine Quality dataset.\n"
        + "\n".join(errors)
        + "\nCheck your internet connection and try again."
    )


def load_dataset(data_dir: str | Path = "data") -> pd.DataFrame:
    csv_path = download_dataset(data_dir)
    df = pd.read_csv(csv_path, sep=";")
    return _validate_dataset(df)
