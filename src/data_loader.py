import pandas as pd
from pathlib import Path

from .model import ID2LABEL, to_label_id

TEXT_HINTS = ['requirement', 'req', 'text', 'srs', 'statement', 'description', 'sentence']
LABEL_HINTS = ['label', 'class', 'ambiguity', 'type', 'category', 'fault', 'target']


def _resolve_path(data_path: str) -> Path:
    path = Path(data_path)
    if path.exists():
        return path
    for p in (Path.cwd() / "data" / "dataset.csv",
              Path.cwd().parent / "data" / "dataset.csv",
              Path(__file__).resolve().parent.parent / "data" / "dataset.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(
        "Dataset not found. Please place dataset.csv inside the 'data' folder.\n"
        f"Current path tried: {path.absolute()}"
    )


def _read_csv(path: Path) -> pd.DataFrame:
    """Read the CSV without assuming a header row, trying common encodings."""
    for encoding in ('utf-8', 'latin1', 'cp1252'):
        try:
            df = pd.read_csv(path, encoding=encoding, header=None)
            print(f"Successfully loaded with encoding: {encoding}")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Failed to read {path} with common encodings. The file may be corrupted.")


def _looks_like_label(value) -> bool:
    return to_label_id(value) is not None


def load_data(data_path: str = "data/dataset.csv") -> pd.DataFrame:
    """Load the Fault-prone SRS dataset.

    Handles both headerless files (data/dataset.csv: `text,label` with integer
    labels 1-6) and files with a header row. Returns a DataFrame with columns:
      text      - requirement sentence
      label     - canonical label name (Lexical, Syntactic, ..., Clean)
      label_id  - integer class id 0-5 used by the model
    """
    path = _resolve_path(data_path)
    raw = _read_csv(path)

    # If the first row's last column is already a valid label, there is no header.
    first = raw.iloc[0]
    if _looks_like_label(first.iloc[-1]):
        df = raw.iloc[:, :2].copy()
        df.columns = ["text", "label_raw"]
        print("No header row detected.")
    else:
        header = [str(c).lower().strip() for c in first]
        df = raw.iloc[1:].reset_index(drop=True)
        df.columns = header
        text_col = next((c for c in header if any(h in c for h in TEXT_HINTS)), header[0])
        label_col = next((c for c in header if c != text_col and any(h in c for h in LABEL_HINTS)), header[1])
        df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label_raw"})
        print(f"Header detected. text='{text_col}', label='{label_col}'")

    print(f"Loaded {len(df):,} rows from {path.absolute()}")

    df["label_id"] = df["label_raw"].map(to_label_id)
    unknown = df["label_id"].isna() & df["label_raw"].notna()
    if unknown.any():
        print(f"Warning: dropping {unknown.sum()} rows with unrecognised labels: "
              f"{sorted(df.loc[unknown, 'label_raw'].astype(str).unique())[:10]}")

    df = (df.dropna(subset=["text", "label_id"])
            .drop_duplicates(subset=["text"])
            .reset_index(drop=True))
    df["text"] = df["text"].astype(str).str.strip()
    df["label_id"] = df["label_id"].astype(int)
    df["label"] = df["label_id"].map(ID2LABEL)
    df = df[["text", "label", "label_id"]]

    print(f"Final cleaned shape: {df.shape}")
    print(f"Label distribution:\n{df['label'].value_counts().to_string()}\n")
    return df
