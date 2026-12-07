"""
Download and index the AOCR 2024 competition dataset via kagglehub,
creating Stratified 5-Fold splits in data/aocr2024/aocr2024_folds.csv.
"""

import argparse
import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def download_aocr2024() -> Path:
    import kagglehub

    path = kagglehub.competition_download("aocr2024")
    print("Path to competition files:", path)
    return Path(path)


def discover_volumes_and_labels(raw_dir: Path) -> pd.DataFrame:
    csv_files = list(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No label CSV files found under {raw_dir}. Please verify the AOCR 2024 download."
        )

    train_csv = next((f for f in csv_files if "train" in f.name.lower()), csv_files[0])
    df = pd.read_csv(train_csv)
    print(f"Loaded metadata from {train_csv} ({len(df)} rows, columns={list(df.columns)})")

    id_col = next(
        (c for c in df.columns if c.lower() in {"id", "patient_id", "study_id", "case_id", "series_id"}),
        df.columns[0],
    )
    label_col = next(
        (c for c in df.columns if c.lower() in {"label", "target", "appendicitis", "l1", "diagnosis"}),
        df.columns[-1],
    )

    nifti_map = {}
    for ext in ("*.nii.gz", "*.nii"):
        for p in raw_dir.rglob(ext):
            stem = p.name.replace(".nii.gz", "").replace(".nii", "")
            nifti_map[stem] = str(p)

    records = []
    for _, row in df.iterrows():
        case_id = str(row[id_col])
        label = int(row[label_col])
        vol_path = nifti_map.get(case_id, "")
        if not vol_path:
            candidates = list(raw_dir.rglob(case_id))
            if candidates:
                vol_path = str(candidates[0])
        records.append({"case_id": case_id, "volume_path": vol_path, "l1_label": label})

    return pd.DataFrame(records)


def create_stratified_folds(df: pd.DataFrame, num_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    df = df.copy()
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df, df["l1_label"])):
        df.loc[val_idx, "fold"] = fold
    return df


def main():
    parser = argparse.ArgumentParser(description="Prepare AOCR 2024 dataset & 5-fold splits")
    parser.add_argument("--raw-dir", type=str, default=None, help="Optional local path to AOCR 2024 files")
    parser.add_argument("--out-csv", type=str, default="data/aocr2024/aocr2024_folds.csv")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir) if args.raw_dir else download_aocr2024()
    df = discover_volumes_and_labels(raw_dir)
    df = create_stratified_folds(df, num_folds=args.num_folds, seed=args.seed)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(df)} cases with {args.num_folds}-fold splits to {args.out_csv}")


if __name__ == "__main__":
    main()
