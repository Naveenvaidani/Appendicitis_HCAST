from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocessing.hu_decomposition import preprocess_volume_to_25d


def load_volume_hu(volume_path: str) -> np.ndarray:
    """
    Loads a 3D CT volume in Hounsfield Units from .npy, NIfTI (.nii/.nii.gz), or DICOM folder.
    Returns float32 array of shape (D, H, W).
    """
    p = Path(volume_path)
    if p.suffix == ".npy":
        return np.load(p).astype(np.float32)

    if p.suffix in {".gz", ".nii"}:
        import nibabel as nib

        img = nib.load(str(p))
        data = img.get_fdata(dtype=np.float32)
        if data.ndim == 3:
            data = np.transpose(data, (2, 0, 1))
        return data

    if p.is_dir():
        import pydicom

        slices = []
        for f in sorted(p.glob("*.dcm")):
            ds = pydicom.dcmread(str(f))
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            slices.append(arr * slope + intercept)
        if not slices:
            raise FileNotFoundError(f"No DICOM slices found in {p}")
        return np.stack(slices, axis=0)

    raise ValueError(f"Unsupported volume format: {volume_path}")


class AOCR2024Dataset(Dataset):
    """
    PyTorch Dataset for Phase 1 (AOCR 2024) and Phase 2 (Departmental Cohort)
    with 2.5D 4-channel HU stacks and Windows-safe num_workers=0 compatibility.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_size: int = 224,
        max_slices: int = 32,
        is_train: bool = True,
        processed_dir: str | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.target_size = target_size
        self.max_slices = max_slices
        self.is_train = is_train
        self.processed_dir = Path(processed_dir) if processed_dir else None

    def __len__(self) -> int:
        return len(self.df)

    def _augment_25d(self, vol_25d: np.ndarray) -> np.ndarray:
        """Applies slice-consistent 2.5D augmentations to (D, 12, H, W)."""
        if np.random.rand() < 0.5:
            vol_25d = vol_25d[:, :, :, ::-1].copy()
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.05, 0.05)
            vol_25d = np.clip(vol_25d * scale + shift, 0.0, 1.0)
        return vol_25d

    def _pad_or_sample_slices(self, vol_25d: np.ndarray) -> np.ndarray:
        d, c, h, w = vol_25d.shape
        if d == self.max_slices:
            return vol_25d
        if d > self.max_slices:
            idx = np.linspace(0, d - 1, self.max_slices, dtype=int)
            return vol_25d[idx]
        pad_len = self.max_slices - d
        pad = np.zeros((pad_len, c, h, w), dtype=np.float32)
        return np.concatenate([vol_25d, pad], axis=0)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        case_id = str(row["case_id"])
        cached_path = self.processed_dir / f"{case_id}.npy" if self.processed_dir else None

        if cached_path is not None and cached_path.exists():
            vol_25d = np.load(cached_path).astype(np.float32)
        else:
            vol_hu = load_volume_hu(str(row["volume_path"]))
            vol_25d = preprocess_volume_to_25d(
                vol_hu, target_size=self.target_size, max_slices=self.max_slices
            )

        vol_25d = self._pad_or_sample_slices(vol_25d)
        if self.is_train:
            vol_25d = self._augment_25d(vol_25d)

        l1_label = float(row["l1_label"])
        if "slice_labels" in row and isinstance(row["slice_labels"], (list, np.ndarray)):
            slice_labels = np.asarray(row["slice_labels"], dtype=np.float32)
        else:
            slice_labels = np.full((self.max_slices,), l1_label, dtype=np.float32)

        sample = {
            "case_id": case_id,
            "volume": torch.from_numpy(vol_25d),
            "l1": torch.tensor(l1_label, dtype=torch.float32),
            "slice_labels": torch.from_numpy(slice_labels),
        }

        if "l2_label" in row and not pd.isna(row["l2_label"]):
            sample["l2"] = torch.tensor(float(row["l2_label"]), dtype=torch.float32)

        concept_cols = [
            "concept_diameter_gt6mm",
            "concept_wall_defect",
            "concept_fat_stranding",
            "concept_appendicolith",
            "concept_extraluminal_air",
        ]
        if all(c in row and not pd.isna(row[c]) for c in concept_cols):
            sample["concepts"] = torch.tensor([float(row[c]) for c in concept_cols], dtype=torch.float32)

        lab_cols = ["wbc", "crp", "nlr", "age", "sex"]
        if all(c in row and not pd.isna(row[c]) for c in lab_cols):
            sample["clinical_labs"] = torch.tensor([float(row[c]) for c in lab_cols], dtype=torch.float32)

        return sample
