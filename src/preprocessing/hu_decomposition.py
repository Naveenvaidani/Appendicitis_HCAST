import numpy as np
import cv2

HU_WINDOWS = {
    "soft_tissue": (-50.0, 350.0),
    "fat_stranding": (-120.0, -20.0),
    "appendicolith": (150.0, 1000.0),
    "micro_air": (-1000.0, -400.0),
}


def apply_hu_window(volume_hu: np.ndarray, low: float, high: float) -> np.ndarray:
    """Clips HU values to [low, high] and normalizes to [0.0, 1.0]."""
    clipped = np.clip(volume_hu, low, high)
    return (clipped - low) / (high - low + 1e-6)


def decompose_4channel_hu(volume_hu: np.ndarray, target_size: int = 224) -> np.ndarray:
    """
    Stage 1: Converts a 3D CT volume (D, H, W) in HU into a 4-channel tensor (D, 4, target_size, target_size).
    """
    d = volume_hu.shape[0]
    channels = [apply_hu_window(volume_hu, low, high) for low, high in HU_WINDOWS.values()]
    vol_4ch = np.stack(channels, axis=1).astype(np.float32)

    resized = np.zeros((d, 4, target_size, target_size), dtype=np.float32)
    for i in range(d):
        for c in range(4):
            resized[i, c] = cv2.resize(
                vol_4ch[i, c], (target_size, target_size), interpolation=cv2.INTER_LINEAR
            )
    return resized


def build_25d_stacks(vol_4ch: np.ndarray) -> np.ndarray:
    """
    Creates 2.5D 3-slice Z-context (z-1, z, z+1) across 4 HU channels.
    Input:  (D, 4, H, W)
    Output: (D, 12, H, W)
    """
    d, c, h, w = vol_4ch.shape
    padded = np.pad(vol_4ch, ((1, 1), (0, 0), (0, 0), (0, 0)), mode="edge")
    stacks = np.zeros((d, c * 3, h, w), dtype=np.float32)
    for z in range(d):
        stacks[z] = np.concatenate([padded[z], padded[z + 1], padded[z + 2]], axis=0)
    return stacks


def preprocess_volume_to_25d(
    volume_hu: np.ndarray, target_size: int = 224, max_slices: int | None = None
) -> np.ndarray:
    """
    Full Stage 1 pipeline: (D, H, W) HU volume -> (D', 12, target_size, target_size) 2.5D tensor.
    """
    if max_slices is not None and volume_hu.shape[0] > max_slices:
        indices = np.linspace(0, volume_hu.shape[0] - 1, max_slices, dtype=int)
        volume_hu = volume_hu[indices]
    vol_4ch = decompose_4channel_hu(volume_hu, target_size=target_size)
    return build_25d_stacks(vol_4ch)
