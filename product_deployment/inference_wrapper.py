import json
import os
import numpy as np

from src.inference.predictor import HCASTPredictor


class StandaloneTriageDeployment:
    """
    Standalone deployment wrapper for H-CAST v2.
    Zero research/plotting dependencies (no matplotlib, seaborn, or training imports).
    """

    def __init__(
        self,
        weights_dir: str = "product_deployment/weights",
        config_path: str = "product_deployment/preprocessing_config.json",
        device: str | None = None,
    ):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.predictor = HCASTPredictor(weights_dir=weights_dir, device=device)

    def predict(self, volume_hu: np.ndarray, clinical_labs: np.ndarray | None = None, use_tta: bool = True) -> dict:
        return self.predictor.predict_volume(
            volume_hu=volume_hu,
            clinical_labs=clinical_labs,
            target_size=int(self.cfg["target_size"]),
            max_slices=int(self.cfg["max_slices"]),
            use_tta=use_tta,
        )
