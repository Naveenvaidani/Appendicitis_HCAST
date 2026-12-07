import json
import os
import numpy as np
import torch

from src.models.hcast_v2 import HCASTv2
from src.models.conformal_gate import predict_with_conformal_gate
from src.models.concept_fusion import CONCEPT_NAMES
from src.preprocessing.hu_decomposition import preprocess_volume_to_25d


class HCASTPredictor:
    """5-Fold Ensemble + 4-View TTA + Split Conformal Gate predictor."""

    def __init__(self, weights_dir: str = "product_deployment/weights", device: str | None = None):
        self.weights_dir = weights_dir
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models = self._load_ensemble()
        self.q_hat = self._load_conformal_qhat()

    def _load_ensemble(self) -> list[HCASTv2]:
        models = []
        for fold in range(5):
            candidates = [
                os.path.join(self.weights_dir, f"hcast_v2_fold{fold}.pth"),
                os.path.join(self.weights_dir, f"phase1_fold{fold}.pth"),
            ]
            ckpt_path = next((p for p in candidates if os.path.exists(p)), None)
            if ckpt_path is not None:
                use_fusion = "hcast_v2_fold" in os.path.basename(ckpt_path)
                model = HCASTv2(pretrained=False, use_clinical_fusion=use_fusion).to(self.device)
                model.load_state_dict(torch.load(ckpt_path, map_location=self.device, weights_only=True))
                model.eval()
                models.append(model)
        return models

    def _load_conformal_qhat(self) -> float:
        conformal_path = os.path.join(self.weights_dir, "conformal.json")
        if os.path.exists(conformal_path):
            with open(conformal_path, "r", encoding="utf-8") as f:
                return float(json.load(f).get("q_hat", 0.15))
        return 0.15

    @staticmethod
    def _tta_views(vol_tensor: torch.Tensor) -> list[torch.Tensor]:
        return [
            vol_tensor,
            torch.flip(vol_tensor, dims=[-1]),
            torch.flip(vol_tensor, dims=[-2]),
            torch.flip(vol_tensor, dims=[-2, -1]),
        ]

    @torch.no_grad()
    def predict_volume(
        self,
        volume_hu: np.ndarray,
        clinical_labs: np.ndarray | None = None,
        target_size: int = 224,
        max_slices: int = 32,
        use_tta: bool = True,
    ) -> dict:
        if not self.models:
            raise RuntimeError(f"No .pth weights found in {self.weights_dir}")

        vol_25d = preprocess_volume_to_25d(volume_hu, target_size=target_size, max_slices=max_slices)
        x = torch.from_numpy(vol_25d).unsqueeze(0).to(self.device)
        labs_t = (
            torch.from_numpy(clinical_labs.astype(np.float32)).unsqueeze(0).to(self.device)
            if clinical_labs is not None
            else None
        )

        views = self._tta_views(x) if use_tta else [x]
        l1_probs, l2_probs, concept_probs_list, attn_list = [], [], [], []

        for model in self.models:
            for v in views:
                out = model(v, clinical_labs=labs_t)
                l1_probs.append(float(torch.sigmoid(out["l1_logit"]).item()))
                l2_probs.append(float(torch.sigmoid(out["l2_logit"]).item()))
                concept_probs_list.append(torch.sigmoid(out["concept_logits"]).squeeze(0).cpu().numpy())
                attn_list.append(out["attn_weights"].squeeze(0).cpu().numpy())

        mean_l1 = float(np.mean(l1_probs))
        mean_l2 = float(np.mean(l2_probs))
        mean_concepts = np.mean(concept_probs_list, axis=0)
        mean_attn = np.mean(attn_list, axis=0)

        conformal_res = predict_with_conformal_gate(mean_l1, self.q_hat)
        return {
            **conformal_res,
            "complicated_prob": mean_l2,
            "concepts": {name: float(val) for name, val in zip(CONCEPT_NAMES, mean_concepts)},
            "peak_attention_slice": int(np.argmax(mean_attn)),
            "ensemble_models_used": len(self.models),
            "tta_views": len(views),
        }
