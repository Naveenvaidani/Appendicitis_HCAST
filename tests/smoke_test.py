"""
Automated End-to-End Dry-Run Smoke Tests for H-CAST v2.
Tests:
  1. All module imports
  2. Phase 1 Forward + Backward Pass (AOCR 2024 CT-only)
  3. Phase 2 Forward + Backward Pass (Departmental CT + 5 Concepts + ER Labs)
  4. Product Export + Standalone 4-View TTA + Conformal Gate Reload
  5. Publication Pipeline Artifact Generation
"""

import os
import sys
import numpy as np
import torch

# Ensure repo root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def run_smoke_tests():
    # 1. All imports
    from src.preprocessing.hu_decomposition import preprocess_volume_to_25d
    from src.models.hcast_v2 import HCASTv2
    from src.models.conformal_gate import calibrate_conformal_threshold, save_conformal_calibration
    from src.losses.composite_loss import HCASTCompositeLoss
    from src.training.dataset import AOCR2024Dataset
    from src.training.trainer import ModelEMA
    from src.inference.predictor import HCASTPredictor
    from product_deployment.inference_wrapper import StandaloneTriageDeployment
    from product_deployment.api import health_check
    from publication_results.generate_artifacts import generate_publication_artifacts

    print("[1/5] All imports succeeded.")

    # Dummy CT volume (B=1, D=32, H=224, W=224)
    raw_vol = np.random.uniform(-1000, 1000, size=(32, 224, 224)).astype(np.float32)
    vol_25d = preprocess_volume_to_25d(raw_vol, target_size=224, max_slices=32)
    assert vol_25d.shape == (32, 12, 224, 224), f"Bad 2.5D shape: {vol_25d.shape}"
    x = torch.from_numpy(vol_25d).unsqueeze(0)  # (1, 32, 12, 224, 224)

    # 2. Phase 1 Forward + Backward Pass
    model_p1 = HCASTv2(pretrained=False, use_clinical_fusion=False)
    criterion_p1 = HCASTCompositeLoss(w_l1=1.0, w_l2=0.0, w_slice=0.5, w_center=0.2, w_coherence=0.1, w_concept=0.0)
    out_p1 = model_p1(x)
    assert out_p1["l1_logit"].shape == (1,)
    assert out_p1["slice_logits"].shape == (1, 32)
    assert out_p1["attn_weights"].shape == (1, 32)
    tgt_p1 = {"l1": torch.tensor([1.0]), "slice_labels": torch.ones(1, 32)}
    loss_p1 = criterion_p1(out_p1, tgt_p1)
    loss_p1.backward()
    print(f"[2/5] Phase 1 Forward + Backward PASS (loss={loss_p1.item():.4f}).")

    # 3. Phase 2 Forward + Backward Pass
    model_p2 = HCASTv2(pretrained=False, use_clinical_fusion=True)
    criterion_p2 = HCASTCompositeLoss(w_l1=1.0, w_l2=1.0, w_slice=0.5, w_center=0.2, w_coherence=0.1, w_concept=0.3)
    labs = torch.randn(1, 5)
    out_p2 = model_p2(x, clinical_labs=labs)
    assert out_p2["l1_logit"].shape == (1,)
    assert out_p2["l2_logit"].shape == (1,)
    assert out_p2["concept_logits"].shape == (1, 5)
    tgt_p2 = {
        "l1": torch.tensor([1.0]),
        "l2": torch.tensor([1.0]),
        "slice_labels": torch.ones(1, 32),
        "concepts": torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0]]),
    }
    loss_p2 = criterion_p2(out_p2, tgt_p2)
    loss_p2.backward()
    print(f"[3/5] Phase 2 Forward + Backward PASS (loss={loss_p2.item():.4f}).")

    # 4. Product Export + Standalone 4-View TTA + Conformal Gate Reload
    weights_dir = os.path.join(REPO_ROOT, "product_deployment", "weights")
    os.makedirs(weights_dir, exist_ok=True)
    dummy_ckpt = os.path.join(weights_dir, "phase1_fold0.pth")
    conformal_json = os.path.join(weights_dir, "conformal.json")
    try:
        torch.save(model_p1.state_dict(), dummy_ckpt)
        calib = calibrate_conformal_threshold([0, 0, 1, 1, 0, 1], [0.1, 0.2, 0.9, 0.8, 0.3, 0.85], alpha=0.05)
        save_conformal_calibration(calib, conformal_json)

        wrapper = StandaloneTriageDeployment(
            weights_dir=weights_dir,
            config_path=os.path.join(REPO_ROOT, "product_deployment", "preprocessing_config.json"),
        )
        pred = wrapper.predict(raw_vol, use_tta=True)
        assert pred["tta_views"] == 4
        assert "triage_decision" in pred
        assert health_check()["status"] == "ready"
        print(f"[4/5] Product Export + 4-View TTA + Conformal Gate PASS ({pred['triage_decision']}).")
    finally:
        if os.path.exists(dummy_ckpt):
            os.remove(dummy_ckpt)

    # 5. Publication Pipeline Test (in isolated temp directory so publication_results/ stays clean)
    import tempfile
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.9, 0.85, 0.3, 0.75, 0.15, 0.95, 0.8, 0.25])
    with tempfile.TemporaryDirectory() as tmp_pub_dir:
        generate_publication_artifacts(y_true, y_prob, out_dir=tmp_pub_dir, fold_ids=np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4]))
        assert os.path.exists(os.path.join(tmp_pub_dir, "figures", "fig1_roc_curves_5fold.png"))
        assert os.path.exists(os.path.join(tmp_pub_dir, "tables", "table2_class_sensitivity_specificity.csv"))
    print("[5/5] Publication Pipeline Artifact Generation PASS.")


if __name__ == "__main__":
    run_smoke_tests()
