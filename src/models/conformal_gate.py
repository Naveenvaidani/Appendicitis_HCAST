import json
import numpy as np


def calibrate_conformal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    """
    Stage 6: Split Conformal Prediction calibration on out-of-fold validation predictions.
    Computes the (1 - alpha) quantile of nonconformity scores s_i = 1 - p(y_i | x_i).
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    p_true = np.where(y_true == 1, y_prob, 1.0 - y_prob)
    scores = 1.0 - p_true

    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q_hat = float(np.quantile(scores, q_level, method="higher"))

    return {
        "alpha": float(alpha),
        "q_hat": q_hat,
        "confidence_threshold": 1.0 - q_hat,
        "n_calib": int(n),
    }


def predict_with_conformal_gate(prob_positive: float, q_hat: float) -> dict:
    """
    Applies Split Conformal Prediction set {0, 1} logic:
      - Include 1 if (1 - prob_positive) <= q_hat
      - Include 0 if prob_positive <= q_hat
    If both {0, 1} or neither {} are in the prediction set, abstain to radiologist.
    """
    pred_set = []
    if prob_positive <= q_hat:
        pred_set.append(0)
    if (1.0 - prob_positive) <= q_hat:
        pred_set.append(1)

    if len(pred_set) == 1:
        label = "Appendicitis" if pred_set[0] == 1 else "Normal"
        abstain = False
        status = f"Confident: {label}"
    else:
        abstain = True
        status = "Uncertain / Mimicker Suspected — Priority Radiologist Review"

    return {
        "prob_positive": float(prob_positive),
        "prediction_set": pred_set,
        "abstain": abstain,
        "triage_decision": status,
    }


def save_conformal_calibration(calib_dict: dict, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(calib_dict, f, indent=2)
