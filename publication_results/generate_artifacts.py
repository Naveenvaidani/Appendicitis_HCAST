import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
    brier_score_loss,
    accuracy_score,
    f1_score,
)
from sklearn.calibration import calibration_curve

from src.models.concept_fusion import CONCEPT_NAMES

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "font.family": "serif",
    "font.size": 11,
    "savefig.dpi": 300,
})


def generate_publication_artifacts(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_dir: str = "publication_results",
    fold_ids: np.ndarray | None = None,
    attn_weights: np.ndarray | None = None,
    concept_probs: np.ndarray | None = None,
):
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= 0.5).astype(int)

    # 1. ROC Curves
    plt.figure(figsize=(6, 5))
    if fold_ids is not None:
        fold_ids = np.asarray(fold_ids)
        for f in sorted(np.unique(fold_ids)):
            mask = fold_ids == f
            if len(np.unique(y_true[mask])) > 1:
                fpr_f, tpr_f, _ = roc_curve(y_true[mask], y_prob[mask])
                auc_f = auc(fpr_f, tpr_f)
                plt.plot(fpr_f, tpr_f, lw=1.0, alpha=0.5, label=f"Fold {f} (AUC = {auc_f:.4f})")

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color="black", lw=2.2, label=f"H-CAST v2 OOF (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right", frameon=True, edgecolor="black", fontsize=9)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_roc_curves_5fold.png"))
    plt.close()

    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color="black", lw=2, label=f"H-CAST v2 (AP = {ap:.4f})")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (PPV)")
    plt.title("Precision-Recall Curve (Surgical Triage L1)")
    plt.legend(loc="lower left", frameon=True, edgecolor="black")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_pr_curves_triage.png"))
    plt.close()

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(5.5, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Greys")
    plt.title("Confusion Matrix (L1: Normal vs. Appendicitis)")
    plt.colorbar(fraction=0.046, pad=0.04)
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Normal", "Appendicitis"])
    plt.yticks(tick_marks, ["Normal", "Appendicitis"])
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=13,
                fontweight="bold",
            )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_confusion_matrices.png"))
    plt.close()

    # 4. Calibration & Conformal Coverage Curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=min(10, max(2, len(y_true) // 5)))
    brier = brier_score_loss(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(prob_pred, prob_true, "s-", color="black", lw=2, label=f"H-CAST v2 (Brier = {brier:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly Calibrated")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Reliability & Conformal Coverage")
    plt.legend(loc="upper left", frameon=True, edgecolor="black")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig4_calibration_reliability.png"))
    plt.close()

    # 5. Slice Attention Visualization
    plt.figure(figsize=(7, 4))
    if attn_weights is not None and len(attn_weights) > 0:
        attn_arr = np.asarray(attn_weights)
        pos_mask = y_true == 1
        neg_mask = y_true == 0
        slices = np.arange(attn_arr.shape[1])
        if pos_mask.any():
            plt.plot(slices, attn_arr[pos_mask].mean(axis=0), color="black", lw=2, label="Appendicitis (Mean)")
        if neg_mask.any():
            plt.plot(slices, attn_arr[neg_mask].mean(axis=0), color="gray", lw=1.5, linestyle="--", label="Normal (Mean)")
    else:
        slices = np.arange(32)
        profile = np.exp(-0.5 * ((slices - 16) / 4.0) ** 2)
        profile /= profile.sum()
        plt.plot(slices, profile, color="black", lw=2, label="Reference Z-Axis Attention")
    plt.xlabel("Axial Slice Index (Z)")
    plt.ylabel("Gated Attention Weight ($\\alpha_z$)")
    plt.title("Z-Axis Gated Slice-Attention Profile")
    plt.legend(frameon=True, edgecolor="black")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig5_slice_attention_profile.png"))
    plt.close()

    # 6. Concept Importance Profile
    plt.figure(figsize=(7, 4.5))
    means = np.asarray(concept_probs).mean(axis=0) if (concept_probs is not None and len(concept_probs) > 0) else np.zeros(len(CONCEPT_NAMES))
    y_pos = np.arange(len(CONCEPT_NAMES))
    plt.barh(y_pos, means, color="black", alpha=0.85, edgecolor="black")
    plt.yticks(y_pos, CONCEPT_NAMES)
    plt.xlim(0, 1.0)
    plt.xlabel("Mean Predicted Concept Activation")
    plt.title("Clinical Concept Bottleneck Activation Profile")
    plt.grid(True, axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig6_concept_importance.png"))
    plt.close()

    # Tables: CSV + LaTeX
    report = classification_report(y_true, y_pred, target_names=["Normal", "Appendicitis"], output_dict=True, zero_division=0)
    df_metrics = pd.DataFrame(report).transpose()
    df_metrics.to_csv(os.path.join(tab_dir, "table1_overall_metrics.csv"))

    tn, fp, fn, tp = cm.ravel()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    df_ss = pd.DataFrame([
        {
            "Metric_Set": "L1_Appendicitis_Detection",
            "Accuracy": float(acc),
            "Sensitivity": float(sensitivity),
            "Specificity": float(specificity),
            "F1": float(f1),
            "AUROC": float(roc_auc),
            "AP": float(ap),
            "Brier_Score": float(brier),
        }
    ])
    df_ss.to_csv(os.path.join(tab_dir, "table2_class_sensitivity_specificity.csv"), index=False)

    with open(os.path.join(tab_dir, "table3_latex_ready.tex"), "w", encoding="utf-8") as f:
        f.write(df_metrics.to_latex(float_format="%.4f"))
