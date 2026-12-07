import argparse
import copy
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score
import yaml
from tqdm import tqdm

from src.training.dataset import AOCR2024Dataset
from src.models.hcast_v2 import HCASTv2
from src.models.conformal_gate import calibrate_conformal_threshold, save_conformal_calibration
from src.losses.composite_loss import HCASTCompositeLoss
from publication_results.generate_artifacts import generate_publication_artifacts


class ModelEMA:
    """Exponential Moving Average of model parameters (decay=0.999)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + msd[k].detach() * (1.0 - self.decay))
            else:
                v.copy_(msd[k])


def build_cosine_warmup_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_fold(fold: int, df: pd.DataFrame, phase_cfg: dict, hw_cfg: dict, device: torch.device):
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)

    train_ds = AOCR2024Dataset(
        train_df,
        target_size=phase_cfg["data"]["target_size"],
        max_slices=phase_cfg["data"]["max_slices"],
        is_train=True,
    )
    val_ds = AOCR2024Dataset(
        val_df,
        target_size=phase_cfg["data"]["target_size"],
        max_slices=phase_cfg["data"]["max_slices"],
        is_train=False,
    )

    pin_mem = hw_cfg.get("pin_memory", False) and (device.type == "cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=hw_cfg["batch_size"],
        shuffle=True,
        num_workers=hw_cfg["num_workers"],
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=hw_cfg["batch_size"],
        shuffle=False,
        num_workers=hw_cfg["num_workers"],
        pin_memory=pin_mem,
    )

    mcfg = phase_cfg["model"]
    model = HCASTv2(
        in_chans=mcfg["in_chans"],
        encoder_dim=mcfg.get("encoder_dim", 1024),
        gru_hidden=mcfg.get("gru_hidden", 256),
        num_concepts=mcfg["num_concepts"],
        num_clinical_labs=mcfg["num_clinical_labs"],
        pretrained=mcfg["pretrained"],
        use_clinical_fusion=mcfg["use_clinical_fusion"],
        grad_checkpointing=hw_cfg.get("grad_checkpointing", False),
    ).to(device)

    p1_dir = mcfg.get("phase1_weights_dir")
    if p1_dir:
        p1_ckpt = os.path.join(p1_dir, f"phase1_fold{fold}.pth")
        if os.path.exists(p1_ckpt):
            model.load_state_dict(torch.load(p1_ckpt, map_location=device, weights_only=True), strict=False)
            print(f"[Fold {fold}] Loaded Phase 1 weights from {p1_ckpt}")

    ema = ModelEMA(model, decay=phase_cfg["training"]["ema_decay"])
    lw = phase_cfg["training"]["loss_weights"]
    criterion = HCASTCompositeLoss(
        w_l1=lw["w_l1"],
        w_l2=lw["w_l2"],
        w_slice=lw["w_slice"],
        w_center=lw["w_center"],
        w_coherence=lw.get("w_coherence", 0.1),
        w_concept=lw["w_concept"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=phase_cfg["training"]["lr"],
        weight_decay=phase_cfg["training"]["weight_decay"],
    )
    epochs = int(phase_cfg["training"].get("max_epochs", phase_cfg["training"].get("epochs", 200)))
    es_cfg = phase_cfg["training"].get("early_stopping", {})
    es_patience = int(es_cfg.get("patience", 12))
    es_min_delta = float(es_cfg.get("min_delta", 0.0005))
    es_monitor = str(es_cfg.get("monitor", "val_auc"))

    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        warmup_epochs=phase_cfg["training"]["warmup_epochs"],
        total_epochs=epochs,
    )
    use_amp = hw_cfg.get("fp16", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    grad_accum = max(1, int(hw_cfg.get("grad_accum", 1)))
    weights_dir = phase_cfg["output"]["weights_dir"]
    logs_dir = phase_cfg["output"]["logs_dir"]
    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    best_score = -1.0
    best_auc = -1.0
    patience_counter = 0
    best_probs, best_targets, best_attns, best_concepts = None, None, None, None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch}/{epochs}", leave=False)):
            vol = batch["volume"].to(device, non_blocking=True)
            labs = batch["clinical_labs"].to(device, non_blocking=True) if "clinical_labs" in batch else None
            targets = {
                "l1": batch["l1"].to(device, non_blocking=True),
                "slice_labels": batch["slice_labels"].to(device, non_blocking=True),
            }
            if "l2" in batch:
                targets["l2"] = batch["l2"].to(device, non_blocking=True)
            if "concepts" in batch:
                targets["concepts"] = batch["concepts"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(vol, clinical_labs=labs)
                loss = criterion(outputs, targets) / grad_accum

            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), phase_cfg["training"]["grad_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)

            train_loss += loss.item() * grad_accum

        scheduler.step()
        train_loss /= max(1, len(train_loader))

        ema.ema.eval()
        val_probs, val_targets, val_attns, val_concepts = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                vol = batch["volume"].to(device, non_blocking=True)
                labs = batch["clinical_labs"].to(device, non_blocking=True) if "clinical_labs" in batch else None
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    out = ema.ema(vol, clinical_labs=labs)
                val_probs.extend(torch.sigmoid(out["l1_logit"]).cpu().numpy().tolist())
                val_targets.extend(batch["l1"].numpy().tolist())
                val_attns.append(out["attn_weights"].cpu().numpy())
                val_concepts.append(torch.sigmoid(out["concept_logits"]).cpu().numpy())

        val_probs_arr = np.asarray(val_probs)
        val_targets_arr = np.asarray(val_targets)
        val_auc = roc_auc_score(val_targets_arr, val_probs_arr) if len(np.unique(val_targets_arr)) > 1 else 0.5
        val_acc = accuracy_score(val_targets_arr, (val_probs_arr >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc, "val_acc": val_acc})
        print(f"[Fold {fold}] Epoch {epoch:02d} | Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")

        monitored_val = val_acc if es_monitor == "val_acc" else val_auc
        if monitored_val > best_score + es_min_delta:
            best_score = monitored_val
            best_auc = val_auc
            patience_counter = 0
            best_probs = val_probs_arr
            best_targets = val_targets_arr
            best_attns = np.concatenate(val_attns, axis=0)
            best_concepts = np.concatenate(val_concepts, axis=0)
            ckpt_prefix = "hcast_v2" if phase_cfg["project"]["phase"] == "phase2_clinical" else "phase1"
            torch.save(ema.ema.state_dict(), os.path.join(weights_dir, f"{ckpt_prefix}_fold{fold}.pth"))
        else:
            patience_counter += 1
            print(f"[Fold {fold}] No improvement ({patience_counter}/{es_patience})")

        if hw_cfg.get("empty_cache_per_epoch", True) and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if patience_counter >= es_patience:
            print(f"[Fold {fold}] Early stopping triggered at epoch {epoch} (best {es_monitor}: {best_score:.4f}).")
            break

    pd.DataFrame(history).to_csv(os.path.join(logs_dir, f"fold{fold}_history.csv"), index=False)
    return {
        "fold": fold,
        "best_auc": float(best_auc),
        "val_probs": best_probs,
        "val_targets": best_targets,
        "val_attns": best_attns,
        "val_concepts": best_concepts,
    }


def main():
    parser = argparse.ArgumentParser(description="H-CAST v2 5-Fold CV Trainer")
    parser.add_argument("--phase-config", type=str, default="configs/phase1_aocr.yaml")
    parser.add_argument("--hw-config", type=str, default="configs/laptop_4gb.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    with open(args.phase_config, "r", encoding="utf-8") as f:
        phase_cfg = yaml.safe_load(f)
    with open(args.hw_config, "r", encoding="utf-8") as f:
        hw_cfg = yaml.safe_load(f)

    if args.epochs is not None:
        phase_cfg["training"]["max_epochs"] = args.epochs

    set_seed(phase_cfg["project"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Phase: {phase_cfg['project']['phase']} | HW: {hw_cfg['profile_name']}")

    csv_path = phase_cfg["data"].get("folds_csv") or phase_cfg["data"].get("schema_csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata CSV not found at {csv_path}.")

    df = pd.read_csv(csv_path)
    target_folds = args.folds if args.folds else list(range(phase_cfg["project"]["num_folds"]))

    oof_probs, oof_targets, oof_folds, oof_attns, oof_concepts = [], [], [], [], []
    fold_aucs = {}
    for fold in target_folds:
        res = train_fold(fold, df, phase_cfg, hw_cfg, device)
        fold_aucs[f"fold_{fold}"] = res["best_auc"]
        oof_probs.append(res["val_probs"])
        oof_targets.append(res["val_targets"])
        oof_folds.append(np.full_like(res["val_targets"], fold, dtype=int))
        oof_attns.append(res["val_attns"])
        oof_concepts.append(res["val_concepts"])

    all_probs = np.concatenate(oof_probs)
    all_targets = np.concatenate(oof_targets)
    all_folds = np.concatenate(oof_folds)
    all_attns = np.concatenate(oof_attns, axis=0)
    all_concepts = np.concatenate(oof_concepts, axis=0)

    calib = calibrate_conformal_threshold(all_targets, all_probs, alpha=0.05)
    weights_dir = phase_cfg["output"]["weights_dir"]
    save_conformal_calibration(calib, os.path.join(weights_dir, "conformal.json"))

    oof_auc = float(roc_auc_score(all_targets, all_probs)) if len(np.unique(all_targets)) > 1 else 0.5
    registry = {
        "model_name": "H-CAST v2",
        "phase": phase_cfg["project"]["phase"],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "oof_auc": oof_auc,
        "fold_aucs": fold_aucs,
        "conformal": calib,
        "threshold": 0.5,
    }
    with open(os.path.join(weights_dir, "model_registry.json"), "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    generate_publication_artifacts(
        y_true=all_targets,
        y_prob=all_probs,
        out_dir=phase_cfg["output"]["publication_dir"],
        fold_ids=all_folds,
        attn_weights=all_attns,
        concept_probs=all_concepts,
    )


if __name__ == "__main__":
    main()
