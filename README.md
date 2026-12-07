# H-CAST v2: Hierarchical Concept-Aware Slice-Attention & Topological Triage Network

**Acute Appendicitis CT Imaging Pipeline**

## Project Structure
- `configs/` — Hardware (`kaggle_t4.yaml`, `laptop_4gb.yaml`) and phase (`phase1_aocr.yaml`, `phase2_clinical.yaml`) configs
- `data/` — `aocr2024/`, `departmental_cohort/`, `clinical_schema.csv`
- `src/preprocessing/` — 4-channel HU decomposition & 2.5D slice stacker
- `src/models/` — Dual-branch encoder (`Swin-Tiny` + `ConvNeXt-Tiny`), BiGRU + Gated Slice-Attention, Concept Bottleneck, Clinical Cross-Attention, Hierarchical Triage + Conformal Gate
- `src/losses/` — Composite loss (Focal L1/L2, Slice BCE, Center Loss, Coherence Loss, Concept BCE)
- `src/training/` — Phase 1 & Phase 2 5-fold CV trainers, EMA, 2.5D augmentations
- `src/inference/` — 5-fold ensemble + 4-view TTA + Conformal abstention logic
- `product_deployment/` — Isolated deployment package (`weights/`, `inference_wrapper.py`, `preprocessing_config.json`, `model_card.md`, `api.py`, `Dockerfile`)
- `publication_results/` — Isolated research pipeline (`generate_artifacts.py`, `figures/`, `tables/`)
- `tests/` — Automated smoke tests (`smoke_test.py`)

## Quickstart (AOCR 2024 Phase 1)

```bash
python src/training/prepare_aocr2024.py
python src/training/trainer.py --phase-config configs/phase1_aocr.yaml --hw-config configs/laptop_4gb.yaml
python tests/smoke_test.py
```
