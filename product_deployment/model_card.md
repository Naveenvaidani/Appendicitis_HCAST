# H-CAST v2 Model Card

- **Model Name:** H-CAST v2 (Hierarchical Concept-Aware Slice-Attention & Topological Triage Network)
- **Intended Use:** Acute Appendicitis CT Triage (L1: Normal vs. Appendicitis; L2: Uncomplicated vs. Complicated) with Split Conformal Abstention Gate for radiologist review.
- **Inputs:** 3D Abdominal CT volume (D, H, W) in Hounsfield Units (HU) decomposed into 4 physics-informed channels and stacked as 2.5D `(z-1, z, z+1)` 12-channel slices; optional 5 ER lab values `[WBC, CRP, NLR, Age, Sex]`.
- **Outputs:** `prob_positive`, `complicated_prob`, 5 clinical radiological concepts, `peak_attention_slice`, and `triage_decision` (including `"Uncertain / Mimicker Suspected — Priority Radiologist Review"`).
- **Safety:** Never use as a standalone diagnostic replacement; abstained cases require priority radiologist review.
