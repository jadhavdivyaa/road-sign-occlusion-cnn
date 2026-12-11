# Custom Multi-Task CNN for Road Sign Occlusion Detection

A custom dual-head convolutional neural network built in PyTorch for autonomous vehicle perception systems. Alongside classifying **43 GTSRB traffic sign categories**, the model simultaneously detects whether a road sign is partially obstructed by real-world occluders (**leaves, mud splatter, or graffiti**), providing safety-critical uncertainty awareness.

---

## Repository Contents

* **`CNN.ipynb`** — Complete end-to-end Google Colab notebook containing the GTSRB dataset loader, synthetic occlusion generator, dual-head CNN architecture, multi-task training loop, safety evaluation metrics, and visual dashboards.
* **`README.md`** — Project overview, architecture breakdown, and evaluation methodology.

---

## Multi-Task CNN Architecture

1. **Shared Residual Feature Extractor:** Four convolutional stages (`32 → 64 → 128 → 256` channels) with Batch Normalization, SiLU activations, and residual skip connections to extract multi-scale spatial features from `48 × 48` road sign images.
2. **Dual Global Pooling (`AvgPool + MaxPool`):** Concatenates global average features (capturing overall sign shape and color) with global max features (capturing localized high-contrast anomalies such as mud spots or spray-paint strokes).
3. **Dual Output Heads:**
   * **Sign Classification Head:** Predicts logits across all 43 GTSRB traffic sign classes (`CrossEntropyLoss`).
   * **Binary Occlusion Detection Head:** Predicts whether the sign's visibility is compromised (`BCEWithLogitsLoss`, weighted by $\lambda = 1.25$ to prioritize safety recall).

---

## Synthetic Occlusion Augmentation

To mirror real-world perception challenges without requiring manually labeled occluded datasets, 50% of GTSRB signs are procedurally augmented with realistic physical obstructions:
* **Leaves / Foliage:** Overlapping green and autumn-brown elliptical leaf clusters.
* **Mud Splatter:** Irregular earthy brown patches accompanied by micro-droplets.
* **Graffiti / Spray Paint:** Semi-transparent aerosol strokes across the sign face.

---

## Safety-Critical Evaluation

In autonomous driving, failing to detect an occluded sign (False Negative) can lead to unsafe vehicle decisions. Beyond standard accuracy, the notebook evaluates:
* **Occlusion Detection Precision, Recall, F1-Score, and ROC-AUC**
* **Precision-Recall Curve** and **Confusion Matrix** for binary occlusion detection
* **Stratified Sign Accuracy** comparing clean signs vs. occluded signs

---

## How to Run

1. Open `CNN.ipynb` directly in **Google Colab** (select **Runtime → Change runtime type → T4 GPU**).
2. Run all cells to automatically download GTSRB, train the dual-head network for 10 epochs, and generate the occlusion sample grid and evaluation dashboard.
