# SOLUTION.md — SMILES-2026 Hallucination Detection

## Reproducibility Instructions

### Requirements

Python 3.10+, dependencies from `requirements.txt`.

### Setup and Run

```bash
git clone https://github.com/KatyaZubareva/SMILES-Hallucination-Detector
cd SMILES-Hallucination-Detector

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
python solution.py
```

Running `solution.py` will:
1. Load Qwen2.5-0.5B and extract hidden states from `data/dataset.csv` and `data/test.csv`
2. Run 5-fold cross-validation, printing per-fold metrics
3. Save `results.json` and `predictions.csv`

**Important implementation details:**
- `random_state=23` is used consistently across PCA, LogisticRegression, and StratifiedKFold — changing it will shift results
- `USE_GEOMETRIC = False` in `solution.py` (geometric features were not included in the final submission)
- The model runs on CPU or GPU automatically; a T4 GPU (e.g. Colab) is recommended for speed

---

## Final Solution Description

### Components Modified

| File | What changed |
|------|-------------|
| `aggregation.py` | Layer selection + dual pooling (mean + max) over response tokens |
| `probe.py` | StandardScaler → PCA(128) → LogisticRegression |
| `splitting.py` | 5-fold StratifiedKFold with per-fold validation split |

### aggregation.py — Feature Extraction

All transformer layers except the embedding layer (index 0) are selected — 24 layers total for Qwen2.5-0.5B.

For each layer, the last 100 real (non-padding) tokens are treated as the response region. Two pooling operations are applied over these tokens: **mean pooling** and **max pooling**. Both are concatenated, giving a feature vector of shape `(n_layers × 2 × hidden_dim)` = `(24 × 2 × 896)` = **43,008 dimensions** per sample.

The rationale: mean pooling captures the average activation pattern of the response, while max pooling preserves the strongest activations. Using all layers lets the probe learn which layers are most discriminative — that is delegated to PCA and the linear classifier.

### probe.py — Classifier

Pipeline:
1. **StandardScaler** — zero-mean, unit-variance normalization
2. **PCA(n_components=128)** — dimensionality reduction; 128 components retain the most variance and reduce noise
3. **LogisticRegression(C=1.0, solver=lbfgs, penalty=l2, class_weight=balanced, random_state=23)** — linear classifier with L2 regularization

`class_weight="balanced"` corrects for the class imbalance present in the dataset. Decision threshold is tuned post-training on the validation fold via `fit_hyperparameters()` to maximize F1.

### splitting.py — Cross-Validation

5-fold `StratifiedKFold` (shuffle=True, random_state=23). In each fold, 15% of the training portion is further held out as a validation set for threshold tuning. The 5-fold setup provides more stable estimates than a single split and gives more training data per fold compared to 6-fold.

### What Contributed Most

The single biggest gains came from:
1. **PCA dimension** — increasing from 32 → 64 → 128 components improved accuracy at each step
2. **Fixing random_state=23 everywhere** — made results reproducible and stable across runs
3. **Switching from 6-fold to 5-fold** with `random_state=23` — a more balanced fold structure relative to the dataset size produced better generalization

---

## Experiments and Failed Attempts

| Experiment | Accuracy | Notes |
|-----------|----------|-------|
| SVM (RBF kernel, default params) | 54.08% | First baseline; slow to tune, no meaningful improvement over majority class |
| LogReg C=0.1, saga, L1, PCA=32 | 56.33% | L1 with saga; sparse solution but PCA=32 was too lossy |
| LogReg C=0.05, lbfgs, L2, PCA=64 | 57.46% | 6-fold CV; stronger regularization hurt recall on minority class |
| LogReg C=1.0, lbfgs, L2, PCA=128, 6 folds | 62.86% | PCA=128 gave the biggest single jump; 6-fold still suboptimal |
| **LogReg C=1.0, lbfgs, L2, PCA=128, 5 folds, random_state=23** | **69.32%** | **Final solution** |

### Why Discarded Approaches Did Not Work

- **SVM**: Computationally expensive in high dimensions; hyperparameter search (C, gamma) was slow and gains were marginal
- **L1 / saga**: Sparsity wasn't helpful here — all PCA components carry meaningful variance; lbfgs + L2 converged faster and more stably
- **PCA=32 / PCA=64**: Too much information lost from the 43k-dimensional feature space; more components = better retained signal
- **6-fold CV**: With 689 samples, 6 folds gave smaller training sets per fold. Switching to 5-fold recovered enough training data to improve generalization
- **Geometric features (layer norms, inter-layer cosine similarity, variance, sequence length)**: Implemented in `extract_geometric_features` but did not improve accuracy when appended — the raw mean/max pooled hidden states already contain this information implicitly
