# Results of Hallucination Detection project

### How to reproduce

```bash
git clone https://github.com/goshanchk/SMILES-2026-Hallucination-Detection
cd SMILES-2026-Hallucination-Detection
pip install -r requirements.txt
python solution.py
```

Running `solution.py` generates `results.json` (fold-wise and averaged metrics) and `predictions.csv` (labels for `data/test.csv`). 

---

## Final Solution

### aggregation.py

The main observation here was that pooling over the full `prompt + response` sequence is counterproductive. Prompt tokens are nearly identical across all samples, so including them in the pool dilutes the actual signal coming from the response. The solution was to restrict pooling to the last **100** real tokens, which in practice corresponds to the response part of the sequence.

For layer selection, I experimented with different subsets (last 4, 6, 8 layers), but eventually settled on using all transformer layers by slicing `hidden_states[1:]`, which skips only the embedding at index 0 and keeps everything else. This way PCA can find the most discriminative linear combination across the full depth of the model rather than relying on a manually chosen cutoff. For each layer, mean and max pooling are both computed over the selected tokens and concatenated.

### probe.py

Given only ~450 training samples per fold, the architecture had to stay simple. The pipeline is: **StandardScaler → PCA(128) → LogisticRegression(C=1.0, class_weight="balanced")**.

PCA down to 128 components serves as the main regularisation step, which keeps the sample-to-feature ratio reasonable and removes noise from the high-dimensional input. Logistic regression with moderate L2 penalty (C=1.0) then works on these compressed features. The `class_weight="balanced"` setting is important given the ~70/30 class imbalance: without it the model gravitates toward predicting the majority class. After training, the decision threshold is tuned on the validation split to maximise F1.

More expressive models (MLP, gradient boosting) were tried, but consistently overfit.

### splitting.py

Replaced the single stratified split with **5-fold stratified cross-validation**. With only 689 samples total, a single split produces metrics that vary considerably depending on the random seed. Five folds give a more reliable picture and the stratification ensures the ~70/30 class ratio is preserved in every fold. Within each fold, a 15% portion of the training data is held out for threshold tuning.

### Summary of improvements

The biggest single gain came from switching the classifier — replacing the MLP with logistic regression brought test AUROC from 62.84% to around 71%. Switching to response-only pooling (last 100 tokens instead of the full sequence) added roughly 6 more percentage points. Using both mean and max pooling instead of mean alone gave another 3 points. Expanding from 6 layers to the full transformer stack had a smaller, but consistent effect of about 1 point.

**Final test AUROC: 71.90%**, test accuracy 70.83%, val AUROC 70.95% (averaged over 5 folds). Feature dim: 43 008 (`2 poolings × n_transformer_layers × 896`).

---

## What did not work

**Original MLP (62.84% AUROC).** The network memorised the training set: 100% train AUROC, while test stayed below 63%. Stronger dropout and weight decay reduced overfitting somewhat, but not enough to be competitive.

**Pooling over all tokens.** Including prompt tokens in the pool made results worse compared to response-only pooling, confirming that the prompt activations carry little discriminative information.

**SVM with RBF kernel (54.08% AUROC).** The worst result overall. Platt scaling produced unstable probability estimates: in one fold train AUROC came out at 8.77%, a clear sign of inverted predictions. Logistic regression does not have this calibration problem.

**Gradient boosting (65.42% AUROC).** HistGradientBoostingClassifier with early stopping reached 97% train AUROC but only 65.42% on the test split, considerably worse than logistic regression. Tree ensembles are simply too expressive for 450 samples.

**PCA(256).** Increasing the number of components from 128 to 256 hurt generalisation. With ~450 training samples the PCA itself starts to overfit when too many components are retained.

**EOS token as a third feature (no improvement).** Appending the last real token representation alongside mean and max pooling increased the feature dimension to 16 128 without improving test AUROC. The information it carries appears to be redundant with what max pooling already captures.

**LogisticRegression with C=0.1 (68.65% AUROC).** The stronger L2 penalty led to underfitting: train AUROC dropped to 82%, which translated directly into a lower test score. C=1.0 gave the better trade-off.
