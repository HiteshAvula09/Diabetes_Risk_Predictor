# Baseline Comparison

Threshold applied: `0.57` (tuned for recall >= 0.72)

| Model               |   ROC-AUC |   PR-AUC |   Recall (DM) |   Precision (DM) |   F1 (DM) |   Accuracy |
|:--------------------|----------:|---------:|--------------:|-----------------:|----------:|-----------:|
| Dummy (stratified)  |    0.5012 |   0.1396 |         0.141 |            0.141 |     0.141 |      0.761 |
| Logistic Regression |    0.8197 |   0.3926 |         0.69  |            0.341 |     0.457 |      0.771 |
| XGBoost (tuned)     |    0.8269 |   0.4237 |         0.719 |            0.336 |     0.458 |      0.763 |