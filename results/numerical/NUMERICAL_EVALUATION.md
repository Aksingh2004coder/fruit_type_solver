# Numerical Model Evaluation

Five-fold stratified cross-validation of the original Gaussian Naive Bayes, Decision Tree, and ANN classifiers on the 59-row numerical fruit dataset.

## Protocol

- Samples: 59; folds: 5; shuffle seed: 42.
- Identical stratified folds were materialized once and reused for all models.
- Median imputation is fitted inside each training fold. The ANN's StandardScaler is also fitted inside its pipeline on each training fold.
- Macro precision, recall, and F1 are calculated within each validation fold using the full class list, then averaged across folds.
- Original model settings and the existing 44/15 holdout evaluation remain unchanged; these cross-validation results are a separate analysis.
- Decision Tree importance uses its built-in Gini feature importance. Gaussian Naive Bayes and ANN importance use accuracy-scored permutation importance on each validation fold.

## Cross-validation results

| Model | Fold accuracies | Mean accuracy | SD | Mean train accuracy | Mean validation accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian Naive Bayes | 0.833, 0.917, 0.833, 0.917, 0.727 | 0.845 | 0.070 | 0.839 | 0.845 | 0.919 | 0.883 | 0.870 |
| Decision Tree | 1.000, 0.750, 0.917, 0.583, 0.818 | 0.814 | 0.143 | 0.979 | 0.814 | 0.857 | 0.850 | 0.816 |
| Artificial Neural Network (ANN) | 1.000, 0.833, 0.917, 1.000, 0.909 | 0.932 | 0.063 | 0.991 | 0.932 | 0.957 | 0.946 | 0.942 |

## Feature importance

Values are averaged over the five folds, with population standard deviation shown in parentheses. Importance methods differ by model; compare features within a model rather than comparing absolute values between models.

| Model | Method | mass | width | height | color_score |
|---|---|---:|---:|---:|---:|
| Gaussian Naive Bayes | Validation-fold permutation importance (accuracy decrease) | 0.1276 (0.0464) | 0.1130 (0.0249) | 0.1597 (0.0438) | 0.2839 (0.0311) |
| Decision Tree | Built-in Gini feature_importances_ | 0.0939 (0.0778) | 0.2672 (0.1332) | 0.2097 (0.0969) | 0.4292 (0.2298) |
| Artificial Neural Network (ANN) | Validation-fold permutation importance (accuracy decrease) | 0.0858 (0.0773) | 0.3302 (0.0561) | 0.2642 (0.0357) | 0.2353 (0.0626) |

## Training diagnostics

The ANN reached its 2,000-iteration limit without convergence in 4 of the five folds.

## Limitations

- There are only 59 samples and the fruit classes are imbalanced; validation folds contain very few examples for the rarest class. Individual fold scores and macro metrics therefore have high sampling uncertainty.
- Permutation importance on small validation folds is noisy and can be negative. Correlated measurements can share or mask importance.
- Decision Tree impurity importance can favor features with more potential split points and is not directly comparable with permutation importance.
- The reported mean is the mean of five fold scores; standard deviation uses the population definition (ddof=0). These results do not replace the existing holdout benchmark or prove generalization.
