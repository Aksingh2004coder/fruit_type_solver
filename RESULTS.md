# Fruit Type Sorter — Results and Verification

## Verification scope

Results below were measured from the current local dataset and fitted models using the project's existing virtual environment. The existing dataset, preprocessing, model parameters, and stratified split were not changed. Metric values are calculated from model predictions, not hardcoded.

## Dataset and split

| Item | Verified value |
|---|---:|
| Dataset rows | 59 |
| Dataset columns | 7 |
| Model input features | 4 |
| Target classes | 4 |
| Training samples | 44 |
| Testing samples | 15 |
| Duplicate rows removed | 0 |
| Missing values in source columns | 0 |
| Invalid feature values | 0 |

Input features are `mass`, `width`, `height`, and `color_score`; the target is `fruit_name`.

| Fruit class | Dataset | Training | Testing |
|---|---:|---:|---:|
| Apple | 19 | 14 | 5 |
| Lemon | 16 | 12 | 4 |
| Mandarin | 5 | 4 | 1 |
| Orange | 19 | 14 | 5 |

The split uses `test_size=0.25`, `random_state=42`, and stratification by target class. The training and testing indices are disjoint.

### Leakage checks

- The split is created before imputation. Feature medians are calculated from `X_train` only and then applied to both partitions. There were no missing feature values in this dataset, so imputation did not alter any feature values.
- ANN is fitted with the original `X_train` and `y_train` through a `Pipeline` containing `StandardScaler` and `MLPClassifier`. Its scaler recorded 44 samples and its learned means match `X_train` feature means.
- ANN predictions use the pipeline with the original, unscaled `X_test`; scaling is performed using training-set statistics.
- The standalone scaling demonstration in `model.py` also fits only on `X_train`. It is not used as input to Gaussian Naive Bayes or Decision Tree.

No data leakage was identified in the current training/evaluation workflow.

## Model configurations

| Model | Configuration |
|---|---|
| Gaussian Naive Bayes | `GaussianNB` with scikit-learn defaults |
| Decision Tree | `criterion="gini"`, `max_depth=4`, `random_state=42` |
| ANN | `StandardScaler` → `MLPClassifier(hidden_layer_sizes=(6,), activation="relu", solver="adam", max_iter=2000, random_state=42)` |

The verified ANN architecture is **4-6-4**: four numerical input features, one hidden layer with six neurons, and four output classes. The hidden activation is ReLU. The fitted four-class `MLPClassifier` reports a Softmax output activation.

## Evaluation results

Training accuracy is computed on the training partition. Testing accuracy, macro precision, macro recall, and macro F1-score are computed on the held-out testing partition.

| Model | Training accuracy | Testing accuracy | Macro precision | Macro recall | Macro F1-score | Correct test predictions | Incorrect |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian Naive Bayes | 86.3636% | 80.0000% | 87.8571% | 85.0000% | 82.3413% | 12 / 15 | 3 |
| Decision Tree | 100.0000% | 93.3333% | 95.8333% | 95.0000% | 94.9495% | 14 / 15 | 1 |
| Artificial Neural Network (ANN) | 100.0000% | 93.3333% | 95.8333% | 95.0000% | 94.9495% | 14 / 15 | 1 |

Decision Tree and ANN tie for the highest testing accuracy on this split.

### Confusion matrices

For every matrix, rows are actual classes and columns are predicted classes. The shared label order is **Apple, Lemon, Mandarin, Orange**.

**Gaussian Naive Bayes**

```text
[[5 0 0 0]
 [0 4 0 0]
 [0 0 1 0]
 [2 1 0 2]]
```

**Decision Tree**

```text
[[5 0 0 0]
 [0 4 0 0]
 [0 0 1 0]
 [1 0 0 4]]
```

**Artificial Neural Network (ANN)**

```text
[[4 0 0 1]
 [0 4 0 0]
 [0 0 1 0]
 [0 0 0 5]]
```

## ANN training details

| Item | Observed value |
|---|---|
| Iterations used | 2,000 |
| Configured maximum iterations | 2,000 |
| Final training loss | 0.0967327458 |
| Converged | No |
| ANN scaler samples seen | 44 |
| ANN scaler mean matches `X_train` | Yes |

Training emitted one captured warning:

```text
ConvergenceWarning: Stochastic Optimizer: Maximum iterations (2000) reached and the optimization hasn't converged yet.
```

The configured iteration limit and model parameters were retained; no tuning was performed.

## Frontend verification

- Streamlit AppTest rendered the three tabs and their tables without application exceptions.
- The homepage shows the model-count and highest-accuracy cards; the dataset sample-count card is intentionally absent. The Dataset tab still reports the sample count.
- Each prediction option returned a fruit and probability using the same UI default measurements: mass 158.0 g, width 7.2 cm, height 7.6 cm, color score 0.75.

| Prediction option | Predicted fruit | Estimated probability |
|---|---|---:|
| Gaussian Naive Bayes | Apple | 80.6% |
| Decision Tree | Orange | 100.0% |
| Artificial Neural Network (ANN) | Orange | 88.3% |

- Input bounds were verified: mass, width, and height have minimum values of 0.01; color score is constrained to 0 through 1. The existing submit-time validation remains in place.
- The comparison tab rendered three accuracy cards, a comparison table, the accuracy chart, all three confusion matrices, and the ANN architecture diagram.
- The Dataset tab rendered the fruit-distribution chart, statistics table, and original dataset table.
- Browser style checks confirmed the light page background (`#F3F4F6`), dark navy sidebar and hero (`#111827`), and white cards (`#FFFFFF`). At an 800-pixel viewport, the layout had no horizontal overflow.
- A text scan found no faculty, student, or USN identifiers in the project-facing source and styling files.

`model.py` completed successfully in the project virtual environment. AppTest completed without application exceptions. AppTest emits Streamlit's expected `missing ScriptRunContext` warning when run in bare mode; the ANN convergence warning above is the only model-training warning observed.

## Limitations

- The dataset and test set are small; the testing set contains only one Mandarin sample. Per-class metrics and accuracy can vary substantially with a different split or additional samples.
- Both the Decision Tree and ANN have 100% training accuracy but only 93.3333% testing accuracy on this split. This gap and the small dataset limit conclusions about generalization.
- The ANN reached its maximum iteration count without convergence.
- Model probabilities are estimates and are not calibrated confidence guarantees.
