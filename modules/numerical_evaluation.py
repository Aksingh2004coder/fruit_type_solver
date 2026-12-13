"""Leakage-aware cross-validation and feature analysis for numeric fruit models."""

from __future__ import annotations

import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "fruit_data_with_colors.txt"
OUTPUT_DIR = PROJECT_ROOT / "results" / "numerical"
FEATURE_COLUMNS = ["mass", "width", "height", "color_score"]
TARGET_COLUMN = "fruit_name"
MODEL_NAMES = (
    "Gaussian Naive Bayes",
    "Decision Tree",
    "Artificial Neural Network (ANN)",
)
N_SPLITS = 5
RANDOM_STATE = 42
PERMUTATION_REPEATS = 10


def load_numerical_dataset(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate raw numeric rows without fitting global imputers."""
    data = pd.read_csv(data_path, sep="\t").drop_duplicates().copy()
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset is missing target column {TARGET_COLUMN!r}.")

    for column in FEATURE_COLUMNS:
        if column not in data.columns:
            raise ValueError(f"Dataset is missing feature column {column!r}.")
        values = pd.to_numeric(data[column], errors="coerce")
        invalid = values.notna() & ~np.isfinite(values)
        if column == "color_score":
            invalid |= values.notna() & ~values.between(0.0, 1.0)
        else:
            invalid |= values.notna() & (values <= 0.0)
        data[column] = values.mask(invalid)

    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    if data.empty:
        raise ValueError("Dataset contains no rows with a valid target label.")
    features = data[FEATURE_COLUMNS].copy()
    target = data[TARGET_COLUMN].astype(str)
    if target.value_counts().min() < N_SPLITS:
        raise ValueError(
            f"Each target class must contain at least {N_SPLITS} rows for "
            f"{N_SPLITS}-fold stratification."
        )
    return features, target


def _build_models() -> dict[str, Pipeline]:
    """Create the three V1 estimators with all learned preprocessing in-pipeline."""
    return {
        "Gaussian Naive Bayes": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("classifier", GaussianNB()),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        criterion="gini",
                        max_depth=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Artificial Neural Network (ANN)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=(6,),
                        activation="relu",
                        solver="adam",
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def _metric_scores(
    y_true: pd.Series,
    y_pred: np.ndarray,
    class_labels: list[str],
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
    }


def evaluate_cross_validation(
    data_path: Path = DATA_PATH,
    *,
    permutation_repeats: int = PERMUTATION_REPEATS,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate every numerical model on the same reproducible stratified folds."""
    if permutation_repeats < 1:
        raise ValueError("permutation_repeats must be at least one.")

    features, target = load_numerical_dataset(data_path)
    class_labels = sorted(target.unique().tolist())
    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    # Materialize once so all three classifiers receive exactly the same folds.
    folds = list(splitter.split(features, target))
    fold_rows: list[dict[str, object]] = []
    model_folds: dict[str, list[dict[str, object]]] = {
        name: [] for name in MODEL_NAMES
    }
    importance_samples: dict[str, list[np.ndarray]] = {
        name: [] for name in MODEL_NAMES
    }
    convergence_warnings: dict[str, list[str]] = {
        name: [] for name in MODEL_NAMES
    }

    for fold_number, (train_indices, validation_indices) in enumerate(folds, start=1):
        x_train = features.iloc[train_indices]
        x_validation = features.iloc[validation_indices]
        y_train = target.iloc[train_indices]
        y_validation = target.iloc[validation_indices]

        for model_name, estimator in _build_models().items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                estimator.fit(x_train, y_train)
            for warning in caught:
                if issubclass(warning.category, ConvergenceWarning):
                    convergence_warnings[model_name].append(
                        f"Fold {fold_number}: {warning.message}"
                    )

            training_predictions = estimator.predict(x_train)
            validation_predictions = estimator.predict(x_validation)
            training_accuracy = float(
                accuracy_score(y_train, training_predictions)
            )
            metrics = _metric_scores(
                y_validation,
                validation_predictions,
                class_labels,
            )
            fold_result: dict[str, object] = {
                "fold": fold_number,
                "training_accuracy": training_accuracy,
                "validation_accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
            }
            model_folds[model_name].append(fold_result)
            fold_rows.append({"model": model_name, **fold_result})

            if model_name == "Decision Tree":
                classifier = estimator.named_steps["classifier"]
                importance_samples[model_name].append(
                    np.asarray(classifier.feature_importances_, dtype=np.float64)
                )
            else:
                permutation = permutation_importance(
                    estimator,
                    x_validation,
                    y_validation,
                    scoring="accuracy",
                    n_repeats=permutation_repeats,
                    random_state=RANDOM_STATE + fold_number,
                    n_jobs=1,
                )
                importance_samples[model_name].append(
                    np.asarray(permutation.importances_mean, dtype=np.float64)
                )

    model_results: dict[str, object] = {}
    importance_methods = {
        "Gaussian Naive Bayes": "Validation-fold permutation importance (accuracy decrease)",
        "Decision Tree": "Built-in Gini feature_importances_",
        "Artificial Neural Network (ANN)": "Validation-fold permutation importance (accuracy decrease)",
    }
    for model_name in MODEL_NAMES:
        folds_for_model = model_folds[model_name]
        importance_matrix = np.vstack(importance_samples[model_name])
        model_results[model_name] = {
            "folds": folds_for_model,
            "mean_accuracy": float(
                np.mean([item["validation_accuracy"] for item in folds_for_model])
            ),
            "standard_deviation_accuracy": float(
                np.std(
                    [item["validation_accuracy"] for item in folds_for_model],
                    ddof=0,
                )
            ),
            "mean_training_accuracy": float(
                np.mean([item["training_accuracy"] for item in folds_for_model])
            ),
            "mean_validation_accuracy": float(
                np.mean([item["validation_accuracy"] for item in folds_for_model])
            ),
            "mean_macro_precision": float(
                np.mean([item["macro_precision"] for item in folds_for_model])
            ),
            "mean_macro_recall": float(
                np.mean([item["macro_recall"] for item in folds_for_model])
            ),
            "mean_macro_f1": float(
                np.mean([item["macro_f1"] for item in folds_for_model])
            ),
            "feature_importance": {
                feature: {
                    "mean": float(importance_matrix[:, index].mean()),
                    "standard_deviation": float(
                        importance_matrix[:, index].std(ddof=0)
                    ),
                    "method": importance_methods[model_name],
                }
                for index, feature in enumerate(FEATURE_COLUMNS)
            },
            "convergence_warnings": convergence_warnings[model_name],
        }

    results: dict[str, object] = {
        "metadata": {
            "dataset_path": str(data_path),
            "sample_count": int(len(target)),
            "class_counts": {
                class_name: int(count)
                for class_name, count in target.value_counts().sort_index().items()
            },
            "class_labels": class_labels,
            "feature_columns": FEATURE_COLUMNS,
            "fold_count": N_SPLITS,
            "random_state": RANDOM_STATE,
            "permutation_repeats": permutation_repeats,
            "folds_shuffled": True,
            "same_folds_for_all_models": True,
            "imputation_and_scaling_fit_within_each_training_fold": True,
            "accuracy_standard_deviation_ddof": 0,
            "original_holdout_results_preserved": True,
        },
        "models": model_results,
    }
    return results, fold_rows


def _save_comparison_plot(
    results: dict[str, object],
    output_dir: Path,
) -> Path:
    models = results["models"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=140)
    colors = ("#2563EB", "#16A34A", "#8B5CF6")

    for color, model_name in zip(colors, MODEL_NAMES):
        model_result = models[model_name]
        fold_scores = [
            fold["validation_accuracy"] for fold in model_result["folds"]
        ]
        axes[0].plot(
            range(1, N_SPLITS + 1),
            fold_scores,
            marker="o",
            linewidth=2,
            color=color,
            label=model_name,
        )
    axes[0].set_title("Validation accuracy by fold")
    axes[0].set_xlabel("Stratified fold")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xticks(range(1, N_SPLITS + 1))
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    means = [models[name]["mean_accuracy"] for name in MODEL_NAMES]
    deviations = [
        models[name]["standard_deviation_accuracy"] for name in MODEL_NAMES
    ]
    axes[1].bar(
        range(len(MODEL_NAMES)),
        means,
        yerr=deviations,
        capsize=5,
        color=colors,
        alpha=0.85,
    )
    axes[1].set_title("Mean validation accuracy ± population SD")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(range(len(MODEL_NAMES)))
    axes[1].set_xticklabels(
        ["Gaussian NB", "Decision Tree", "ANN"],
        rotation=12,
        ha="right",
    )
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output_path = output_dir / "cross_validation_comparison.png"
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _save_feature_importance_plot(
    results: dict[str, object],
    output_dir: Path,
) -> Path:
    models = results["models"]
    colors = ("#2563EB", "#16A34A", "#8B5CF6")
    figure, axes = plt.subplots(1, 3, figsize=(14, 5), dpi=140)

    for axis, color, model_name in zip(axes, colors, MODEL_NAMES):
        importance = models[model_name]["feature_importance"]
        means = [importance[feature]["mean"] for feature in FEATURE_COLUMNS]
        deviations = [
            importance[feature]["standard_deviation"]
            for feature in FEATURE_COLUMNS
        ]
        positions = np.arange(len(FEATURE_COLUMNS))
        axis.barh(
            positions,
            means,
            xerr=deviations,
            capsize=3,
            color=color,
            alpha=0.85,
        )
        axis.set_yticks(positions)
        axis.set_yticklabels(FEATURE_COLUMNS)
        axis.invert_yaxis()
        axis.axvline(0.0, color="#475569", linewidth=0.8)
        axis.grid(axis="x", alpha=0.25)
        axis.set_title(model_name)
        axis.set_xlabel(
            "Importance (method-specific; error bars show fold SD)"
        )
    figure.suptitle("Numerical model feature importance", y=1.02)
    figure.tight_layout()
    output_path = output_dir / "feature_importance.png"
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _save_report(results: dict[str, object], output_dir: Path) -> Path:
    metadata = results["metadata"]
    models = results["models"]
    lines = [
        "# Numerical Model Evaluation",
        "",
        "Five-fold stratified cross-validation of the original Gaussian Naive Bayes, "
        "Decision Tree, and ANN classifiers on the 59-row numerical fruit dataset.",
        "",
        "## Protocol",
        "",
        f"- Samples: {metadata['sample_count']}; folds: {metadata['fold_count']}; "
        f"shuffle seed: {metadata['random_state']}.",
        "- Identical stratified folds were materialized once and reused for all models.",
        "- Median imputation is fitted inside each training fold. The ANN's "
        "StandardScaler is also fitted inside its pipeline on each training fold.",
        "- Macro precision, recall, and F1 are calculated within each validation "
        "fold using the full class list, then averaged across folds.",
        "- Original model settings and the existing 44/15 holdout evaluation remain "
        "unchanged; these cross-validation results are a separate analysis.",
        "- Decision Tree importance uses its built-in Gini feature importance. "
        "Gaussian Naive Bayes and ANN importance use accuracy-scored permutation "
        "importance on each validation fold.",
        "",
        "## Cross-validation results",
        "",
        "| Model | Fold accuracies | Mean accuracy | SD | Mean train accuracy | "
        "Mean validation accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_NAMES:
        result = models[model_name]
        fold_scores = ", ".join(
            f"{fold['validation_accuracy']:.3f}" for fold in result["folds"]
        )
        lines.append(
            f"| {model_name} | {fold_scores} | {result['mean_accuracy']:.3f} | "
            f"{result['standard_deviation_accuracy']:.3f} | "
            f"{result['mean_training_accuracy']:.3f} | "
            f"{result['mean_validation_accuracy']:.3f} | "
            f"{result['mean_macro_precision']:.3f} | "
            f"{result['mean_macro_recall']:.3f} | "
            f"{result['mean_macro_f1']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Feature importance",
            "",
            "Values are averaged over the five folds, with population standard "
            "deviation shown in parentheses. Importance methods differ by model; "
            "compare features within a model rather than comparing absolute values "
            "between models.",
            "",
            "| Model | Method | mass | width | height | color_score |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for model_name in MODEL_NAMES:
        result = models[model_name]
        importance = result["feature_importance"]
        method = importance[FEATURE_COLUMNS[0]]["method"]
        values = [
            f"{importance[feature]['mean']:.4f} "
            f"({importance[feature]['standard_deviation']:.4f})"
            for feature in FEATURE_COLUMNS
        ]
        lines.append(
            f"| {model_name} | {method} | " + " | ".join(values) + " |"
        )

    ann_warnings = models["Artificial Neural Network (ANN)"][
        "convergence_warnings"
    ]
    lines.extend(
        [
            "",
            "## Training diagnostics",
            "",
            (
                "The ANN reached its 2,000-iteration limit without convergence "
                f"in {len(ann_warnings)} of the five folds."
                if ann_warnings
                else "The ANN converged within the configured iteration limit in all folds."
            ),
            "",
            "## Limitations",
            "",
            "- There are only 59 samples and the fruit classes are imbalanced; "
            "validation folds contain very few examples for the rarest class. "
            "Individual fold scores and macro metrics therefore have high "
            "sampling uncertainty.",
            "- Permutation importance on small validation folds is noisy and can be "
            "negative. Correlated measurements can share or mask importance.",
            "- Decision Tree impurity importance can favor features with more "
            "potential split points and is not directly comparable with permutation "
            "importance.",
            "- The reported mean is the mean of five fold scores; standard deviation "
            "uses the population definition (ddof=0). These results do not replace "
            "the existing holdout benchmark or prove generalization.",
        ]
    )
    output_path = output_dir / "NUMERICAL_EVALUATION.md"
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def save_evaluation_artifacts(
    results: dict[str, object],
    fold_rows: list[dict[str, object]],
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    """Persist machine-readable results, fold scores, plots, and a report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "cross_validation_metrics.json"
    metrics_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    fold_scores_path = output_dir / "fold_scores.csv"
    pd.DataFrame(fold_rows).to_csv(fold_scores_path, index=False)
    return {
        "metrics": metrics_path,
        "fold_scores": fold_scores_path,
        "comparison_plot": _save_comparison_plot(results, output_dir),
        "feature_importance_plot": _save_feature_importance_plot(
            results,
            output_dir,
        ),
        "report": _save_report(results, output_dir),
    }


def generate_evaluation_artifacts(
    *,
    data_path: Path = DATA_PATH,
    output_dir: Path = OUTPUT_DIR,
    permutation_repeats: int = PERMUTATION_REPEATS,
) -> dict[str, object]:
    """Run cross-validation and write its reproducible result artifacts."""
    results, fold_rows = evaluate_cross_validation(
        data_path,
        permutation_repeats=permutation_repeats,
    )
    paths = save_evaluation_artifacts(results, fold_rows, output_dir)
    return {"results": results, "fold_rows": fold_rows, "paths": paths}


if __name__ == "__main__":
    generated = generate_evaluation_artifacts()
    for path in generated["paths"].values():
        print(path)
    for model_name, model_result in generated["results"]["models"].items():
        print(
            f"{model_name}: mean accuracy={model_result['mean_accuracy']:.4f}, "
            f"SD={model_result['standard_deviation_accuracy']:.4f}, "
            f"macro F1={model_result['mean_macro_f1']:.4f}"
        )
